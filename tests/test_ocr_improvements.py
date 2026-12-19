"""Tests for Task 5.2 OCR accuracy, preprocessing, caching, and safety controls."""

from __future__ import annotations

import io
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFilter
from streamlit.testing.v1 import AppTest

from nutrition_extractor import extract_nutrition_from_ocr
from ocr_processor import (
    BLUR_WARNING_VARIANCE,
    MISSING_INGREDIENTS_WARNING,
    OCRExtractionError,
    OCRLine,
    OCRResult,
    _crop_relevant_label_region,
    extract_ingredients_section,
    extract_text_from_image,
    validate_and_prepare_image,
)


class _StubOCREngine:
    """Deterministic PaddleOCR stub returning predefined lines per call."""

    def __init__(self, lines: list[tuple[str, float, list[list[float]]]]) -> None:
        self.lines = lines
        self.call_count = 0

    def predict(self, _image: object) -> list[dict[str, object]]:
        self.call_count += 1
        return [
            {
                "rec_texts": [t for t, _, _ in self.lines],
                "rec_scores": [s for _, s, _ in self.lines],
                "dt_polys": [p for _, _, p in self.lines],
            }
        ]


def _make_png_bytes(width: int, height: int, blur_radius: float = 0.0, border: int = 0) -> bytes:
    img = Image.new("RGB", (width, height), color="white")
    draw = ImageDraw.Draw(img)
    x0 = border + 20
    y0 = border + 20
    draw.rectangle([x0, y0, width - x0, height - y0], outline="black", width=2)
    draw.text((x0 + 10, y0 + 15), "INGREDIENTS: Water, Sugar, Citric Acid", fill="black")
    if blur_radius > 0:
        img = img.filter(ImageFilter.GaussianBlur(radius=blur_radius))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


class TestOCRImprovements(unittest.TestCase):
    """Covers Task 5.2 accuracy, OpenCV preprocessing, caching, and safety blocks."""

    def test_clear_ingredients_panel_detected(self) -> None:
        stub = _StubOCREngine(
            [
                ("INGREDIENTS: Potato, Palmolein Oil, Salt, Acidity Regulator (330).", 0.97, [[20, 20], [500, 20], [500, 50], [20, 50]]),
            ]
        )
        res = extract_text_from_image(_make_png_bytes(600, 200), stub, filename="clear.png")
        self.assertTrue(res.ingredients_section_found)
        self.assertIn("Potato, Palmolein Oil", res.extracted_ingredients)
        self.assertNotIn(MISSING_INGREDIENTS_WARNING, res.warnings)

    def test_nutrition_facts_only_image_does_not_fabricate_ingredients(self) -> None:
        stub = _StubOCREngine(
            [
                ("Nutrition Information", 0.99, [[20, 10], [260, 10], [260, 35], [20, 35]]),
                ("Per 100g", 0.98, [[20, 45], [140, 45], [140, 68], [20, 68]]),
                ("Energy 532 kcal", 0.98, [[20, 75], [220, 75], [220, 98], [20, 98]]),
                ("Total Fat 32.5 g", 0.97, [[20, 105], [220, 105], [220, 128], [20, 128]]),
                ("Sodium 650 mg", 0.98, [[20, 135], [220, 135], [220, 158], [20, 158]]),
            ]
        )
        res = extract_text_from_image(_make_png_bytes(500, 300), stub, filename="nutrition_only.png")

        self.assertFalse(res.ingredients_section_found)
        self.assertEqual(res.extracted_ingredients, "")
        self.assertIn(MISSING_INGREDIENTS_WARNING, res.warnings)
        self.assertIn("Nutrition Information", res.raw_text)

        # Nutrition Facts extraction works independently of missing ingredients
        nut_res = extract_nutrition_from_ocr(res)
        self.assertTrue(nut_res.nutrition_section_found)
        self.assertEqual(nut_res.value_basis, "per_100g")
        self.assertEqual(nut_res.nutrients["calories"].value, 532.0)
        self.assertEqual(nut_res.nutrients["sodium"].value, 650.0)

    def test_product_front_only_image_blocked_from_ingredient_extraction(self) -> None:
        lines = [
            OCRLine("LAY'S CLASSIC SALTED", 0.99, 20, 20, 60, 400),
            OCRLine("AMERICA'S FAVORITE POTATO CHIPS", 0.96, 80, 20, 110, 450),
            OCRLine("Net Wt. 150g", 0.95, 130, 20, 155, 180),
        ]
        ing, raw, found, _ = extract_ingredients_section(lines)
        self.assertFalse(found)
        self.assertEqual(ing, "")
        self.assertIn("LAY'S CLASSIC SALTED", raw)

    def test_blurry_image_flagged_and_severely_blurry_blank_rejected(self) -> None:
        blurry_bytes = _make_png_bytes(500, 220, blur_radius=6.0)
        _, _, blur_score = validate_and_prepare_image(blurry_bytes, filename="blurry.png")
        self.assertLess(blur_score, BLUR_WARNING_VARIANCE)

        stub_with_text = _StubOCREngine(
            [("INGREDIENTS: Water, salt.", 0.80, [[10, 10], [200, 10], [200, 30], [10, 30]])]
        )
        res = extract_text_from_image(blurry_bytes, stub_with_text, filename="blurry.png")
        self.assertTrue(res.is_blurry)

        # Severely blurry blank image raises OCRExtractionError
        blank_blurry = Image.new("RGB", (400, 200), color="white").filter(
            ImageFilter.GaussianBlur(radius=4.0)
        )
        buf = io.BytesIO()
        blank_blurry.save(buf, format="PNG")
        stub_empty = _StubOCREngine([])
        with self.assertRaises(OCRExtractionError):
            extract_text_from_image(buf.getvalue(), stub_empty, filename="blank.png")

    def test_small_text_image_upscaled_and_margins_cropped(self) -> None:
        small_bytes = _make_png_bytes(360, 140)
        processed, orig_size, _ = validate_and_prepare_image(small_bytes, filename="small.png")
        self.assertEqual(orig_size, (360, 140))
        # Upscaled so short edge improves clarity for OCR
        self.assertGreater(processed.shape[0], 140)
        self.assertGreater(processed.shape[1], 360)

        # Large margin around compact label region should crop excess background
        margined = np.full((1000, 1200, 3), 255, dtype=np.uint8)
        cv2.rectangle(margined, (350, 300), (850, 700), (0, 0, 0), 3)
        cv2.putText(
            margined,
            "INGREDIENTS: WATER, SALT",
            (370, 500),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (0, 0, 0),
            2,
        )
        cropped_only = _crop_relevant_label_region(margined)
        self.assertLess(cropped_only.shape[0], 700)
        self.assertLess(cropped_only.shape[1], 750)

        ok, enc = cv2.imencode(".png", margined)
        self.assertTrue(ok)
        cropped_proc, _, _ = validate_and_prepare_image(enc.tobytes(), filename="margin.png")
        # After cropping out margins, small text region is upscaled to >=1000px short edge.
        self.assertGreaterEqual(min(cropped_proc.shape[0], cropped_proc.shape[1]), 1000)

    def test_reupload_same_image_and_product_name_change_do_not_rerun_ocr_and_missing_ingredients_blocks_ml(self) -> None:
        img_bytes = _make_png_bytes(600, 220)

        class FakeUpload:
            name = "nutrition_only.png"

            def getvalue(self) -> bytes:
                return img_bytes

        ocr_calls = {"count": 0}
        ml_calls = {"count": 0}

        def fake_extract_text(image_bytes: bytes, ocr_engine: object, filename: str | None = None) -> OCRResult:
            ocr_calls["count"] += 1
            return OCRResult(
                raw_text="Nutrition Facts\nCalories 210\nSodium 320mg",
                extracted_ingredients="",
                ingredients_section_found=False,
                line_count=3,
                average_confidence=0.96,
                blur_score=120.0,
                is_blurry=False,
                image_size=(600, 220),
                warnings=(MISSING_INGREDIENTS_WARNING,),
                allergen_declaration="",
                ocr_lines=(
                    OCRLine("Nutrition Facts", 0.98, 10, 10, 30, 200),
                    OCRLine("Calories 210", 0.96, 40, 10, 60, 180),
                    OCRLine("Sodium 320mg", 0.95, 70, 10, 90, 190),
                ),
            )

        def fake_predict(*_args: object, **_kwargs: object) -> object:
            ml_calls["count"] += 1
            raise AssertionError("predict_additives must not run when ingredients are missing")

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            db_file = Path(tmp) / "cache_test.db"
            os.environ["NUTRISCAN_DB_URL"] = f"sqlite:///{db_file.as_posix()}"

            import streamlit as st
            st.cache_data.clear()
            st.cache_resource.clear()

            with (
                patch("ocr_processor.load_ocr_engine", return_value=object()),
                patch("ocr_processor.extract_text_from_image", side_effect=fake_extract_text),
                patch("predictor.predict_additives", side_effect=fake_predict),
                patch("streamlit.file_uploader", return_value=FakeUpload()),
            ):
                at = AppTest.from_file("app.py", default_timeout=60)
                at.run()
                at.text_input[2].set_value("CacheUser")
                at.text_input[3].set_value("cache@example.com")
                at.text_input[4].set_value("StrongPass1!")
                at.text_input[5].set_value("StrongPass1!")
                [b for b in at.button if "Create Account" in b.label][0].click().run()
                at.sidebar.radio[0].set_value("Analyze Food Label").run()

                # Initial upload triggers OCR once
                self.assertEqual(ocr_calls["count"], 1)
                self.assertIn(MISSING_INGREDIENTS_WARNING, [w.value for w in at.warning])

                # Changing Product Name must NOT rerun OCR
                at.text_input(key="last_product_name").set_value("Lay's Classic").run()
                self.assertEqual(ocr_calls["count"], 1)

                # Nutrition confirmation must NOT trigger DistilBERT inference
                [b for b in at.button if "Confirm Nutrition Values" in b.label][0].click().run()
                self.assertEqual(ml_calls["count"], 0)
                self.assertEqual(ocr_calls["count"], 1)

                # Clicking Analyze Ingredients with missing ingredients must block DistilBERT
                [b for b in at.button if "Analyze Ingredients" in b.label][0].click().run()
                self.assertEqual(ml_calls["count"], 0)
                self.assertIsNone(at.session_state["last_prediction"])
                self.assertIsNone(at.session_state["last_recommendation"])

                # Simulate re-uploading same image (reset ocr_file_hash -> hits @st.cache_data)
                at.session_state["ocr_file_hash"] = None
                at.run()
                self.assertEqual(ocr_calls["count"], 1)


if __name__ == "__main__":
    unittest.main()
