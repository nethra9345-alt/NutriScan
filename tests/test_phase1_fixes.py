"""Regression tests for Phase 1 critical bug fixes."""

from __future__ import annotations

import inspect
import io
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image, ImageDraw
from streamlit.testing.v1 import AppTest

from assessment import (
    ALLERGY_NO_MATCH,
    ALLERGY_UNABLE,
    NutritionFacts,
    OCRQualityContext,
    SUITABILITY_INSUFFICIENT,
    assess_food_product,
)
from authentication import register_user
from consumption_recommender import (
    DECISION_INSUFFICIENT,
    QUANTITY_TYPE_NONE,
    recommend_consumption,
)
from database import add_user_allergy, init_db, list_user_allergies, upsert_user_profile
from nutrition_extractor import extract_nutrition_from_lines
import ocr_processor
from ocr_processor import MISSING_INGREDIENTS_WARNING, OCRLine, OCRResult
from predictor import (
    ADDITIVE_CATEGORIES,
    CATEGORY_DISPLAY_NAMES,
    DEFAULT_THRESHOLD,
    CategoryScore,
    PredictionResult,
)


def _stub_prediction(ingredient_text: str, active_keys: tuple[str, ...] = ("emulsifier",)) -> PredictionResult:
    scores = tuple(
        CategoryScore(
            key=key,
            display_name=CATEGORY_DISPLAY_NAMES[key],
            confidence=0.89 if key in active_keys else 0.04,
            predicted=key in active_keys,
        )
        for key in ADDITIVE_CATEGORIES
    )
    return PredictionResult(
        input_text=ingredient_text,
        threshold=DEFAULT_THRESHOLD,
        scores=scores,
        predicted_categories=tuple(s for s in scores if s.predicted),
        device="cpu",
    )


def _make_sample_png_bytes() -> bytes:
    img = Image.new("RGB", (400, 200), color="white")
    draw = ImageDraw.Draw(img)
    draw.text((20, 40), "FRONT OF PACK SNACK", fill="black")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


class TestPhase1CriticalFixes(unittest.TestCase):
    """Covers OCR->Dataset fallback, nutrition basis, allergy safety, mode isolation & lazy OCR."""

    def test_nutrition_basis_serving_size_plus_per_100g_single_column(self) -> None:
        # Indian food-label layout: Serving Size metadata above a single Per 100g column
        lines = [
            "Nutrition Information",
            "Serving Size: 30g",
            "Per 100g",
            "Energy 500 kcal",
            "Total Fat 25g",
            "Saturated Fat 10g",
            "Total Sugars 20g",
            "Added Sugars 18g",
            "Sodium 400mg",
            "Protein 6g",
        ]
        res = extract_nutrition_from_lines(lines)
        self.assertEqual(res.serving_size, "30g")
        self.assertEqual(res.value_basis, "per_100g")

        # Verify downstream consumption scaling converts 100g -> 30g (0.30x)
        facts = res.to_nutrition_facts(confirmed=True)
        with tempfile.TemporaryDirectory() as tmp:
            eng, sf = init_db(f"sqlite:///{(Path(tmp) / 'n.db').as_posix()}")
            try:
                user = register_user(sf, "Tester", "t_scale@example.com", "StrongPass1!")
                prof = upsert_user_profile(sf, user.user_id, nutritional_goal="Low sugar")
                pred = _stub_prediction("Wheat flour, sugar, palm oil, salt")
                assess = assess_food_product(
                    "Wheat flour, sugar, palm oil, salt",
                    pred,
                    prof,
                    [],
                    [],
                    allergen_declaration="CONTAINS: WHEAT.",
                    nutrition_facts=facts,
                )
                rec = recommend_consumption(assess, facts, prof)
                # 1 serving (30g) -> 500 * 0.30 = 150 kcal; 18g * 0.30 = 5.4g added sugar -> 0.5x = 75 kcal
                self.assertEqual(rec.calories_for_suggested_quantity, 75.0)
            finally:
                eng.dispose()

    def test_nutrition_basis_per_serving_only_dual_columns_and_unknown(self) -> None:
        # 1. Per Serving only
        per_serving_res = extract_nutrition_from_lines(
            [
                "Nutrition Facts",
                "Per Serving (25g)",
                "Calories 130",
                "Total Sugars 6g",
            ]
        )
        self.assertEqual(per_serving_res.value_basis, "per_serving")

        # 2. Separate Per Serving and Per 100g columns
        dual_boxes = (
            OCRLine("Nutrition Information", 0.99, 10, 20, 30, 240),
            OCRLine("Serving Size: 20g", 0.98, 35, 20, 55, 200),
            OCRLine("Per Serving", 0.98, 60, 200, 80, 300),
            OCRLine("Per 100g", 0.98, 60, 330, 80, 420),
            OCRLine("Calories", 0.99, 90, 20, 110, 110),
            OCRLine("105", 0.99, 90, 220, 110, 270),
            OCRLine("525", 0.99, 90, 350, 110, 400),
        )
        dual_res = extract_nutrition_from_lines(dual_boxes)
        self.assertEqual(dual_res.value_basis, "per_serving")
        self.assertEqual(dual_res.nutrients["calories"].value, 105.0)

        # 3. Missing / unknown basis
        unknown_res = extract_nutrition_from_lines(
            [
                "Nutrition Facts",
                "Calories 210",
                "Sodium 300mg",
            ]
        )
        self.assertEqual(unknown_res.value_basis, "unknown")

        # 4. Unseparated conflicting basis headers -> ambiguous/unknown
        ambig_res = extract_nutrition_from_lines(
            [
                "Nutrition Information",
                "Per Serving",
                "Per 100g",
                "Calories 250",
            ]
        )
        self.assertEqual(ambig_res.value_basis, "unknown")

    def test_allergy_safety_blocks_quantity_when_allergen_info_missing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            eng, sf = init_db(f"sqlite:///{(Path(tmp) / 'allergy_safe.db').as_posix()}")
            try:
                user = register_user(sf, "Allergic", "allergic@example.com", "StrongPass1!")
                add_user_allergy(sf, user.user_id, "Peanut", "Severe")
                prof = upsert_user_profile(sf, user.user_id, nutritional_goal="Balanced nutrition")
                allergies = list_user_allergies(sf, user.user_id)

                # Non-truncated, clean-looking ingredients, but NO allergen declaration provided
                ingredients = "Enriched wheat flour, sugar, palm oil, cocoa powder, salt."
                pred = _stub_prediction(ingredients, active_keys=())
                facts = NutritionFacts(
                    serving_size="2 biscuits (28g)",
                    calories=140.0,
                    total_fat_g=6.0,
                    saturated_fat_g=3.0,
                    sodium_mg=95.0,
                    total_sugar_g=8.0,
                    protein_g=2.0,
                    value_basis="per_serving",
                    is_confirmed=True,
                )

                assess = assess_food_product(
                    ingredient_text=ingredients,
                    prediction=pred,
                    profile=prof,
                    allergies=allergies,
                    restrictions=(),
                    allergen_declaration="",
                    ocr_context=OCRQualityContext(
                        is_ocr_input=True,
                        ingredients_section_found=True,
                        is_blurry=False,
                        average_confidence=0.95,
                    ),
                    nutrition_facts=facts,
                )
                self.assertEqual(assess.allergy_findings[0].status, ALLERGY_UNABLE)
                self.assertNotEqual(assess.allergy_findings[0].status, ALLERGY_NO_MATCH)
                self.assertEqual(assess.overall_suitability, SUITABILITY_INSUFFICIENT)

                rec = recommend_consumption(assess, facts, prof)
                self.assertEqual(rec.decision, DECISION_INSUFFICIENT)
                self.assertIsNone(rec.suggested_quantity)
                self.assertIsNone(rec.calories_for_suggested_quantity)
                self.assertEqual(rec.quantity_guidance_type, QUANTITY_TYPE_NONE)
            finally:
                eng.dispose()

    def test_lazy_ocr_loading_defers_heavy_imports(self) -> None:
        proc = subprocess.run(
            [
                sys.executable,
                "-c",
                "import ocr_processor, sys; "
                "print('torch' in sys.modules, 'paddleocr' in sys.modules)",
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertEqual(proc.stdout.strip(), "False False")

        src = inspect.getsource(ocr_processor.load_ocr_engine)
        self.assertLess(src.index("import torch"), src.index("from paddleocr import PaddleOCR"))

    def test_apptest_ocr_failure_to_dataset_lookup_and_input_mode_isolation(self) -> None:
        img_bytes = _make_sample_png_bytes()

        class FakeMissingIngredientsUpload:
            name = "front_of_pack.png"

            def getvalue(self) -> bytes:
                return img_bytes

        def fake_ocr_no_ingredients(*_args: object, **_kwargs: object) -> OCRResult:
            return OCRResult(
                raw_text="CRUNCHY CHOCO COOKIES\nNET WT 120g",
                extracted_ingredients="",
                ingredients_section_found=False,
                line_count=2,
                average_confidence=0.90,
                blur_score=90.0,
                is_blurry=False,
                image_size=(400, 200),
                warnings=(MISSING_INGREDIENTS_WARNING,),
                allergen_declaration="",
                ocr_lines=(
                    OCRLine("CRUNCHY CHOCO COOKIES", 0.91, 10, 10, 30, 300),
                    OCRLine("NET WT 120g", 0.89, 40, 10, 60, 180),
                ),
            )

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            db_file = Path(tmp) / "phase1_apptest.db"
            prev_db_url = os.environ.get("NUTRISCAN_DB_URL")
            os.environ["NUTRISCAN_DB_URL"] = f"sqlite:///{db_file.as_posix()}"
            try:
                import streamlit as st
                st.cache_data.clear()
                st.cache_resource.clear()

                with (
                    patch("ocr_processor.load_ocr_engine", return_value=object()),
                    patch("ocr_processor.extract_text_from_image", side_effect=fake_ocr_no_ingredients),
                    patch("predictor.load_model_artifacts", return_value=object()),
                    patch("app.load_model_artifacts", return_value=object()),
                    patch(
                        "predictor.predict_additives",
                        side_effect=lambda text, _art: _stub_prediction(text, active_keys=("emulsifier",)),
                    ),
                    patch(
                        "app.predict_additives",
                        side_effect=lambda text, _art: _stub_prediction(text, active_keys=("emulsifier",)),
                    ),
                    patch("streamlit.file_uploader", return_value=FakeMissingIngredientsUpload()),
                ):
                    at = AppTest.from_file("app.py", default_timeout=30)
                    at.run()

                    # Register and navigate to Analyze Food Label (starts on Image OCR)
                    at.text_input[2].set_value("PhaseOneUser")
                    at.text_input[3].set_value("p1@example.com")
                    at.text_input[4].set_value("StrongPass1!")
                    at.text_input[5].set_value("StrongPass1!")
                    [b for b in at.button if "Create Account" in b.label][0].click().run()

                    at.sidebar.radio[0].set_value("Analyze Food Label").run()

                    # Verify fallback inputs and "Search Product Dataset" button appear on OCR failure
                    self.assertTrue(
                        any(b.key == "ocr_fallback_search_btn" for b in at.button)
                    )
                    at.text_input(key="ocr_fallback_product_name").set_value("Oreo Cream Biscuit")
                    at.text_input(key="ocr_fallback_brand_name").set_value("Cadbury")
                    at.button(key="ocr_fallback_search_btn").click().run()

                    # Should automatically land on dataset search mode with results from the real 23,000-row CSV
                    self.assertEqual(at.session_state["input_mode"], "Search Product by Name / Brand")
                    lookup_res = at.session_state["product_lookup_result"]
                    self.assertIsNotNone(lookup_res)
                    self.assertGreater(len(lookup_res.matches), 0)

                    # Confirm product -> confirm nutrition -> confirm message checks dataset_ingredients_text!
                    at.button(key="dataset_confirm_product_btn").click().run()
                    self.assertTrue(at.session_state["dataset_product_confirmed"])

                    at.button(key="confirm_nutrition_btn_product_dataset").click().run()
                    confirmed_facts = at.session_state["confirmed_nutrition_facts"]
                    self.assertIsNotNone(confirmed_facts)
                    caps = " ".join(str(c.value) for c in at.caption)
                    self.assertIn("Nutrition Status: **Confirmed", caps)
                    self.assertTrue(
                        any(b.key == "dataset_analyze_btn" and not b.disabled for b in at.button)
                    )

                    # Analyze confirmed dataset product -> Assessment + Consumption Recommendation
                    at.button(key="dataset_analyze_btn").click().run()
                    self.assertIsNotNone(at.session_state["last_prediction"])
                    self.assertIsNotNone(at.session_state["last_assessment"])
                    self.assertIsNotNone(at.session_state["last_recommendation"])
                    self.assertTrue(
                        any(
                            "Personalized Consumption Recommendation" in s.value
                            for s in at.subheader
                        )
                    )

                    # Fix 4: Switch to Manual Text Input -> stale results and dataset nutrition cleared!
                    at.radio(key="input_mode").set_value("Manual Text Input").run()
                    self.assertIsNone(at.session_state["last_prediction"])
                    self.assertIsNone(at.session_state["last_assessment"])
                    self.assertIsNone(at.session_state["last_recommendation"])
                    self.assertEqual(at.session_state["nut_field_calories"], "")
                    self.assertIsNone(at.session_state["confirmed_nutrition_facts"])
            finally:
                if prev_db_url is None:
                    os.environ.pop("NUTRISCAN_DB_URL", None)
                else:
                    os.environ["NUTRISCAN_DB_URL"] = prev_db_url


if __name__ == "__main__":
    unittest.main()
