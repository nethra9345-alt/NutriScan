"""Regression tests proving recommendations appear product-independently across all inputs and outcomes."""

from __future__ import annotations

import io
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import pandas as pd
from PIL import Image
from streamlit.testing.v1 import AppTest

from authentication import register_user
from consumption_recommender import (
    DECISION_AVOID_CONFLICT,
    DECISION_INSUFFICIENT,
    DECISION_PORTION_CAUTION,
    DECISION_SUITABLE,
)
from database import add_user_allergy, init_db, upsert_user_profile
from ocr_processor import OCRLine, OCRResult
from predictor import (
    ADDITIVE_CATEGORIES,
    CATEGORY_DISPLAY_NAMES,
    DEFAULT_THRESHOLD,
    CategoryScore,
    PredictionResult,
)


def _stub_prediction(
    ingredient_text: str, active_keys: tuple[str, ...] = ("acidity_regulator",)
) -> PredictionResult:
    scores = tuple(
        CategoryScore(
            key=key,
            display_name=CATEGORY_DISPLAY_NAMES[key],
            confidence=0.86 if key in active_keys else 0.04,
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


def _multi_product_dataset_df() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "code": "8992760223015",
                "product_name": "Oreo Biscuit",
                "brands": "Oreo",
                "categories": "Biscuits",
                "quantity": "119.6 g",
                "serving_size": "29.9 g",
                "image_url": "",
                "ingredients_text": "Wheat flour, sugar, palm oil, cocoa powder, raising agents, soy lecithin.",
                "allergens_en": "gluten, soybeans",
                "allergens": "",
                "traces_en": "",
                "traces": "",
                "additives_en": "",
                "additives_tags": "",
                "additives": "",
                "additives_n": "2",
                "energy-kcal_100g": "493",
                "energy-kj_100g": "",
                "fat_100g": "21",
                "saturated-fat_100g": "10.7",
                "trans-fat_100g": "0",
                "carbohydrates_100g": "71",
                "fiber_100g": "4.3",
                "sugars_100g": "37.6",
                "added-sugars_100g": "37",
                "proteins_100g": "4.4",
                "sodium_100g": "0.455",
            },
            {
                "code": "8901491100151",
                "product_name": "Lay's Classic Salted",
                "brands": "Lay's",
                "categories": "Snacks",
                "quantity": "50 g",
                "serving_size": "20 g",
                "image_url": "",
                "ingredients_text": "Potato (89%), edible vegetable oil, iodised salt, spices.",
                "allergens_en": "none",
                "allergens": "",
                "traces_en": "",
                "traces": "",
                "additives_en": "",
                "additives_tags": "",
                "additives": "",
                "additives_n": "0",
                "energy-kcal_100g": "539",
                "energy-kj_100g": "",
                "fat_100g": "33.1",
                "saturated-fat_100g": "14.9",
                "trans-fat_100g": "0.1",
                "carbohydrates_100g": "53.4",
                "fiber_100g": "4.1",
                "sugars_100g": "0.5",
                "added-sugars_100g": "0",
                "proteins_100g": "6.9",
                "sodium_100g": "0.826",
            },
            {
                "code": "8901063023949",
                "product_name": "Britannia Marie Gold",
                "brands": "Britannia",
                "categories": "Biscuits",
                "quantity": "300 g",
                "serving_size": "25 g",
                "image_url": "",
                "ingredients_text": "Refined wheat flour, sugar, edible vegetable oil, milk solids, invert syrup, salt.",
                "allergens_en": "",
                "allergens": "",
                "traces_en": "",
                "traces": "",
                "additives_en": "",
                "additives_tags": "",
                "additives": "",
                "additives_n": "1",
                "energy-kcal_100g": "445",
                "energy-kj_100g": "",
                "fat_100g": "12",
                "saturated-fat_100g": "5.5",
                "trans-fat_100g": "",
                "carbohydrates_100g": "77",
                "fiber_100g": "",
                "sugars_100g": "22",
                "added-sugars_100g": "",
                "proteins_100g": "8",
                "sodium_100g": "",
            },
            {
                "code": "8901491999999",
                "product_name": "Kurkure Masala Munch",
                "brands": "Kurkure",
                "categories": "Snacks",
                "quantity": "75 g",
                "serving_size": "",
                "image_url": "",
                "ingredients_text": "Rice meal, edible vegetable oil, corn meal, gram meal, spices, salt, acidity regulator (330).",
                "allergens_en": "",
                "allergens": "",
                "traces_en": "",
                "traces": "",
                "additives_en": "",
                "additives_tags": "",
                "additives": "",
                "additives_n": "1",
                "energy-kcal_100g": "",
                "energy-kj_100g": "",
                "fat_100g": "",
                "saturated-fat_100g": "",
                "trans-fat_100g": "",
                "carbohydrates_100g": "",
                "fiber_100g": "",
                "sugars_100g": "",
                "added-sugars_100g": "",
                "proteins_100g": "",
                "sodium_100g": "",
            },
            {
                "code": "8901063111111",
                "product_name": "Parle NutriSnack Missing Ingredients",
                "brands": "Parle",
                "categories": "Biscuits",
                "quantity": "100 g",
                "serving_size": "20 g",
                "image_url": "",
                "ingredients_text": "Find us on: facebook.com/parleindia",
                "allergens_en": "",
                "allergens": "",
                "traces_en": "",
                "traces": "",
                "additives_en": "",
                "additives_tags": "",
                "additives": "",
                "additives_n": "0",
                "energy-kcal_100g": "420",
                "energy-kj_100g": "",
                "fat_100g": "11",
                "saturated-fat_100g": "",
                "trans-fat_100g": "",
                "carbohydrates_100g": "",
                "fiber_100g": "",
                "sugars_100g": "",
                "added-sugars_100g": "",
                "proteins_100g": "",
                "sodium_100g": "",
            },
        ]
    )


class TestMultiProductRecommendation(unittest.TestCase):
    """Ensure Stage 4 Personalized Consumption Recommendation appears for every product and input method."""

    def test_dataset_switching_non_oreo_products_and_incomplete_records(self) -> None:
        sample_df = _multi_product_dataset_df()
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            db_file = Path(tmp) / "multi_prod.db"
            prev_db_url = os.environ.get("NUTRISCAN_DB_URL")
            os.environ["NUTRISCAN_DB_URL"] = f"sqlite:///{db_file.as_posix()}"
            try:
                import streamlit as st

                st.cache_data.clear()
                st.cache_resource.clear()

                _, sf = init_db(f"sqlite:///{db_file.as_posix()}")
                user = register_user(sf, "MultiUser", "multi@example.com", "StrongPass1!")
                upsert_user_profile(sf, user.user_id, None, "None / General", "Balanced nutrition")
                add_user_allergy(sf, user.user_id, "Milk", "Severe")

                with (
                    patch("product_lookup.load_product_dataset", return_value=sample_df),
                    patch("app.load_product_dataset", return_value=sample_df),
                    patch("predictor.load_model_artifacts", return_value=object()),
                    patch("app.load_model_artifacts", return_value=object()),
                    patch("predictor.predict_additives", side_effect=lambda txt, _a: _stub_prediction(txt)),
                    patch("app.predict_additives", side_effect=lambda txt, _a: _stub_prediction(txt)),
                ):
                    at = AppTest.from_file("app.py", default_timeout=25)
                    at.run()
                    at.text_input[0].set_value("multi@example.com")
                    at.text_input[1].set_value("StrongPass1!")
                    [b for b in at.button if "Sign In" in b.label][0].click().run()
                    at.sidebar.radio[0].set_value("Analyze Food Label").run()
                    at.radio(key="input_mode").set_value("Search Product by Name / Brand").run()

                    expected_decisions = [
                        ("Oreo Biscuit", DECISION_PORTION_CAUTION),
                        ("Lay's Classic Salted", DECISION_INSUFFICIENT),
                        ("Britannia Marie Gold", DECISION_AVOID_CONFLICT),
                        ("Kurkure Masala Munch", DECISION_INSUFFICIENT),
                    ]
                    for query, expected_dec in expected_decisions:
                        with self.subTest(product=query):
                            at.text_input(key="product_search_query").set_value(query)
                            at.button(key="product_search_btn").click().run()
                            # Searching clears previous Oreo/other recommendation immediately
                            self.assertIsNone(at.session_state["last_recommendation"])

                            at.button(key="dataset_confirm_product_btn").click().run()
                            at.button(key="dataset_analyze_btn").click().run()
                            self.assertEqual(len(at.exception), 0)

                            rec = at.session_state["last_recommendation"]
                            self.assertIsNotNone(rec)
                            self.assertEqual(rec.decision, expected_dec)
                            subheaders = [s.value for s in at.subheader]
                            self.assertIn("Personalized Consumption Recommendation", subheaders)
                            self.assertIn(query.split()[0], at.session_state["selected_dataset_product"].product_name)

                    # Also confirm product with missing/invalid ingredients still reaches Stage 4 safely
                    at.text_input(key="product_search_query").set_value("Parle NutriSnack Missing Ingredients")
                    at.button(key="product_search_btn").click().run()
                    at.button(key="dataset_confirm_product_btn").click().run()
                    self.assertTrue(at.button(key="dataset_analyze_btn").disabled)
                    at.button(key="dataset_incomplete_recommend_btn").click().run()
                    self.assertEqual(len(at.exception), 0)
                    rec_missing = at.session_state["last_recommendation"]
                    self.assertIsNotNone(rec_missing)
                    self.assertEqual(rec_missing.decision, DECISION_INSUFFICIENT)
                    self.assertIsNone(rec_missing.suggested_quantity)
                    self.assertIn("Personalized Consumption Recommendation", [s.value for s in at.subheader])
            finally:
                if prev_db_url is None:
                    os.environ.pop("NUTRISCAN_DB_URL", None)
                else:
                    os.environ["NUTRISCAN_DB_URL"] = prev_db_url

    def test_all_four_outcomes_and_ocr_and_manual_input_modes(self) -> None:
        png_buf = io.BytesIO()
        Image.new("RGB", (200, 100), "white").save(png_buf, format="PNG")
        png_bytes = png_buf.getvalue()

        class _UploadStub:
            name = "snack.png"
            size = len(png_bytes)

            def getvalue(self) -> bytes:
                return png_bytes

        def fake_ocr(*_args: object, **_kw: object) -> OCRResult:
            return OCRResult(
                raw_text="INGREDIENTS: Oats, honey, sea salt.\nCalories 120 kcal\nServing size: 30g",
                extracted_ingredients="Oats, sunflower seeds, sea salt.",
                ingredients_section_found=True,
                line_count=3,
                average_confidence=0.96,
                blur_score=160.0,
                is_blurry=False,
                image_size=(200, 100),
                warnings=(),
                allergen_declaration="CONTAINS: NONE.",
                ocr_lines=(
                    OCRLine("Nutrition Facts", 0.98, 5, 5, 20, 120),
                    OCRLine("Serving size: 30g", 0.98, 25, 5, 40, 130),
                    OCRLine("Calories 120 kcal", 0.97, 45, 5, 60, 130),
                    OCRLine("Sodium 90 mg", 0.97, 65, 5, 80, 130),
                    OCRLine("Total Sugars 1 g", 0.97, 85, 5, 100, 130),
                    OCRLine("Added Sugars 0 g", 0.97, 105, 5, 120, 130),
                    OCRLine("Protein 4 g", 0.97, 125, 5, 140, 130),
                    OCRLine("INGREDIENTS: Oats, sunflower seeds, sea salt.", 0.98, 150, 5, 175, 195),
                ),
            )

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            db_file = Path(tmp) / "four_outcomes.db"
            prev_db_url = os.environ.get("NUTRISCAN_DB_URL")
            os.environ["NUTRISCAN_DB_URL"] = f"sqlite:///{db_file.as_posix()}"
            try:
                import streamlit as st

                st.cache_data.clear()
                st.cache_resource.clear()

                _, sf = init_db(f"sqlite:///{db_file.as_posix()}")
                user = register_user(sf, "ModesUser", "modes@example.com", "StrongPass1!")
                upsert_user_profile(sf, user.user_id, None, "None / General", "Balanced nutrition")

                with (
                    patch("ocr_processor.load_ocr_engine", return_value=object()),
                    patch("ocr_processor.extract_text_from_image", side_effect=fake_ocr),
                    patch("predictor.load_model_artifacts", return_value=object()),
                    patch("app.load_model_artifacts", return_value=object()),
                    patch("predictor.predict_additives", side_effect=lambda txt, _a: _stub_prediction(txt)),
                    patch("app.predict_additives", side_effect=lambda txt, _a: _stub_prediction(txt)),
                    patch("streamlit.file_uploader", return_value=_UploadStub()),
                ):
                    at = AppTest.from_file("app.py", default_timeout=25)
                    at.run()
                    at.text_input[0].set_value("modes@example.com")
                    at.text_input[1].set_value("StrongPass1!")
                    [b for b in at.button if "Sign In" in b.label][0].click().run()
                    at.sidebar.radio[0].set_value("Analyze Food Label").run()

                    # 1. OCR Mode -> Suitable for Consumption
                    at.button(key="confirm_nutrition_btn_image_ocr").click().run()
                    at.button(key="ocr_analyze_btn").click().run()
                    self.assertEqual(len(at.exception), 0)
                    rec_ocr = at.session_state["last_recommendation"]
                    self.assertEqual(rec_ocr.decision, DECISION_SUITABLE)
                    self.assertIn("Personalized Consumption Recommendation", [s.value for s in at.subheader])

                    # 2. Manual Mode without nutrition -> Insufficient Information still renders Recommendation
                    at.radio(key="input_mode").set_value("Manual Text Input").run()
                    at.text_area(key="ingredient_input").set_value("Corn meal, palm oil, salt, spices.")
                    at.button(key="manual_analyze_btn").click().run()
                    self.assertEqual(len(at.exception), 0)
                    rec_manual = at.session_state["last_recommendation"]
                    self.assertEqual(rec_manual.decision, DECISION_INSUFFICIENT)
                    self.assertIn("Personalized Consumption Recommendation", [s.value for s in at.subheader])
            finally:
                if prev_db_url is None:
                    os.environ.pop("NUTRISCAN_DB_URL", None)
                else:
                    os.environ["NUTRISCAN_DB_URL"] = prev_db_url


if __name__ == "__main__":
    unittest.main()
