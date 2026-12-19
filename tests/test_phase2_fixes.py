"""Regression tests for Phase 2 safety, provenance, OCR, and reliability fixes."""

from __future__ import annotations

import io
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image, ImageDraw, ImageFilter
from streamlit.testing.v1 import AppTest

from assessment import (
    ALLERGY_CONFLICT,
    ALLERGY_NO_MATCH,
    ALLERGY_UNABLE,
    NutritionFacts,
    OCRQualityContext,
    SUITABILITY_INSUFFICIENT,
    SUITABILITY_SUITABLE,
    assess_food_product,
)
from authentication import login_session, logout_session, register_user
from consumption_recommender import (
    DECISION_INSUFFICIENT,
    DECISION_PORTION_CAUTION,
    recommend_consumption,
)
from database import (
    add_user_allergy,
    init_db,
    list_user_allergies,
    list_user_analysis_history,
    list_user_restrictions,
    upsert_user_profile,
)
from ocr_processor import (
    OCRLine,
    extract_ingredients_section,
    extract_text_from_image,
)
from predictor import (
    ADDITIVE_CATEGORIES,
    CATEGORY_DISPLAY_NAMES,
    DEFAULT_THRESHOLD,
    CategoryScore,
    PredictionResult,
)
from product_lookup import ProductRecord


def _stub_prediction(ingredient_text: str, active_keys: tuple[str, ...] = ()) -> PredictionResult:
    scores = tuple(
        CategoryScore(
            key=key,
            display_name=CATEGORY_DISPLAY_NAMES[key],
            confidence=0.87 if key in active_keys else 0.04,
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


def _png_bytes(width: int = 500, height: int = 240, blur_radius: float = 0.0) -> bytes:
    img = Image.new("RGB", (width, height), color="white")
    draw = ImageDraw.Draw(img)
    draw.rectangle([20, 20, width - 20, height - 20], outline="black", width=2)
    draw.text((40, 60), "INGREDIENTS: Wheat flour, sugar, salt", fill="black")
    if blur_radius > 0:
        img = img.filter(ImageFilter.GaussianBlur(radius=blur_radius))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


class TestPhase2SafetyAndReliability(unittest.TestCase):
    """Covers Phase 2 allergen precision, sugar masking, provenance, OCR, and AppTest DB reliability."""

    def test_allergen_no_reverse_tree_nut_expansion_and_ambiguous_distinction(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            eng, sf = init_db(f"sqlite:///{(Path(tmp) / 'allergen_p2.db').as_posix()}")
            try:
                user = register_user(sf, "NutUser", "nut@example.com", "StrongPass1!")
                add_user_allergy(sf, user.user_id, "Almond", "Severe")
                prof = upsert_user_profile(sf, user.user_id, nutritional_goal="")
                allergies = list_user_allergies(sf, user.user_id)

                # 1. Product contains Cashews & Walnuts (NO Almond, NO generic "tree nuts") -> NO MATCH
                ing_cashew = "Wheat flour, roasted cashews, walnut pieces, sugar, salt."
                res_cashew = assess_food_product(
                    ing_cashew,
                    _stub_prediction(ing_cashew),
                    prof,
                    allergies,
                    (),
                    allergen_declaration="CONTAINS: WHEAT, CASHEWS, WALNUTS.",
                )
                self.assertEqual(res_cashew.allergy_findings[0].status, ALLERGY_NO_MATCH)
                self.assertEqual(res_cashew.overall_suitability, SUITABILITY_SUITABLE)

                # 2. Product contains Almond flour -> CONFLICT
                ing_almond = "Almond flour, cane sugar, cocoa powder."
                res_almond = assess_food_product(
                    ing_almond,
                    _stub_prediction(ing_almond),
                    prof,
                    allergies,
                    (),
                    allergen_declaration="CONTAINS: ALMOND.",
                )
                self.assertEqual(res_almond.allergy_findings[0].status, ALLERGY_CONFLICT)

                # 3. Product states only ambiguous generic "tree nuts" -> UNABLE (requires verification)
                ing_generic = "Rolled oats, honey, roasted tree nuts."
                res_generic = assess_food_product(
                    ing_generic,
                    _stub_prediction(ing_generic),
                    prof,
                    allergies,
                    (),
                    allergen_declaration="CONTAINS: TREE NUTS.",
                )
                self.assertEqual(res_generic.allergy_findings[0].status, ALLERGY_UNABLE)
                self.assertIn("tree nuts", res_generic.allergy_findings[0].matched_terms)
                self.assertEqual(res_generic.overall_suitability, SUITABILITY_INSUFFICIENT)

                # 4. Cashew, Walnut, Peanut (arachis oil), Sesame (til), Soy (generic lecithin ambiguous vs soy lecithin conflict)
                u2 = register_user(sf, "MultiAllergy", "multi@example.com", "StrongPass1!")
                add_user_allergy(sf, u2.user_id, "Peanut", "Severe")
                add_user_allergy(sf, u2.user_id, "Soy", "Moderate")
                add_user_allergy(sf, u2.user_id, "Cashew", "Severe")
                add_user_allergy(sf, u2.user_id, "Walnut", "Moderate")
                u2_all = list_user_allergies(sf, u2.user_id)

                res_multi = assess_food_product(
                    "Refined wheat flour, arachis oil, lecithin, sesame seeds.",
                    _stub_prediction("Refined wheat flour, arachis oil, lecithin, sesame seeds."),
                    None,
                    u2_all,
                    (),
                    allergen_declaration="CONTAINS: PEANUTS.",
                )
                statuses = {f.allergen_name: f.status for f in res_multi.allergy_findings}
                self.assertEqual(statuses["Peanut"], ALLERGY_CONFLICT)
                self.assertEqual(statuses["Soy"], ALLERGY_UNABLE)  # ambiguous 'lecithin'
                self.assertEqual(statuses["Cashew"], ALLERGY_NO_MATCH)
                self.assertEqual(statuses["Walnut"], ALLERGY_NO_MATCH)
            finally:
                eng.dispose()

    def test_nutritional_recommendation_independent_total_and_added_sugars(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            eng, sf = init_db(f"sqlite:///{(Path(tmp) / 'sugar_p2.db').as_posix()}")
            try:
                user = register_user(sf, "SugarP2", "sugp2@example.com", "StrongPass1!")
                prof = upsert_user_profile(sf, user.user_id, nutritional_goal="")
                ingredients = "Fruit puree, sugar, milk solids."
                # added_sugar = 6.0 (moderate >5, <10) AND total_sugar = 24.0 (high >= 18)
                facts = NutritionFacts(
                    serving_size="1 bottle (250ml)",
                    calories=180.0,
                    total_fat_g=2.0,
                    saturated_fat_g=1.0,
                    trans_fat_g=0.0,
                    sodium_mg=60.0,
                    total_sugar_g=24.0,
                    added_sugar_g=6.0,
                    protein_g=2.0,
                    value_basis="per_serving",
                    is_confirmed=True,
                )
                assess = assess_food_product(
                    ingredients,
                    _stub_prediction(ingredients),
                    prof,
                    (),
                    (),
                    nutrition_facts=facts,
                )
                rec = recommend_consumption(assess, facts, prof)
                self.assertEqual(rec.decision, DECISION_PORTION_CAUTION)
                self.assertEqual(rec.portion_multiplier, 0.5)
                self.assertEqual(rec.suggested_nutrients["total_sugar_g"], 12.0)
                self.assertEqual(rec.suggested_nutrients["added_sugar_g"], 3.0)
                self.assertTrue(
                    any("Total sugars: 24.0 g" in note for note in rec.nutritional_considerations)
                )
                self.assertTrue(
                    any("Added sugars: 6.0 g" in note for note in rec.nutritional_considerations)
                )
            finally:
                eng.dispose()

    def test_dataset_provenance_distinct_from_ocr_and_missing_dataset_allergens_never_safe(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            eng, sf = init_db(f"sqlite:///{(Path(tmp) / 'prov_p2.db').as_posix()}")
            try:
                user = register_user(sf, "ProvUser", "prov@example.com", "StrongPass1!")
                add_user_allergy(sf, user.user_id, "Milk", "Severe")
                prof = upsert_user_profile(sf, user.user_id, nutritional_goal="Low sugar")
                allergies = list_user_allergies(sf, user.user_id)

                # Case A: Dataset product WITH allergen declaration
                rec_with_decl = ProductRecord(
                    code="123456",
                    product_name="Dairy Bar",
                    brands="BrandX",
                    categories="Snacks",
                    quantity="50 g",
                    serving_size="25 g",
                    image_url="",
                    ingredients_text="Sugar, cocoa butter, milk solids.",
                    allergens="Milk",
                    traces="",
                    additives="",
                    additives_n=0,
                    nutrition_facts=NutritionFacts(
                        serving_size="25 g",
                        calories=520.0,
                        total_sugar_g=48.0,
                        value_basis="per_100g",
                        is_confirmed=False,
                    ),
                    has_ingredients=True,
                    has_nutrition=True,
                    has_allergen_info=True,
                    is_incomplete=False,
                    completeness_warnings=(),
                )
                assess_a = assess_food_product(
                    rec_with_decl.ingredients_text,
                    _stub_prediction(rec_with_decl.ingredients_text),
                    prof,
                    allergies,
                    (),
                    allergen_declaration=rec_with_decl.build_allergen_declaration(),
                    ocr_context=OCRQualityContext(is_ocr_input=False, data_source="product_dataset"),
                    nutrition_facts=rec_with_decl.nutrition_facts,
                )
                self.assertEqual(assess_a.data_source, "product_dataset")
                self.assertIn("Dataset Allergen Declaration", assess_a.allergy_findings[0].match_sources)
                self.assertNotIn("OCR Allergen Declaration", assess_a.allergy_findings[0].match_sources)

                # Case B: Dataset product WITHOUT allergen/trace tags -> never verified safe, withholds portion
                rec_no_decl = ProductRecord(
                    code="654321",
                    product_name="Plain Oats",
                    brands="BrandY",
                    categories="Breakfast",
                    quantity="500 g",
                    serving_size="40 g",
                    image_url="",
                    ingredients_text="Rolled oats, cane sugar.",
                    allergens="",
                    traces="",
                    additives="",
                    additives_n=0,
                    nutrition_facts=NutritionFacts(
                        serving_size="40 g",
                        calories=380.0,
                        total_sugar_g=10.0,
                        value_basis="per_100g",
                        is_confirmed=False,
                    ),
                    has_ingredients=True,
                    has_nutrition=True,
                    has_allergen_info=False,
                    is_incomplete=False,
                    completeness_warnings=(),
                )
                assess_b = assess_food_product(
                    rec_no_decl.ingredients_text,
                    _stub_prediction(rec_no_decl.ingredients_text),
                    prof,
                    allergies,
                    (),
                    allergen_declaration=rec_no_decl.build_allergen_declaration(),
                    ocr_context=OCRQualityContext(is_ocr_input=False, data_source="product_dataset"),
                    nutrition_facts=rec_no_decl.nutrition_facts,
                )
                self.assertEqual(assess_b.allergy_findings[0].status, ALLERGY_UNABLE)
                self.assertTrue(any("dataset" in u.lower() for u in assess_b.uncertainties))
                rec_out = recommend_consumption(assess_b, rec_no_decl.nutrition_facts, prof)
                self.assertEqual(rec_out.decision, DECISION_INSUFFICIENT)
                self.assertIsNone(rec_out.suggested_quantity)
            finally:
                eng.dispose()

    def test_ocr_heading_tightening_colonless_allergen_two_column_blurry_and_rotation(self) -> None:
        # 1. Marketing slogan "100% Natural Ingredients" must NOT count as Ingredients heading
        ing, _raw, found, _decl = extract_ingredients_section(
            ["Brand Cookies", "Made with 100% Natural Ingredients", "Net Wt 150g"]
        )
        self.assertFalse(found)
        self.assertEqual(ing, "")

        # 2. Colonless allergen footer & two-column layout
        boxes = (
            OCRLine("Nutrition Facts", 0.99, 10, 10, 32, 200),
            OCRLine("Calories 150", 0.98, 40, 10, 62, 180),
            OCRLine("INGREDIENTS: Wheat flour,", 0.98, 10, 320, 32, 650),
            OCRLine("sugar, palm oil.", 0.97, 40, 320, 62, 560),
            OCRLine("CONTAINS WHEAT AND MILK", 0.96, 70, 320, 92, 620),
        )
        ing_2, _, found_2, decl_2 = extract_ingredients_section(boxes)
        self.assertTrue(found_2)
        self.assertEqual(ing_2, "Wheat flour, sugar, palm oil.")
        self.assertIn("CONTAINS WHEAT AND MILK", decl_2)

        # 3. Blurry image sets is_blurry=True and keeps warning
        blurry_bytes = _png_bytes(500, 220, blur_radius=6.0)
        class _StaticEngine:
            def predict(self, _img: np.ndarray) -> list[dict[str, object]]:
                return [
                    {
                        "rec_texts": ["INGREDIENTS: Wheat flour, sugar."],
                        "rec_scores": [0.91],
                        "dt_polys": [[[10, 10], [300, 10], [300, 35], [10, 35]]],
                    }
                ]
        blur_res = extract_text_from_image(blurry_bytes, _StaticEngine(), filename="blur.png")
        self.assertTrue(blur_res.is_blurry)
        self.assertTrue(blur_res.ingredients_section_found)

        # 4. Rotated image recovery: 0 deg returns vertical/unreadable orientation, 90 deg CW returns valid Ingredients!
        sharp_bytes = _png_bytes(500, 240, blur_radius=0.0)
        class _OrientationEngine:
            def __init__(self) -> None:
                self.calls = 0

            def predict(self, img: np.ndarray) -> list[dict[str, object]]:
                self.calls += 1
                h, w = img.shape[:2]
                # Original cropped landscape PNG has w > h; 90-deg rotated has h > w.
                if h > w:
                    return [
                        {
                            "rec_texts": ["INGREDIENTS: Wheat flour, sugar, soy lecithin."],
                            "rec_scores": [0.96],
                            "dt_polys": [[[10, 10], [350, 10], [350, 35], [10, 35]]],
                        }
                    ]
                return [
                    {
                        "rec_texts": ["GARBLED"],
                        "rec_scores": [0.35],
                        "dt_polys": [[[10, 10], [20, 10], [20, 120], [10, 120]]],
                    }
                ]

        rot_engine = _OrientationEngine()
        rot_res = extract_text_from_image(sharp_bytes, rot_engine, filename="rotated.png")
        self.assertTrue(rot_res.ingredients_section_found)
        self.assertIn("Wheat flour, sugar, soy lecithin.", rot_res.extracted_ingredients)
        self.assertGreaterEqual(rot_engine.calls, 2)
        self.assertTrue(any("rotated" in w.lower() for w in rot_res.warnings))

    def test_apptest_duplicate_history_prevention_profile_forms_and_user_isolation(self) -> None:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            db_file = Path(tmp) / "phase2_apptest.db"
            prev_db_url = os.environ.get("NUTRISCAN_DB_URL")
            os.environ["NUTRISCAN_DB_URL"] = f"sqlite:///{db_file.as_posix()}"
            try:
                import streamlit as st
                st.cache_data.clear()
                st.cache_resource.clear()

                with (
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
                ):
                    at = AppTest.from_file("app.py", default_timeout=25)
                    at.run()

                    # Register User A
                    at.text_input[2].set_value("UserAlpha")
                    at.text_input[3].set_value("alpha@example.com")
                    at.text_input[4].set_value("StrongPass1!")
                    at.text_input[5].set_value("StrongPass1!")
                    [b for b in at.button if "Create Account" in b.label][0].click().run()

                    # 1. Profile forms: Add Allergy & Add Restriction without rerun timeout
                    at.button(key="dash_goto_profile").click().run()
                    [t for t in at.text_input if t.label == "Add Allergen"][0].set_value("Almond")
                    [b for b in at.button if "Add Allergy" in b.label][0].click().run()
                    self.assertEqual(len(at.exception), 0)

                    [t for t in at.text_input if t.label == "Add Dietary Restriction"][0].set_value("Vegan")
                    [b for b in at.button if "Add Restriction" in b.label][0].click().run()
                    self.assertEqual(len(at.exception), 0)

                    _, sf = init_db(f"sqlite:///{db_file.as_posix()}")
                    self.assertEqual(len(list_user_allergies(sf, user_id=1)), 1)
                    self.assertEqual(len(list_user_restrictions(sf, user_id=1)), 1)

                    # 2. Manual Analysis -> Click Analyze Ingredients TWICE -> only 1 history row saved!
                    at.sidebar.radio[0].set_value("Analyze Food Label").run()
                    at.radio(key="input_mode").set_value("Manual Text Input").run()
                    at.text_input(key="last_product_name").set_value("RepeatCookie")
                    at.text_area(key="ingredient_input").set_value("Wheat flour, sugar, soy lecithin.")
                    at.button(key="manual_analyze_btn").click().run()
                    at.button(key="manual_analyze_btn").click().run()

                    hist_a = list_user_analysis_history(sf, user_id=1)
                    self.assertEqual(len(hist_a), 1)

                    # Editing ingredients creates a distinct 2nd entry
                    at.text_area(key="ingredient_input").set_value("Wheat flour, sugar, soy lecithin, salt.")
                    at.button(key="manual_analyze_btn").click().run()
                    self.assertEqual(len(list_user_analysis_history(sf, user_id=1)), 2)

                    # 3. Logout & Register User B -> User A's dynamic UI keys & history are isolated
                    at.button(key="sidebar_logout_btn").click().run()
                    self.assertIsNone(at.session_state["last_saved_signature"])
                    self.assertIsNone(at.session_state["last_prediction"])

                    at.text_input[2].set_value("UserBeta")
                    at.text_input[3].set_value("beta@example.com")
                    at.text_input[4].set_value("StrongPass2!")
                    at.text_input[5].set_value("StrongPass2!")
                    [b for b in at.button if "Create Account" in b.label][0].click().run()
                    self.assertEqual(len(list_user_analysis_history(sf, user_id=2)), 0)
            finally:
                if prev_db_url is None:
                    os.environ.pop("NUTRISCAN_DB_URL", None)
                else:
                    os.environ["NUTRISCAN_DB_URL"] = prev_db_url


if __name__ == "__main__":
    unittest.main()
