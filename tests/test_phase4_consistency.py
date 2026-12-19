"""Regression tests for Phase 4: evidence classification, page separation, and consistency."""

from __future__ import annotations

import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

from assessment import (
    ALLERGY_CONFLICT,
    ALLERGY_UNABLE,
    DIET_CONFLICT,
    DIET_VERIFY,
    EVIDENCE_CONTAINS,
    EVIDENCE_INGREDIENT,
    EVIDENCE_MAY_CONTAIN,
    EVIDENCE_UNAVAILABLE,
    NutritionFacts,
    OCRQualityContext,
    SUITABILITY_CAUTION,
    SUITABILITY_CONFLICT,
    assess_food_product,
)
from authentication import register_user
from consumption_recommender import (
    DECISION_AVOID_CONFLICT,
    DECISION_PORTION_CAUTION,
    QUANTITY_TYPE_NONE,
    recommend_consumption,
)
from database import (
    AllergyRecord,
    RestrictionRecord,
    UserProfileRecord,
    add_user_allergy,
    add_user_restriction,
    init_db,
    list_user_analysis_history,
    upsert_user_profile,
)
from predictor import (
    ADDITIVE_CATEGORIES,
    CATEGORY_DISPLAY_NAMES,
    DEFAULT_THRESHOLD,
    CategoryScore,
    PredictionResult,
)
from product_lookup import _REQUIRED_COLUMNS


def _stub_prediction(
    ingredient_text: str, active_keys: tuple[str, ...] = ("emulsifier",)
) -> PredictionResult:
    scores = tuple(
        CategoryScore(
            key=key,
            display_name=CATEGORY_DISPLAY_NAMES[key],
            confidence=0.88 if key in active_keys else 0.04,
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


def _sample_products_df() -> pd.DataFrame:
    def _row(**overrides: object) -> dict[str, object]:
        row: dict[str, object] = {col: np.nan for col in _REQUIRED_COLUMNS}
        row.update(
            {
                "code": "8901000000001",
                "product_name": "Product",
                "brands": "TestBrand",
                "categories": "Snacks",
                "ingredients_text": "Potato, Vegetable Oil, Salt",
                "image_url": "",
                "quantity": "50 g",
                "serving_size": "25 g",
                "allergens": "",
                "allergens_en": "",
                "traces": "",
                "traces_en": "",
                "additives_n": 0,
                "additives": "",
                "additives_tags": "",
                "additives_en": "",
                "nutrition_available": True,
            }
        )
        row.update(overrides)
        return row

    return pd.DataFrame(
        [
            _row(
                code="8901491102011",
                product_name="Crunchy Spiced Chips",
                brands="SnackCo",
                quantity="50 g",
                serving_size="25 g",
                ingredients_text="Potato, Edible Vegetable Oil (Palmolein), Spices & Condiments, Iodised Salt",
                allergens="",
                allergens_en="",
                traces="en:milk",
                traces_en="Milk",
                **{
                    "energy-kcal_100g": 520.0,
                    "fat_100g": 30.0,
                    "saturated-fat_100g": 12.0,
                    "trans-fat_100g": 0.0,
                    "carbohydrates_100g": 54.0,
                    "sugars_100g": 2.0,
                    "added-sugars_100g": 0.0,
                    "fiber_100g": 4.0,
                    "proteins_100g": 7.0,
                    "sodium_100g": 0.60,
                },
            ),
            _row(
                code="8901491102012",
                product_name="Creamy Cheese Crackers",
                brands="BakeCo",
                quantity="100 g",
                serving_size="20 g",
                ingredients_text="Refined Wheat Flour, Palm Oil, Whey Powder, Milk Solids, Salt",
                allergens="en:milk,en:gluten",
                allergens_en="Milk, Gluten",
                traces="",
                traces_en="",
                **{
                    "energy-kcal_100g": 480.0,
                    "fat_100g": 20.0,
                    "saturated-fat_100g": 9.0,
                    "trans-fat_100g": 0.0,
                    "carbohydrates_100g": 65.0,
                    "sugars_100g": 6.0,
                    "added-sugars_100g": 3.0,
                    "fiber_100g": 2.0,
                    "proteins_100g": 8.0,
                    "sodium_100g": 0.50,
                },
            ),
        ]
    )


class TestPhase4ConsistencyAndUI(unittest.TestCase):
    """Covers CONTAINS vs MAY CONTAIN evidence, page separation, stale state, and basis math."""

    def test_distinct_ingredient_contains_may_contain_and_unavailable_evidence(self) -> None:
        profile = UserProfileRecord(
            profile_id=1,
            user_id=1,
            date_of_birth=None,
            dietary_preference="None / General",
            nutritional_goal="Balanced nutrition",
        )
        milk_allergy = (AllergyRecord(allergy_id=1, user_id=1, allergen_name="Milk", severity="Severe"),)
        soy_allergy = (AllergyRecord(allergy_id=2, user_id=1, allergen_name="Soy", severity="Moderate"),)
        nut_allergy = (AllergyRecord(allergy_id=3, user_id=1, allergen_name="Peanut", severity="Severe"),)

        # 1. Ingredient list match
        res_ing = assess_food_product(
            ingredient_text="Sugar, cocoa butter, whole milk powder, salt.",
            prediction=_stub_prediction("milk", active_keys=()),
            profile=profile,
            allergies=milk_allergy,
            restrictions=(),
            allergen_declaration="CONTAINS: Milk.",
            ocr_context=OCRQualityContext(is_ocr_input=False, data_source="product_dataset"),
        )
        self.assertEqual(res_ing.allergy_findings[0].status, ALLERGY_CONFLICT)
        self.assertEqual(res_ing.allergy_findings[0].evidence_type, EVIDENCE_INGREDIENT)
        self.assertIn("Milk-derived ingredient detected in the ingredient list", res_ing.allergy_findings[0].reason)

        # 2. CONTAINS-only match (not listed in ingredient list)
        res_contains = assess_food_product(
            ingredient_text="Sugar, cocoa butter, natural flavour.",
            prediction=_stub_prediction("cocoa", active_keys=()),
            profile=profile,
            allergies=soy_allergy,
            restrictions=(),
            allergen_declaration="CONTAINS (Open Food Facts allergens): Soy.",
            ocr_context=OCRQualityContext(is_ocr_input=False, data_source="product_dataset"),
        )
        self.assertEqual(res_contains.allergy_findings[0].status, ALLERGY_CONFLICT)
        self.assertEqual(res_contains.allergy_findings[0].evidence_type, EVIDENCE_CONTAINS)
        self.assertIn("Declared under CONTAINS", res_contains.allergy_findings[0].reason)

        # 3. MAY CONTAIN-only match (must NOT claim ingredient detected, still blocks consumption for allergy)
        res_trace = assess_food_product(
            ingredient_text="Potatoes, vegetable oil, salt.",
            prediction=_stub_prediction("potato", active_keys=()),
            profile=profile,
            allergies=nut_allergy,
            restrictions=(),
            allergen_declaration="MAY CONTAIN (Open Food Facts traces): Peanut.",
            ocr_context=OCRQualityContext(is_ocr_input=False, data_source="product_dataset"),
        )
        self.assertEqual(res_trace.allergy_findings[0].status, ALLERGY_CONFLICT)
        self.assertEqual(res_trace.allergy_findings[0].evidence_type, EVIDENCE_MAY_CONTAIN)
        self.assertIn("Precautionary", res_trace.allergy_findings[0].reason)
        self.assertNotIn("ingredient list", res_trace.allergy_findings[0].reason.lower())

        rec_trace = recommend_consumption(assessment=res_trace, nutrition_facts=None, profile=profile)
        self.assertEqual(rec_trace.decision, DECISION_AVOID_CONFLICT)
        self.assertEqual(rec_trace.quantity_guidance_type, QUANTITY_TYPE_NONE)

        # 4. Unavailable allergen information
        res_unavail = assess_food_product(
            ingredient_text="Potatoes, vegetable oil, salt.",
            prediction=_stub_prediction("potato", active_keys=()),
            profile=profile,
            allergies=milk_allergy,
            restrictions=(),
            allergen_declaration="",
            ocr_context=OCRQualityContext(is_ocr_input=False, data_source="product_dataset"),
        )
        self.assertEqual(res_unavail.allergy_findings[0].status, ALLERGY_UNABLE)
        self.assertEqual(res_unavail.allergy_findings[0].evidence_type, EVIDENCE_UNAVAILABLE)

    def test_lactose_free_ingredient_conflict_vs_may_contain_precautionary_warning(self) -> None:
        profile = UserProfileRecord(
            profile_id=1,
            user_id=1,
            date_of_birth=None,
            dietary_preference="None / General",
            nutritional_goal="Balanced nutrition",
        )
        lactose_free = (RestrictionRecord(restriction_id=1, user_id=1, restriction_name="Lactose-free"),)
        facts = NutritionFacts(
            calories=520.0,
            total_fat_g=30.0,
            saturated_fat_g=12.0,
            trans_fat_g=0.0,
            sodium_mg=600.0,
            total_carbohydrates_g=54.0,
            fiber_g=4.0,
            total_sugar_g=2.0,
            added_sugar_g=0.0,
            protein_g=7.0,
            serving_size="25 g",
            value_basis="per_100g",
            is_confirmed=True,
        )

        # Case A: milk as an actual ingredient -> Conflict & blocked quantity
        ing_milk = "Potato, Edible Vegetable Oil, Milk Solids, Salt."
        assess_ing = assess_food_product(
            ingredient_text=ing_milk,
            prediction=_stub_prediction(ing_milk, active_keys=()),
            profile=profile,
            allergies=(),
            restrictions=lactose_free,
            allergen_declaration="CONTAINS (Open Food Facts allergens): Milk.",
            ocr_context=OCRQualityContext(is_ocr_input=False, data_source="product_dataset"),
            nutrition_facts=facts,
        )
        self.assertEqual(assess_ing.overall_suitability, SUITABILITY_CONFLICT)
        self.assertEqual(assess_ing.restriction_findings[0].status, DIET_CONFLICT)
        self.assertEqual(assess_ing.restriction_findings[0].evidence_type, EVIDENCE_INGREDIENT)
        self.assertIn(
            "Milk-derived ingredient detected in the ingredient list",
            assess_ing.restriction_findings[0].reason,
        )
        rec_ing = recommend_consumption(assessment=assess_ing, nutrition_facts=facts, profile=profile)
        self.assertEqual(rec_ing.decision, DECISION_AVOID_CONFLICT)
        self.assertIsNone(rec_ing.suggested_quantity)

        # Case B: milk ONLY in MAY CONTAIN traces -> Precautionary warning, NOT ingredient conflict
        ing_plain = "Potato, Edible Vegetable Oil, Spices, Iodised Salt."
        assess_trace = assess_food_product(
            ingredient_text=ing_plain,
            prediction=_stub_prediction(ing_plain, active_keys=()),
            profile=profile,
            allergies=(),
            restrictions=lactose_free,
            allergen_declaration="MAY CONTAIN (Open Food Facts traces): Milk.",
            ocr_context=OCRQualityContext(is_ocr_input=False, data_source="product_dataset"),
            nutrition_facts=facts,
        )
        self.assertEqual(assess_trace.overall_suitability, SUITABILITY_CAUTION)
        self.assertEqual(assess_trace.restriction_findings[0].status, DIET_VERIFY)
        self.assertEqual(assess_trace.restriction_findings[0].evidence_type, EVIDENCE_MAY_CONTAIN)
        self.assertIn(
            "Precautionary milk cross-contact warning is recorded in the product dataset",
            assess_trace.restriction_findings[0].reason,
        )
        self.assertNotIn("ingredient list", assess_trace.restriction_findings[0].reason.lower())

        rec_trace = recommend_consumption(assessment=assess_trace, nutrition_facts=facts, profile=profile)
        self.assertEqual(rec_trace.decision, DECISION_PORTION_CAUTION)

        # Serialization preserves evidence_type for History
        serialized = assess_trace.to_dict()
        self.assertEqual(
            serialized["restriction_findings"][0]["evidence_type"],
            EVIDENCE_MAY_CONTAIN,
        )

    def test_nutrition_basis_and_serving_size_scaling_consistency(self) -> None:
        profile = UserProfileRecord(
            profile_id=1,
            user_id=1,
            date_of_birth=None,
            dietary_preference="None / General",
            nutritional_goal="Balanced nutrition",
        )
        pred = _stub_prediction("Potato, Sunflower Oil, Salt", active_keys=())
        # 400 kcal per 100g with 25g serving size -> 100 kcal per 1 serving (0.25x), missing fiber stays None
        facts = NutritionFacts(
            calories=400.0,
            total_fat_g=16.0,
            saturated_fat_g=2.0,
            trans_fat_g=0.0,
            sodium_mg=200.0,
            total_carbohydrates_g=56.0,
            fiber_g=None,
            total_sugar_g=4.0,
            added_sugar_g=0.0,
            protein_g=8.0,
            serving_size="25 g",
            value_basis="per_100g",
            is_confirmed=True,
        )
        assessment = assess_food_product(
            ingredient_text="Potato, Sunflower Oil, Salt",
            prediction=pred,
            profile=profile,
            allergies=(),
            restrictions=(),
            allergen_declaration="CONTAINS: None.",
            nutrition_facts=facts,
        )
        rec = recommend_consumption(assessment=assessment, nutrition_facts=facts, profile=profile)
        self.assertAlmostEqual(rec.calories_for_suggested_quantity or 0.0, 100.0, places=2)
        self.assertAlmostEqual(rec.suggested_nutrients["trans_fat_g"] or 0.0, 0.0, places=2)
        self.assertIsNone(rec.suggested_nutrients["fiber_g"])

    def test_apptest_pages_separation_history_distinction_and_product_switching(self) -> None:
        sample_df = _sample_products_df()

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            db_file = Path(tmp) / "phase4_apptest.db"
            prev_db_url = os.environ.get("NUTRISCAN_DB_URL")
            os.environ["NUTRISCAN_DB_URL"] = f"sqlite:///{db_file.as_posix()}"
            try:
                import streamlit as st

                st.cache_data.clear()
                st.cache_resource.clear()

                _, sf = init_db(f"sqlite:///{db_file.as_posix()}")
                user = register_user(sf, "PhaseFourUser", "p4@example.com", "StrongPass1!")
                upsert_user_profile(sf, user.user_id, None, "None / General", "Balanced nutrition")
                add_user_restriction(sf, user.user_id, "Lactose-free")
                add_user_allergy(sf, user.user_id, "Soy", "Moderate")

                with (
                    patch("product_lookup.load_product_dataset", return_value=sample_df),
                    patch("app.load_product_dataset", return_value=sample_df),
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
                    at = AppTest.from_file("app.py", default_timeout=30)
                    at.run()

                    # Login
                    at.text_input[0].set_value("p4@example.com")
                    at.text_input[1].set_value("StrongPass1!")
                    [b for b in at.button if "Sign In" in b.label][0].click().run()

                    # Verify Dashboard overview is compact (does not dump full allergies/restrictions details)
                    self.assertEqual(at.session_state["active_nav"], "Personal Dashboard")
                    dash_md = " ".join(str(m.value) for m in at.markdown)
                    self.assertIn("Recent Five Analyses", dash_md)
                    self.assertNotIn("Personal Profile Summary", dash_md)
                    self.assertNotIn("Your Allergies", dash_md)

                    # Navigate to Profile & confirm two-column Allergies & Dietary Restrictions present
                    at.button(key="dash_goto_profile").click().run()
                    self.assertEqual(at.session_state["active_nav"], "Profile, Allergies & Restrictions")
                    profile_md = " ".join(str(m.value) for m in at.markdown)
                    profile_expanders = " ".join(ex.label for ex in at.expander)
                    self.assertIn("#### Allergies", profile_md)
                    self.assertIn("#### Dietary Restrictions", profile_md)
                    self.assertIn("Lactose-free", profile_expanders)
                    self.assertIn("Soy", profile_expanders)

                    # Navigate to Food Analysis -> Dataset Search
                    at.sidebar.radio[0].set_value("Analyze Food Label").run()
                    at.radio(key="input_mode").set_value("Search Product by Name / Brand").run()
                    at.text_input(key="product_search_query").set_value("Chips")
                    at.button(key="product_search_btn").click().run()
                    at.button(key="dataset_confirm_product_btn").click().run()
                    at.button(key="dataset_analyze_btn").click().run()

                    assess = at.session_state["last_assessment"]
                    self.assertIsNotNone(assess)
                    self.assertEqual(assess.restriction_findings[0].status, DIET_VERIFY)
                    self.assertEqual(assess.restriction_findings[0].evidence_type, EVIDENCE_MAY_CONTAIN)

                    # Verify History page displays the 6 collapsible sections + MAY CONTAIN wording
                    at.sidebar.radio[0].set_value("Analysis History").run()
                    expander_labels = [ex.label for ex in at.expander]
                    for expected_section in (
                        "1. Product Details and Provenance",
                        "2. Ingredients and Allergen Declaration",
                        "3. AI Additive Predictions",
                        "4. Saved Nutrition Facts",
                        "5. Personalized Assessment",
                        "6. Consumption Recommendation",
                    ):
                        self.assertTrue(
                            any(expected_section in lbl for lbl in expander_labels),
                            msg=f"Missing history section: {expected_section}",
                        )
                    hist_md = " ".join(str(m.value) for m in at.markdown)
                    self.assertIn("Allergen declared under MAY CONTAIN", hist_md)
                    self.assertIn("Precautionary milk cross-contact warning", hist_md)

                    # Verify Dashboard Saved Analyses metric matches Analysis History count (1)
                    at.sidebar.radio[0].set_value("Personal Dashboard").run()
                    saved_metric = [m for m in at.metric if m.label == "Saved Analyses"][0]
                    self.assertEqual(saved_metric.value, "1")
                    saved_rows = list_user_analysis_history(sf, user.user_id, limit=50)
                    self.assertEqual(len(saved_rows), 1)
                    payload = json.loads(saved_rows[0].analysis_result)
                    self.assertEqual(
                        payload["personalized_assessment"]["restriction_findings"][0]["evidence_type"],
                        EVIDENCE_MAY_CONTAIN,
                    )

                    # Verify product switching clears stale prediction/assessment/recommendation & reloads data
                    at.button(key="dash_goto_analyzer").click().run()
                    at.radio(key="input_mode").set_value("Search Product by Name / Brand").run()
                    at.text_input(key="product_search_query").set_value("Crackers")
                    at.button(key="product_search_btn").click().run()
                    self.assertIsNone(at.session_state["last_prediction"])
                    self.assertIsNone(at.session_state["last_assessment"])
                    self.assertIsNone(at.session_state["last_recommendation"])
                    self.assertFalse(at.session_state["dataset_product_confirmed"])

                    at.button(key="dataset_confirm_product_btn").click().run()
                    self.assertIn("Whey Powder", at.session_state["dataset_ingredients_text"])
                    self.assertEqual(at.session_state["nut_field_calories"], "480")
                    at.button(key="dataset_analyze_btn").click().run()

                    crackers_assess = at.session_state["last_assessment"]
                    self.assertEqual(crackers_assess.restriction_findings[0].status, DIET_CONFLICT)
                    self.assertEqual(
                        crackers_assess.restriction_findings[0].evidence_type, EVIDENCE_INGREDIENT
                    )
                    self.assertEqual(
                        at.session_state["last_recommendation"].decision, DECISION_AVOID_CONFLICT
                    )
            finally:
                if prev_db_url is None:
                    os.environ.pop("NUTRISCAN_DB_URL", None)
                else:
                    os.environ["NUTRISCAN_DB_URL"] = prev_db_url


if __name__ == "__main__":
    unittest.main()
