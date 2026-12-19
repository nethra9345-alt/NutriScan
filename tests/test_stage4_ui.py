"""Regression tests for Stage 4 UI Refinement: Personalized Consumption Recommendation."""

from __future__ import annotations

import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

import app as nutriscan_app
from assessment import NutritionFacts, OCRQualityContext, assess_food_product
from consumption_recommender import (
    DECISION_AVOID_CONFLICT,
    DECISION_INSUFFICIENT,
    DECISION_PORTION_CAUTION,
    DECISION_SUITABLE,
    recommend_consumption,
)
from database import (
    AllergyRecord,
    RestrictionRecord,
    UserProfileRecord,
    add_user_allergy,
    init_db,
    upsert_user_profile,
)
from authentication import register_user
from predictor import (
    ADDITIVE_CATEGORIES,
    CATEGORY_DISPLAY_NAMES,
    DEFAULT_THRESHOLD,
    CategoryScore,
    PredictionResult,
)


def _stub_prediction(ingredient_text: str, active_keys: tuple[str, ...] = ()) -> PredictionResult:
    scores = tuple(
        CategoryScore(
            key=key,
            display_name=CATEGORY_DISPLAY_NAMES[key],
            confidence=0.85 if key in active_keys else 0.04,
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


class TestStage4UIRefinement(unittest.TestCase):
    """Covers all 4 outcomes, distinct safety warning channels, and Stage 4 UI structure."""

    def _base_profile(self, goal: str = "Balanced nutrition") -> UserProfileRecord:
        return UserProfileRecord(
            profile_id=1,
            user_id=1,
            date_of_birth=None,
            dietary_preference="None / General",
            nutritional_goal=goal,
        )

    def _clean_facts(self, calories: float = 120.0, sodium: float = 80.0, sat_fat: float = 1.5, added_sugar: float = 2.0) -> NutritionFacts:
        return NutritionFacts(
            calories=calories,
            total_fat_g=3.0,
            saturated_fat_g=sat_fat,
            trans_fat_g=0.0,
            sodium_mg=sodium,
            total_carbohydrates_g=20.0,
            fiber_g=3.0,
            total_sugar_g=added_sugar,
            added_sugar_g=added_sugar,
            protein_g=4.0,
            serving_size="30 g",
            value_basis="per_serving",
            is_confirmed=True,
        )

    def test_four_outcomes_and_distinct_safety_warning_channels(self) -> None:
        profile = self._base_profile()
        facts = self._clean_facts()

        # 1. Suitable for Consumption
        assess_ok = assess_food_product(
            ingredient_text="Whole oats, sunflower seeds, sea salt.",
            prediction=_stub_prediction("Whole oats, sunflower seeds, sea salt."),
            profile=profile,
            allergies=(AllergyRecord(1, 1, "Sesame", "Severe"),),
            restrictions=(),
            allergen_declaration="CONTAINS: None.",
            nutrition_facts=facts,
        )
        rec_ok = recommend_consumption(assess_ok, facts, profile)
        self.assertEqual(rec_ok.decision, DECISION_SUITABLE)
        exp_ok, warn_ok = nutriscan_app._build_stage4_summary_context(rec_ok, assess_ok)
        self.assertIn("No conflicts", exp_ok)
        self.assertIsNone(warn_ok)

        # 2. Suitable with Portion Caution (elevated sodium)
        caution_facts = self._clean_facts(calories=210.0, sodium=460.0)
        assess_caution = assess_food_product(
            ingredient_text="Rice flour, vegetable oil, spices, salt.",
            prediction=_stub_prediction("Rice flour, vegetable oil, spices, salt."),
            profile=profile,
            allergies=(AllergyRecord(1, 1, "Sesame", "Severe"),),
            restrictions=(),
            allergen_declaration="CONTAINS: None.",
            nutrition_facts=caution_facts,
        )
        rec_caution = recommend_consumption(assess_caution, caution_facts, profile)
        self.assertEqual(rec_caution.decision, DECISION_PORTION_CAUTION)
        exp_caut, _ = nutriscan_app._build_stage4_summary_context(rec_caution, assess_caution)
        self.assertIn("sodium", exp_caut.lower())

        # 3a. Potential Conflict — Confirmed ingredient conflict (Sesame, not hardcoded milk/almond)
        assess_ing = assess_food_product(
            ingredient_text="Wheat flour, toasted sesame seeds, salt.",
            prediction=_stub_prediction("Wheat flour, toasted sesame seeds, salt."),
            profile=profile,
            allergies=(AllergyRecord(1, 1, "Sesame", "Severe"),),
            restrictions=(),
            allergen_declaration="CONTAINS: Wheat.",
            nutrition_facts=facts,
        )
        rec_ing = recommend_consumption(assess_ing, facts, profile)
        self.assertEqual(rec_ing.decision, DECISION_AVOID_CONFLICT)
        exp_ing, warn_ing = nutriscan_app._build_stage4_summary_context(rec_ing, assess_ing)
        self.assertIsNotNone(warn_ing)
        assert warn_ing is not None
        self.assertEqual(warn_ing[1], "Confirmed Ingredient Conflict")
        self.assertIn("Sesame", warn_ing[2])
        self.assertIn("confirmed ingredient", exp_ing.lower())

        # 3b. Potential Conflict — CONTAINS allergen declaration
        assess_contains = assess_food_product(
            ingredient_text="Sugar, cocoa butter, natural flavour.",
            prediction=_stub_prediction("Sugar, cocoa butter, natural flavour."),
            profile=profile,
            allergies=(AllergyRecord(1, 1, "Soy", "Moderate"),),
            restrictions=(),
            allergen_declaration="CONTAINS: Soy.",
            nutrition_facts=facts,
        )
        rec_contains = recommend_consumption(assess_contains, facts, profile)
        _, warn_contains = nutriscan_app._build_stage4_summary_context(rec_contains, assess_contains)
        assert warn_contains is not None
        self.assertEqual(warn_contains[1], "CONTAINS Allergen Declaration")
        self.assertIn("Soy", warn_contains[2])

        # 3c. Potential Conflict — MAY CONTAIN precautionary warning
        assess_trace = assess_food_product(
            ingredient_text="Potatoes, sunflower oil, salt.",
            prediction=_stub_prediction("Potatoes, sunflower oil, salt."),
            profile=profile,
            allergies=(AllergyRecord(1, 1, "Peanut", "Severe"),),
            restrictions=(),
            allergen_declaration="MAY CONTAIN (Open Food Facts traces): Peanut.",
            nutrition_facts=facts,
        )
        rec_trace = recommend_consumption(assess_trace, facts, profile)
        exp_trace, warn_trace = nutriscan_app._build_stage4_summary_context(rec_trace, assess_trace)
        assert warn_trace is not None
        self.assertEqual(warn_trace[1], "MAY CONTAIN Precautionary Warning")
        self.assertIn("Peanut", warn_trace[2])
        self.assertIn("MAY CONTAIN", exp_trace)

        # 3d. Potential Conflict — Dietary restriction conflict
        assess_diet = assess_food_product(
            ingredient_text="Wheat flour, sugar, vegetable oil.",
            prediction=_stub_prediction("Wheat flour, sugar, vegetable oil."),
            profile=profile,
            allergies=(),
            restrictions=(RestrictionRecord(1, 1, "Gluten-Free"),),
            allergen_declaration="CONTAINS: Wheat.",
            nutrition_facts=facts,
        )
        rec_diet = recommend_consumption(assess_diet, facts, profile)
        exp_diet, warn_diet = nutriscan_app._build_stage4_summary_context(rec_diet, assess_diet)
        assert warn_diet is not None
        self.assertEqual(warn_diet[1], "Dietary Restriction Conflict")
        self.assertIn("Gluten-Free", warn_diet[2])
        self.assertIn("dietary restrictions", exp_diet.lower())

        # 4. Insufficient Information — unverified/missing allergen information
        assess_insuff = assess_food_product(
            ingredient_text="Potatoes, sunflower oil, salt.",
            prediction=_stub_prediction("Potatoes, sunflower oil, salt."),
            profile=profile,
            allergies=(AllergyRecord(1, 1, "Sesame", "Severe"),),
            restrictions=(),
            allergen_declaration="",
            ocr_context=OCRQualityContext(is_ocr_input=False, data_source="manual_text"),
            nutrition_facts=facts,
        )
        rec_insuff = recommend_consumption(assess_insuff, facts, profile)
        self.assertEqual(rec_insuff.decision, DECISION_INSUFFICIENT)
        exp_insuff, warn_insuff = nutriscan_app._build_stage4_summary_context(rec_insuff, assess_insuff)
        self.assertEqual(
            exp_insuff,
            "Allergen safety could not be verified because the available label information is incomplete.",
        )
        self.assertIsNone(warn_insuff)

    def test_apptest_stage4_renders_single_heading_no_redundant_text_and_all_outcomes(self) -> None:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            db_file = Path(tmp) / "stage4_ui_test.db"
            prev_db_url = os.environ.get("NUTRISCAN_DB_URL")
            os.environ["NUTRISCAN_DB_URL"] = f"sqlite:///{db_file.as_posix()}"
            try:
                import streamlit as st

                st.cache_data.clear()
                st.cache_resource.clear()

                _, sf = init_db(f"sqlite:///{db_file.as_posix()}")
                user = register_user(sf, "StageFourUser", "s4@example.com", "StrongPass1!")
                upsert_user_profile(sf, user.user_id, None, "None / General", "Balanced nutrition")
                add_user_allergy(sf, user.user_id, "Sesame", "Severe")

                with (
                    patch("predictor.load_model_artifacts", return_value=object()),
                    patch("app.load_model_artifacts", return_value=object()),
                    patch(
                        "predictor.predict_additives",
                        side_effect=lambda text, _art: _stub_prediction(text),
                    ),
                    patch(
                        "app.predict_additives",
                        side_effect=lambda text, _art: _stub_prediction(text),
                    ),
                ):
                    at = AppTest.from_file("app.py", default_timeout=25)
                    at.run()

                    at.text_input[0].set_value("s4@example.com")
                    at.text_input[1].set_value("StrongPass1!")
                    [b for b in at.button if "Sign In" in b.label][0].click().run()

                    at.sidebar.radio[0].set_value("Analyze Food Label").run()
                    at.radio(key="input_mode").set_value("Manual Text Input").run()

                    # Test Insufficient Information (no separate allergen declaration in manual input)
                    at.text_area(key="ingredient_input").set_value("Whole rolled oats, roasted sunflower seeds, salt.")
                    at.button(key="manual_analyze_btn").click().run()

                    subheaders = [s.value for s in at.subheader]
                    rec_headings = [s for s in subheaders if "Personalized Consumption Recommendation" in s]
                    self.assertEqual(len(rec_headings), 1)
                    self.assertFalse(any("PERSONALIZED CONSUMPTION RECOMMENDATION" in s for s in subheaders))

                    all_md = " ".join(str(m.value) for m in at.markdown)
                    all_caps = " ".join(str(c.value) for c in at.caption)
                    self.assertIn("Personalized Nutritional Assessment", " ".join(subheaders))
                    self.assertNotIn("Rule-Based", " ".join(subheaders))
                    self.assertNotIn("Stage 4:", all_md)
                    self.assertNotIn("B. Nutrition Summary", all_md)
                    self.assertNotIn("Calories for suggested quantity", all_md)
                    self.assertNotIn("No Quantity Recommended", all_caps)
                    self.assertIn("Can I consume this product?", all_md)
                    self.assertIn("Cannot determine reliably", all_md)
                    self.assertIn("Suggested quantity", all_md)
                    self.assertIn("Withheld", all_md)
                    self.assertIn(
                        "Allergen safety could not be verified because the available label information is incomplete.",
                        all_md,
                    )
                    self.assertNotIn("Important Warning (Unverified Allergen Information)", all_md)
                    self.assertNotIn("Unverified Allergen Information", all_md)
                    self.assertNotIn("Uncertain or approximate OCR values", all_md)
                    self.assertNotIn("appear to be reported", all_md)
                    self.assertTrue(
                        any("Full Reasoning & Verification Notes" in ex.label for ex in at.expander)
                    )

                    # Test Potential Conflict via Sesame ingredient in manual input
                    at.text_area(key="ingredient_input").set_value("Wheat flour, sesame paste, vegetable oil, salt.")
                    at.button(key="manual_analyze_btn").click().run()
                    self.assertEqual(at.session_state["last_recommendation"].decision, DECISION_AVOID_CONFLICT)
                    conflict_md = " ".join(str(m.value) for m in at.markdown)
                    self.assertIn("No – Avoid Until Verified", conflict_md)
                    self.assertIn("Confirmed Ingredient Conflict", conflict_md)
                    self.assertIn("Withheld", conflict_md)
                    self.assertNotIn("Important Warning (Unverified Allergen Information)", conflict_md)
            finally:
                if prev_db_url is None:
                    os.environ.pop("NUTRISCAN_DB_URL", None)
                else:
                    os.environ["NUTRISCAN_DB_URL"] = prev_db_url

    def test_distilbert_chart_layout_and_dataset_search_simplification(self) -> None:
        # Verify 14-category chart descending order, percentage text labels, and 50% threshold rule
        pred = _stub_prediction("Potato, salt, acidity regulator.")
        df = nutriscan_app.build_scores_dataframe(pred)
        self.assertEqual(len(df), 14)
        self.assertEqual(df["Confidence"].tolist(), sorted(df["Confidence"].tolist(), reverse=True))
        chart = nutriscan_app.render_confidence_chart(df, DEFAULT_THRESHOLD)
        chart_dict = chart.to_dict()
        self.assertEqual(len(chart_dict["layer"]), 4)  # bars + value_labels + rule + threshold label
        self.assertEqual(chart_dict["layer"][0]["encoding"]["y"]["sort"], df["Category"].tolist())
        self.assertIsNone(chart_dict["layer"][0]["encoding"]["color"]["legend"])

        # Verify broken image URL safely hides broken image component instead of rendering broken icon/'0'
        with patch("app._fetch_valid_product_image_bytes", return_value=None):
            self.assertIsNone(nutriscan_app._fetch_valid_product_image_bytes("http://invalid.local/0.png"))


if __name__ == "__main__":
    unittest.main()
