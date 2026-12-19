"""Automated tests for NutriScan personalized assessment and user history isolation."""

from __future__ import annotations

from datetime import date
import json
from pathlib import Path
import tempfile
import unittest

from assessment import (
    ALLERGY_CONFLICT,
    ALLERGY_NO_MATCH,
    ALLERGY_UNABLE,
    DIET_CONFLICT,
    DIET_NO_CONFLICT,
    DIET_VERIFY,
    GOAL_UNAVAILABLE,
    OCRQualityContext,
    SUITABILITY_CAUTION,
    SUITABILITY_CONFLICT,
    SUITABILITY_INSUFFICIENT,
    SUITABILITY_SUITABLE,
    assess_food_product,
)
from authentication import register_user
from database import (
    add_user_allergy,
    add_user_restriction,
    get_user_profile,
    init_db,
    list_user_allergies,
    list_user_analysis_history,
    list_user_restrictions,
    save_analysis_history,
    upsert_user_profile,
)
from predictor import ADDITIVE_CATEGORIES, CategoryScore, PredictionResult, format_category_name


def _make_prediction(
    input_text: str,
    active_keys: tuple[str, ...] = (),
) -> PredictionResult:
    """Build a structured PredictionResult for deterministic unit testing."""
    active_set = set(active_keys)
    scores = tuple(
        CategoryScore(
            key=key,
            display_name=format_category_name(key),
            confidence=0.88 if key in active_set else 0.05,
            predicted=key in active_set,
        )
        for key in ADDITIVE_CATEGORIES
    )
    predicted = tuple(s for s in scores if s.predicted)
    return PredictionResult(
        input_text=input_text,
        threshold=0.5,
        scores=scores,
        predicted_categories=predicted,
        device="cpu",
    )


class TestPersonalizedAssessment(unittest.TestCase):
    """Test suite for Task 2 personalized food assessment and history persistence."""

    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        db_path = Path(self.tmpdir.name) / "test_nutriscan.db"
        self.engine, self.sf = init_db(f"sqlite:///{db_path.as_posix()}")

    def tearDown(self) -> None:
        self.engine.dispose()
        self.tmpdir.cleanup()

    def test_detected_allergen_matches_registered_user_allergy(self) -> None:
        user = register_user(self.sf, "Alice", "alice@example.com", "StrongPass1!")
        add_user_allergy(self.sf, user.user_id, "Soy", "Severe")
        add_user_allergy(self.sf, user.user_id, "Wheat", "Moderate")

        ingredients = (
            "UNBLEACHED ENRICHED FLOUR (WHEAT FLOUR, NIACIN), SUGAR, PALM OIL, SOY LECITHIN."
        )
        allergen_decl = "CONTAINS: WHEAT, SOY."
        pred = _make_prediction(ingredients, active_keys=("emulsifier",))

        result = assess_food_product(
            ingredient_text=ingredients,
            prediction=pred,
            profile=get_user_profile(self.sf, user.user_id),
            allergies=list_user_allergies(self.sf, user.user_id),
            restrictions=list_user_restrictions(self.sf, user.user_id),
            allergen_declaration=allergen_decl,
            ocr_context=OCRQualityContext(
                is_ocr_input=True,
                ingredients_section_found=True,
                is_blurry=False,
                average_confidence=0.96,
            ),
        )

        self.assertEqual(result.overall_suitability, SUITABILITY_CONFLICT)
        self.assertEqual(len(result.allergy_findings), 2)
        for finding in result.allergy_findings:
            self.assertEqual(finding.status, ALLERGY_CONFLICT)
            self.assertIn("OCR Allergen Declaration", finding.match_sources)
            self.assertIn("Ingredient Text", finding.match_sources)
            self.assertTrue(len(finding.matched_terms) >= 1)

    def test_no_match_with_incomplete_ocr_is_unable_to_determine_reliably(self) -> None:
        user = register_user(self.sf, "Bob", "bob@example.com", "StrongPass1!")
        add_user_allergy(self.sf, user.user_id, "Milk", "Severe")

        partial_text = "WATER, SUGAR, CITRIC"
        pred = _make_prediction(partial_text, active_keys=("acidity_regulator",))

        result = assess_food_product(
            ingredient_text=partial_text,
            prediction=pred,
            profile=get_user_profile(self.sf, user.user_id),
            allergies=list_user_allergies(self.sf, user.user_id),
            restrictions=list_user_restrictions(self.sf, user.user_id),
            allergen_declaration="",
            ocr_context=OCRQualityContext(
                is_ocr_input=True,
                ingredients_section_found=False,
                is_blurry=True,
                average_confidence=0.52,
            ),
        )

        self.assertEqual(result.overall_suitability, SUITABILITY_INSUFFICIENT)
        self.assertEqual(result.allergy_findings[0].status, ALLERGY_UNABLE)
        self.assertNotEqual(result.overall_suitability, SUITABILITY_SUITABLE)
        self.assertTrue(any("blurry" in note.lower() for note in result.uncertainties))

    def test_dietary_restriction_conflicts(self) -> None:
        user = register_user(self.sf, "Carol", "carol@example.com", "StrongPass1!")
        add_user_restriction(self.sf, user.user_id, "Vegan")
        add_user_restriction(self.sf, user.user_id, "Gluten-Free")

        ingredients = "Wheat flour, sugar, whey powder, butter, salt."
        pred = _make_prediction(ingredients)

        result = assess_food_product(
            ingredient_text=ingredients,
            prediction=pred,
            profile=get_user_profile(self.sf, user.user_id),
            allergies=[],
            restrictions=list_user_restrictions(self.sf, user.user_id),
        )

        self.assertEqual(result.overall_suitability, SUITABILITY_CONFLICT)
        statuses = {f.rule_name: f.status for f in result.restriction_findings}
        self.assertEqual(statuses["Vegan"], DIET_CONFLICT)
        self.assertEqual(statuses["Gluten-Free"], DIET_CONFLICT)

    def test_ambiguous_ingredients_require_verification(self) -> None:
        user = register_user(self.sf, "Dave", "dave@example.com", "StrongPass1!")
        upsert_user_profile(
            self.sf,
            user.user_id,
            date_of_birth=date(1995, 3, 10),
            dietary_preference="Vegan",
            nutritional_goal="",
        )

        ingredients = "Water, sugar, mono- and diglycerides, natural flavors."
        pred = _make_prediction(ingredients, active_keys=("emulsifier",))

        result = assess_food_product(
            ingredient_text=ingredients,
            prediction=pred,
            profile=get_user_profile(self.sf, user.user_id),
            allergies=[],
            restrictions=[],
        )

        self.assertEqual(result.overall_suitability, SUITABILITY_CAUTION)
        self.assertIsNotNone(result.preference_finding)
        self.assertEqual(result.preference_finding.status, DIET_VERIFY)
        self.assertIn("mono- and diglycerides", result.preference_finding.matched_terms)

    def test_missing_nutritional_information_does_not_fabricate_values(self) -> None:
        user = register_user(self.sf, "Eve", "eve@example.com", "StrongPass1!")
        upsert_user_profile(
            self.sf,
            user.user_id,
            dietary_preference="None / General",
            nutritional_goal="Low sodium",
        )

        ingredients = "Water, sugar, salt, citric acid."
        pred = _make_prediction(ingredients, active_keys=("acidity_regulator",))

        result = assess_food_product(
            ingredient_text=ingredients,
            prediction=pred,
            profile=get_user_profile(self.sf, user.user_id),
            allergies=[],
            restrictions=[],
            nutrition_facts=None,
        )

        self.assertEqual(result.nutritional_goal_finding.status, GOAL_UNAVAILABLE)
        self.assertIn("unavailable", result.nutritional_goal_finding.reason.lower())
        self.assertIn("does not estimate or fabricate", result.nutritional_goal_finding.reason.lower())
        self.assertEqual(result.overall_suitability, SUITABILITY_CAUTION)

    def test_different_assessments_for_two_users_with_different_profiles(self) -> None:
        user_a = register_user(self.sf, "User A", "usera@example.com", "StrongPass1!")
        add_user_allergy(self.sf, user_a.user_id, "Peanuts", "Severe")
        add_user_restriction(self.sf, user_a.user_id, "Gluten-Free")

        user_b = register_user(self.sf, "User B", "userb@example.com", "StrongPass1!")
        add_user_allergy(self.sf, user_b.user_id, "Shellfish", "Mild")
        add_user_restriction(self.sf, user_b.user_id, "Nut-Free")

        ingredients = "Roasted wheat crackers, sunflower oil, sea salt."
        allergen_decl = "CONTAINS: WHEAT."
        pred = _make_prediction(ingredients)

        res_a = assess_food_product(
            ingredient_text=ingredients,
            prediction=pred,
            profile=get_user_profile(self.sf, user_a.user_id),
            allergies=list_user_allergies(self.sf, user_a.user_id),
            restrictions=list_user_restrictions(self.sf, user_a.user_id),
            allergen_declaration=allergen_decl,
        )
        res_b = assess_food_product(
            ingredient_text=ingredients,
            prediction=pred,
            profile=get_user_profile(self.sf, user_b.user_id),
            allergies=list_user_allergies(self.sf, user_b.user_id),
            restrictions=list_user_restrictions(self.sf, user_b.user_id),
            allergen_declaration=allergen_decl,
        )

        self.assertEqual(res_a.overall_suitability, SUITABILITY_CONFLICT)
        self.assertEqual(res_a.restriction_findings[0].status, DIET_CONFLICT)

        self.assertEqual(res_b.overall_suitability, SUITABILITY_SUITABLE)
        self.assertEqual(res_b.allergy_findings[0].status, ALLERGY_NO_MATCH)
        self.assertEqual(res_b.restriction_findings[0].status, DIET_NO_CONFLICT)

    def test_user_specific_history_persistence_and_isolation(self) -> None:
        user_a = register_user(self.sf, "Hist A", "hista@example.com", "StrongPass1!")
        user_b = register_user(self.sf, "Hist B", "histb@example.com", "StrongPass1!")
        add_user_allergy(self.sf, user_a.user_id, "Soy", "Moderate")

        ingredients = "Water, soy lecithin, xanthan gum."
        pred = _make_prediction(ingredients, active_keys=("emulsifier", "thickener"))
        assessment = assess_food_product(
            ingredient_text=ingredients,
            prediction=pred,
            profile=get_user_profile(self.sf, user_a.user_id),
            allergies=list_user_allergies(self.sf, user_a.user_id),
            restrictions=[],
            allergen_declaration="CONTAINS: SOY.",
        )

        payload = json.dumps(
            {
                "predicted_categories": [c.key for c in pred.predicted_categories],
                "personalized_assessment": assessment.to_dict(),
            }
        )
        save_analysis_history(
            session_factory=self.sf,
            user_id=user_a.user_id,
            product_name="Sample Dressing",
            input_type="image_ocr",
            extracted_ingredients=ingredients,
            analysis_result=payload,
        )

        hist_a = list_user_analysis_history(self.sf, user_a.user_id)
        hist_b = list_user_analysis_history(self.sf, user_b.user_id)

        self.assertEqual(len(hist_a), 1)
        self.assertEqual(len(hist_b), 0)
        saved_data = json.loads(hist_a[0].analysis_result)
        self.assertEqual(
            saved_data["personalized_assessment"]["overall_suitability"],
            SUITABILITY_CONFLICT,
        )
        self.assertEqual(
            saved_data["personalized_assessment"]["allergy_findings"][0]["allergen_name"],
            "Soy",
        )


if __name__ == "__main__":
    unittest.main()
