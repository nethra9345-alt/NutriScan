"""Automated tests for NutriScan personalized consumption recommendation engine."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from assessment import NutritionFacts, OCRQualityContext, assess_food_product
from authentication import register_user
from consumption_recommender import (
    DECISION_AVOID_CONFLICT,
    DECISION_INSUFFICIENT,
    DECISION_PORTION_CAUTION,
    DECISION_SUITABLE,
    DailyDietaryContext,
    QUANTITY_TYPE_GENERAL,
    QUANTITY_TYPE_NONE,
    recommend_consumption,
)
from database import (
    add_user_allergy,
    add_user_restriction,
    init_db,
    list_user_allergies,
    list_user_restrictions,
    upsert_user_profile,
)
from predictor import ADDITIVE_CATEGORIES, CategoryScore, PredictionResult, format_category_name


def _make_prediction(input_text: str, active_keys: tuple[str, ...] = ()) -> PredictionResult:
    active_set = set(active_keys)
    scores = tuple(
        CategoryScore(
            key=key,
            display_name=format_category_name(key),
            confidence=0.88 if key in active_set else 0.04,
            predicted=key in active_set,
        )
        for key in ADDITIVE_CATEGORIES
    )
    return PredictionResult(
        input_text=input_text,
        threshold=0.5,
        scores=scores,
        predicted_categories=tuple(s for s in scores if s.predicted),
        device="cpu",
    )


class TestConsumptionRecommender(unittest.TestCase):
    """Covers all Task 5 consumption decision, quantity scaling, and safety rules."""

    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        db_path = Path(self.tmpdir.name) / "test_task5.db"
        self.engine, self.sf = init_db(f"sqlite:///{db_path.as_posix()}")

    def tearDown(self) -> None:
        self.engine.dispose()
        self.tmpdir.cleanup()

    def test_general_healthy_adult_portion_suggestion(self) -> None:
        user = register_user(self.sf, "Adult", "adult@example.com", "StrongPass1!")
        profile = upsert_user_profile(self.sf, user.user_id, nutritional_goal="")

        ingredients = "Organic rolled oats, sunflower oil, sea salt."
        pred = _make_prediction(ingredients)
        facts = NutritionFacts(
            serving_size="1 bowl (45g)",
            calories=170.0,
            total_fat_g=3.5,
            saturated_fat_g=0.5,
            trans_fat_g=0.0,
            sodium_mg=95.0,
            total_carbohydrates_g=28.0,
            fiber_g=4.0,
            total_sugar_g=1.0,
            added_sugar_g=0.0,
            protein_g=6.0,
            value_basis="per_serving",
            is_confirmed=True,
        )
        assessment = assess_food_product(
            ingredients, pred, profile, [], [], nutrition_facts=facts
        )
        rec = recommend_consumption(assessment, facts, profile)

        self.assertEqual(rec.decision, DECISION_SUITABLE)
        self.assertIn("1 serving", rec.suggested_quantity)
        self.assertEqual(rec.calories_for_suggested_quantity, 170.0)
        self.assertEqual(rec.quantity_guidance_type, QUANTITY_TYPE_GENERAL)
        self.assertIn("not medical", rec.disclaimer.lower())

    def test_allergy_conflict_not_overridden_by_good_nutrition(self) -> None:
        user = register_user(self.sf, "Peanut Allergy", "peanut@example.com", "StrongPass1!")
        profile = upsert_user_profile(self.sf, user.user_id, nutritional_goal="Balanced nutrition")
        add_user_allergy(self.sf, user.user_id, "Peanuts", "Severe")

        ingredients = "Roasted peanuts, sea salt."
        pred = _make_prediction(ingredients)
        facts = NutritionFacts(
            serving_size="1 oz (28g)",
            calories=160.0,
            total_fat_g=14.0,
            saturated_fat_g=2.0,
            trans_fat_g=0.0,
            sodium_mg=90.0,
            total_sugar_g=1.0,
            added_sugar_g=0.0,
            protein_g=7.0,
            value_basis="per_serving",
            is_confirmed=True,
        )
        assessment = assess_food_product(
            ingredients,
            pred,
            profile,
            list_user_allergies(self.sf, user.user_id),
            [],
            allergen_declaration="CONTAINS: PEANUTS.",
            nutrition_facts=facts,
        )
        rec = recommend_consumption(assessment, facts, profile)

        self.assertEqual(rec.decision, DECISION_AVOID_CONFLICT)
        self.assertIsNone(rec.suggested_quantity)
        self.assertIsNone(rec.calories_for_suggested_quantity)
        self.assertEqual(rec.quantity_guidance_type, QUANTITY_TYPE_NONE)
        self.assertTrue(len(rec.allergy_and_dietary_warnings) >= 1)

    def test_dietary_restriction_conflict_avoids_recommendation(self) -> None:
        user = register_user(self.sf, "Vegan User", "vegan@example.com", "StrongPass1!")
        profile = upsert_user_profile(self.sf, user.user_id, dietary_preference="Vegan")
        add_user_restriction(self.sf, user.user_id, "Dairy-Free")

        ingredients = "Sugar, whey powder, cocoa butter, milk."
        pred = _make_prediction(ingredients)
        facts = NutritionFacts(
            serving_size="1 bar (30g)",
            calories=150.0,
            total_fat_g=8.0,
            saturated_fat_g=4.5,
            trans_fat_g=0.0,
            sodium_mg=40.0,
            total_sugar_g=15.0,
            added_sugar_g=12.0,
            protein_g=2.0,
            value_basis="per_serving",
            is_confirmed=True,
        )
        assessment = assess_food_product(
            ingredients,
            pred,
            profile,
            [],
            list_user_restrictions(self.sf, user.user_id),
            allergen_declaration="CONTAINS: MILK.",
            nutrition_facts=facts,
        )
        rec = recommend_consumption(assessment, facts, profile)

        self.assertEqual(rec.decision, DECISION_AVOID_CONFLICT)
        self.assertIsNone(rec.suggested_quantity)
        self.assertTrue(len(rec.allergy_and_dietary_warnings) >= 1)

    def test_low_sugar_goal_reduces_suggested_portion(self) -> None:
        user = register_user(self.sf, "Sugar Watch", "sugar@example.com", "StrongPass1!")
        profile = upsert_user_profile(self.sf, user.user_id, nutritional_goal="Low sugar")

        ingredients = "Enriched wheat flour, sugar, palm oil, cocoa."
        pred = _make_prediction(ingredients)
        facts = NutritionFacts(
            serving_size="4 cookies (40g)",
            calories=200.0,
            total_fat_g=8.0,
            saturated_fat_g=2.5,
            trans_fat_g=0.0,
            sodium_mg=110.0,
            total_sugar_g=16.0,
            added_sugar_g=14.0,
            protein_g=2.0,
            value_basis="per_serving",
            is_confirmed=True,
        )
        assessment = assess_food_product(
            ingredients, pred, profile, [], [], nutrition_facts=facts
        )
        rec = recommend_consumption(assessment, facts, profile)

        self.assertEqual(rec.decision, DECISION_PORTION_CAUTION)
        self.assertEqual(rec.portion_multiplier, 0.5)
        self.assertEqual(rec.calories_for_suggested_quantity, 100.0)
        self.assertEqual(rec.suggested_nutrients["added_sugar_g"], 7.0)
        self.assertIn("2 cookies", rec.suggested_quantity)
        self.assertIn("20 g", rec.suggested_quantity)

    def test_low_sodium_goal_reduces_suggested_portion(self) -> None:
        user = register_user(self.sf, "Sodium Watch", "sodium@example.com", "StrongPass1!")
        profile = upsert_user_profile(self.sf, user.user_id, nutritional_goal="Low sodium")

        ingredients = "Wheat flour, sunflower oil, sea salt."
        pred = _make_prediction(ingredients)
        facts = NutritionFacts(
            serving_size="10 crackers (30g)",
            calories=140.0,
            total_fat_g=5.0,
            saturated_fat_g=0.5,
            trans_fat_g=0.0,
            sodium_mg=460.0,
            total_sugar_g=1.0,
            added_sugar_g=0.0,
            protein_g=3.0,
            value_basis="per_serving",
            is_confirmed=True,
        )
        assessment = assess_food_product(
            ingredients, pred, profile, [], [], nutrition_facts=facts
        )
        rec = recommend_consumption(assessment, facts, profile)

        self.assertEqual(rec.decision, DECISION_PORTION_CAUTION)
        self.assertEqual(rec.portion_multiplier, 0.5)
        self.assertEqual(rec.suggested_nutrients["sodium_mg"], 230.0)
        self.assertEqual(rec.calories_for_suggested_quantity, 70.0)

    def test_missing_nutrition_values_gives_no_quantity(self) -> None:
        user = register_user(self.sf, "No Nutrition", "nonut@example.com", "StrongPass1!")
        profile = upsert_user_profile(self.sf, user.user_id, nutritional_goal="Balanced nutrition")

        ingredients = "Rolled oats, honey, almonds."
        pred = _make_prediction(ingredients)
        assessment = assess_food_product(
            ingredients, pred, profile, [], [], nutrition_facts=None
        )
        rec = recommend_consumption(assessment, None, profile)

        self.assertEqual(rec.decision, DECISION_INSUFFICIENT)
        self.assertIsNone(rec.suggested_quantity)
        self.assertIsNone(rec.calories_for_suggested_quantity)
        self.assertEqual(rec.quantity_guidance_type, QUANTITY_TYPE_NONE)

    def test_ambiguous_saturated_fat_triggers_caution_not_zero(self) -> None:
        user = register_user(self.sf, "Fat Check", "fat@example.com", "StrongPass1!")
        profile = upsert_user_profile(self.sf, user.user_id, nutritional_goal="Balanced nutrition")

        ingredients = "Oats, palm oil, salt."
        pred = _make_prediction(ingredients)
        facts = NutritionFacts(
            serving_size="1 bar (40g)",
            calories=180.0,
            total_fat_g=10.0,
            saturated_fat_g=None,  # Missing/ambiguous saturated fat
            trans_fat_g=0.0,
            sodium_mg=90.0,
            total_sugar_g=4.0,
            added_sugar_g=3.0,
            protein_g=4.0,
            value_basis="per_serving",
            is_confirmed=True,
        )
        assessment = assess_food_product(
            ingredients, pred, profile, [], [], nutrition_facts=facts
        )
        rec = recommend_consumption(assessment, facts, profile)

        self.assertEqual(rec.decision, DECISION_PORTION_CAUTION)
        self.assertIsNone(rec.suggested_nutrients["saturated_fat_g"])
        self.assertTrue(
            any("saturated fat" in note.lower() for note in rec.verification_concerns)
        )

    def test_per_serving_vs_per_100g_calculations(self) -> None:
        user = register_user(self.sf, "Basis User", "basis@example.com", "StrongPass1!")
        profile = upsert_user_profile(self.sf, user.user_id, nutritional_goal="Balanced nutrition")
        ingredients = "Whole grain oats, water, salt."
        pred = _make_prediction(ingredients)

        # Per 100g data with serving_size 30g -> 0.30x scaling
        facts_100g = NutritionFacts(
            serving_size="1 portion (30g)",
            calories=400.0,
            total_fat_g=10.0,
            saturated_fat_g=2.0,
            trans_fat_g=0.0,
            sodium_mg=200.0,
            total_sugar_g=5.0,
            added_sugar_g=0.0,
            protein_g=12.0,
            value_basis="per_100g",
            is_confirmed=True,
        )
        assess_100g = assess_food_product(
            ingredients, pred, profile, [], [], nutrition_facts=facts_100g
        )
        rec_100g = recommend_consumption(assess_100g, facts_100g, profile)

        self.assertAlmostEqual(rec_100g.calories_for_suggested_quantity, 120.0)
        self.assertAlmostEqual(rec_100g.suggested_nutrients["protein_g"], 3.6)
        self.assertAlmostEqual(rec_100g.suggested_nutrients["sodium_mg"], 60.0)

        # Per-100g without serving size uses explicit 30g reference portion
        facts_100g_no_ss = NutritionFacts(
            serving_size=None,
            calories=300.0,
            total_fat_g=5.0,
            saturated_fat_g=1.0,
            sodium_mg=100.0,
            protein_g=10.0,
            value_basis="per_100g",
            is_confirmed=True,
        )
        assess_no_ss = assess_food_product(
            ingredients, pred, profile, [], [], nutrition_facts=facts_100g_no_ss
        )
        rec_no_ss = recommend_consumption(assess_no_ss, facts_100g_no_ss, profile)
        self.assertEqual(rec_no_ss.decision, DECISION_PORTION_CAUTION)
        self.assertIn("30 g reference portion", rec_no_ss.suggested_quantity)
        self.assertAlmostEqual(rec_no_ss.calories_for_suggested_quantity, 90.0)

    def test_different_users_receive_different_recommendations(self) -> None:
        ingredients = "Wheat flour, sugar, soy lecithin, salt."
        pred = _make_prediction(ingredients, active_keys=("emulsifier",))
        facts = NutritionFacts(
            serving_size="2 biscuits (30g)",
            calories=130.0,
            total_fat_g=4.0,
            saturated_fat_g=1.0,
            trans_fat_g=0.0,
            sodium_mg=110.0,
            total_sugar_g=4.0,
            added_sugar_g=3.0,
            protein_g=3.0,
            value_basis="per_serving",
            is_confirmed=True,
        )

        # User 1 has Soy allergy -> Avoid
        u1 = register_user(self.sf, "U1", "u1_rec@example.com", "StrongPass1!")
        add_user_allergy(self.sf, u1.user_id, "Soy", "Severe")
        p1 = upsert_user_profile(self.sf, u1.user_id, nutritional_goal="Balanced nutrition")
        a1 = assess_food_product(
            ingredients,
            pred,
            p1,
            list_user_allergies(self.sf, u1.user_id),
            [],
            allergen_declaration="CONTAINS: WHEAT, SOY.",
            nutrition_facts=facts,
        )
        r1 = recommend_consumption(a1, facts, p1)

        # User 2 has no soy/wheat allergies, Low sugar goal -> Suitable
        u2 = register_user(self.sf, "U2", "u2_rec@example.com", "StrongPass1!")
        p2 = upsert_user_profile(self.sf, u2.user_id, nutritional_goal="Low sugar")
        a2 = assess_food_product(
            ingredients,
            pred,
            p2,
            [],
            [],
            allergen_declaration="CONTAINS: WHEAT, SOY.",
            nutrition_facts=facts,
        )
        r2 = recommend_consumption(
            a2,
            facts,
            p2,
            daily_context=DailyDietaryContext(daily_calories_target=2000.0),
        )

        self.assertEqual(r1.decision, DECISION_AVOID_CONFLICT)
        self.assertIsNone(r1.suggested_quantity)

        self.assertEqual(r2.decision, DECISION_SUITABLE)
        self.assertIn("1 serving", r2.suggested_quantity)
        self.assertEqual(r2.calories_for_suggested_quantity, 130.0)

    def test_no_quantity_when_ocr_incomplete(self) -> None:
        user = register_user(self.sf, "OCR Blurry", "blurry@example.com", "StrongPass1!")
        add_user_allergy(self.sf, user.user_id, "Milk", "Severe")
        profile = upsert_user_profile(self.sf, user.user_id, nutritional_goal="Low sugar")

        partial = "Sugar, water,"
        pred = _make_prediction(partial)
        facts = NutritionFacts(
            serving_size="1 serving (30g)",
            calories=100.0,
            total_sugar_g=3.0,
            added_sugar_g=2.0,
            value_basis="per_serving",
            is_confirmed=False,
        )
        assessment = assess_food_product(
            partial,
            pred,
            profile,
            list_user_allergies(self.sf, user.user_id),
            [],
            ocr_context=OCRQualityContext(
                is_ocr_input=True,
                ingredients_section_found=False,
                is_blurry=True,
                average_confidence=0.45,
            ),
            nutrition_facts=facts,
        )
        rec = recommend_consumption(assessment, facts, profile)

        self.assertEqual(rec.decision, DECISION_INSUFFICIENT)
        self.assertIsNone(rec.suggested_quantity)
        self.assertIsNone(rec.calories_for_suggested_quantity)


if __name__ == "__main__":
    unittest.main()
