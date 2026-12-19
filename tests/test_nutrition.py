"""Automated tests for Nutrition Facts extraction and personalized nutritional analysis."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from assessment import (
    GOAL_EVALUATED,
    GOAL_UNAVAILABLE,
    NutritionFacts,
    SUITABILITY_CAUTION,
    SUITABILITY_SUITABLE,
    assess_food_product,
)
from authentication import register_user
from database import (
    init_db,
    list_user_analysis_history,
    save_analysis_history,
    upsert_user_profile,
)
from nutrition_extractor import extract_nutrition_from_lines, extract_nutrition_from_ocr
from ocr_processor import OCRLine, OCRResult
from predictor import ADDITIVE_CATEGORIES, CategoryScore, PredictionResult, format_category_name


def _make_prediction(input_text: str, active_keys: tuple[str, ...] = ()) -> PredictionResult:
    active_set = set(active_keys)
    scores = tuple(
        CategoryScore(
            key=key,
            display_name=format_category_name(key),
            confidence=0.85 if key in active_set else 0.05,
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


class TestNutritionExtractionAndAssessment(unittest.TestCase):
    """Test suite for Task 3 Nutrition Facts extraction and goal assessment."""

    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        db_path = Path(self.tmpdir.name) / "test_task3.db"
        self.engine, self.sf = init_db(f"sqlite:///{db_path.as_posix()}")

    def tearDown(self) -> None:
        self.engine.dispose()
        self.tmpdir.cleanup()

    def test_full_nutrition_extraction_with_adjacent_ingredients_column(self) -> None:
        boxes = (
            OCRLine("Nutrition Facts", 0.99, y_min=20, x_min=20, y_max=45, x_max=240),
            OCRLine("12 servings per container", 0.98, y_min=52, x_min=20, y_max=72, x_max=260),
            OCRLine("INGREDIENTS: Sugar, 100% Wheat,", 0.99, y_min=52, x_min=360, y_max=74, x_max=800),
            OCRLine("Serving size 3 cookies (34g)", 0.98, y_min=80, x_min=20, y_max=102, x_max=290),
            OCRLine("Calories 160", 0.99, y_min=112, x_min=20, y_max=136, x_max=220),
            OCRLine("Total Fat 7g 9%", 0.98, y_min=144, x_min=20, y_max=164, x_max=250),
            OCRLine("Saturated Fat 2g 10%", 0.98, y_min=172, x_min=20, y_max=192, x_max=260),
            OCRLine("Trans Fat 0g", 0.97, y_min=200, x_min=20, y_max=220, x_max=200),
            OCRLine("Cholesterol 0mg 0%", 0.98, y_min=228, x_min=20, y_max=248, x_max=240),
            OCRLine("Sodium 135mg 6%", 0.99, y_min=256, x_min=20, y_max=276, x_max=240),
            OCRLine("Total Carbohydrate 25g 9%", 0.98, y_min=284, x_min=20, y_max=304, x_max=280),
            OCRLine("Dietary Fiber 1g 4%", 0.97, y_min=312, x_min=20, y_max=332, x_max=240),
            OCRLine("Total Sugars 14g", 0.99, y_min=340, x_min=20, y_max=360, x_max=230),
            OCRLine("Includes 13g Added Sugars 26%", 0.98, y_min=368, x_min=20, y_max=388, x_max=295),
            OCRLine("Protein 2g", 0.99, y_min=396, x_min=20, y_max=416, x_max=180),
        )
        res = extract_nutrition_from_lines(boxes)

        self.assertTrue(res.nutrition_section_found)
        self.assertEqual(res.value_basis, "per_serving")
        self.assertEqual(res.servings_per_container, "12")
        self.assertEqual(res.serving_size, "3 cookies (34g)")
        self.assertEqual(res.nutrients["calories"].value, 160.0)
        self.assertEqual(res.nutrients["calories"].unit, "kcal")
        self.assertEqual(res.nutrients["total_fat"].value, 7.0)
        self.assertEqual(res.nutrients["saturated_fat"].value, 2.0)
        self.assertEqual(res.nutrients["trans_fat"].value, 0.0)
        self.assertEqual(res.nutrients["cholesterol"].value, 0.0)
        self.assertEqual(res.nutrients["sodium"].value, 135.0)
        self.assertEqual(res.nutrients["sodium"].unit, "mg")
        self.assertEqual(res.nutrients["total_carbohydrates"].value, 25.0)
        self.assertEqual(res.nutrients["dietary_fiber"].value, 1.0)
        self.assertEqual(res.nutrients["total_sugars"].value, 14.0)
        self.assertEqual(res.nutrients["added_sugars"].value, 13.0)
        self.assertEqual(res.nutrients["protein"].value, 2.0)

    def test_missing_nutrition_values_are_none_not_zero(self) -> None:
        lines = [
            "Nutrition Facts",
            "Serving size 1 bottle (250ml)",
            "Calories 110",
            "Total Sugars 24g",
        ]
        res = extract_nutrition_from_lines(lines)
        self.assertIsNone(res.nutrients["sodium"].value)
        self.assertIsNone(res.nutrients["protein"].value)
        self.assertIsNone(res.nutrients["added_sugars"].value)
        self.assertIsNone(res.nutrients["saturated_fat"].value)

        facts = res.to_nutrition_facts(confirmed=False)
        self.assertIsNone(facts.sodium_mg)
        self.assertIsNone(facts.protein_g)
        self.assertIn("Sodium", facts.missing_fields())

    def test_unit_parsing_and_conversions(self) -> None:
        lines = [
            "Nutrition Information",
            "Per 100g",
            "Energy 837 kJ",
            "Sodium 0.5 g",
            "Protein 12g",
        ]
        res = extract_nutrition_from_lines(lines)
        self.assertEqual(res.value_basis, "per_100g")
        self.assertEqual(res.nutrients["calories"].value, 837.0)
        self.assertEqual(res.nutrients["calories"].unit, "kj")
        self.assertEqual(res.nutrients["sodium"].value, 0.5)
        self.assertEqual(res.nutrients["sodium"].unit, "g")

        facts = res.to_nutrition_facts(confirmed=True)
        self.assertAlmostEqual(facts.calories, round(837.0 / 4.184, 1))
        self.assertAlmostEqual(facts.sodium_mg, 500.0)
        self.assertEqual(facts.protein_g, 12.0)
        self.assertEqual(facts.units["calories"], "kj")
        self.assertEqual(facts.units["sodium"], "g")

    def test_distinguishes_total_and_added_sugars_and_dual_columns(self) -> None:
        dual_boxes = (
            OCRLine("Nutrition Facts", 0.99, y_min=10, x_min=20, y_max=30, x_max=220),
            OCRLine("Per Serving", 0.98, y_min=40, x_min=210, y_max=60, x_max=310),
            OCRLine("Per 100g", 0.98, y_min=40, x_min=340, y_max=60, x_max=430),
            OCRLine("Calories", 0.99, y_min=70, x_min=20, y_max=90, x_max=110),
            OCRLine("120", 0.99, y_min=70, x_min=230, y_max=90, x_max=280),
            OCRLine("400", 0.99, y_min=70, x_min=360, y_max=90, x_max=410),
            OCRLine("Total Sugars", 0.99, y_min=100, x_min=20, y_max=120, x_max=140),
            OCRLine("8g", 0.99, y_min=100, x_min=240, y_max=120, x_max=270),
            OCRLine("26g", 0.99, y_min=100, x_min=370, y_max=120, x_max=410),
            OCRLine("Added Sugars", 0.99, y_min=130, x_min=20, y_max=150, x_max=150),
            OCRLine("5g", 0.99, y_min=130, x_min=240, y_max=150, x_max=270),
            OCRLine("17g", 0.99, y_min=130, x_min=370, y_max=150, x_max=410),
        )
        res = extract_nutrition_from_lines(dual_boxes)
        self.assertEqual(res.value_basis, "per_serving")
        self.assertEqual(res.nutrients["calories"].value, 120.0)
        self.assertEqual(res.nutrients["total_sugars"].value, 8.0)
        self.assertEqual(res.nutrients["added_sugars"].value, 5.0)

    def test_distinguishes_serving_size_and_servings_per_container(self) -> None:
        lines = [
            "Nutrition Facts",
            "8 servings per container",
            "Serving size 2/3 cup (55g)",
            "Calories 230",
        ]
        res = extract_nutrition_from_lines(lines)
        self.assertEqual(res.servings_per_container, "8")
        self.assertEqual(res.serving_size, "2/3 cup (55g)")

    def test_merged_header_two_column_nutrition_and_total_carbs_alias(self) -> None:
        lines = [
            "Nutrition Information",
            "Serving Size: 30g",
            "Nutrient            Per 100g    Per Serving",
            "Energy (kcal)       500         150",
            "Total Fat (g)       24.0        7.2",
            "Total Carbs (g)     64.0        19.2",
            "Total Sugars (g)    30.0        9.0",
            "Added Sugars (g)    25.0        7.5",
            "Protein (g)         6.0         1.8",
        ]
        res = extract_nutrition_from_lines(lines)
        self.assertEqual(res.value_basis, "per_serving")
        self.assertEqual(res.serving_size, "30g")
        self.assertEqual(res.nutrients["calories"].value, 150.0)
        self.assertEqual(res.nutrients["total_fat"].value, 7.2)
        self.assertEqual(res.nutrients["total_carbohydrates"].value, 19.2)
        self.assertEqual(res.nutrients["total_sugars"].value, 9.0)
        self.assertEqual(res.nutrients["added_sugars"].value, 7.5)
        self.assertEqual(res.nutrients["protein"].value, 1.8)

    def test_incorrect_or_ambiguous_ocr_values_flagged_uncertain(self) -> None:
        ocr_res = OCRResult(
            raw_text="Nutrition Facts\nTotal Fat 9%\nDietary Fiber <1g\nSodium 120mg",
            extracted_ingredients="Water, salt.",
            ingredients_section_found=True,
            line_count=4,
            average_confidence=0.80,
            blur_score=60.0,
            is_blurry=False,
            image_size=(500, 500),
            warnings=(),
            ocr_lines=(
                OCRLine("Nutrition Facts", 0.95, 10, 10, 30, 200),
                OCRLine("Total Fat 9%", 0.90, 40, 10, 60, 180),
                OCRLine("Dietary Fiber <1g", 0.88, 70, 10, 90, 210),
                OCRLine("Sodium 120mg", 0.50, 100, 10, 120, 190),
            ),
        )
        res = extract_nutrition_from_ocr(ocr_res)
        # Never parse '9%' as 9g Total Fat
        self.assertIsNone(res.nutrients["total_fat"].value)
        # Never substitute 0 for '<1g'
        self.assertIsNone(res.nutrients["dietary_fiber"].value)
        self.assertTrue(res.nutrients["dietary_fiber"].uncertain)
        # Low-confidence Sodium flagged for verification
        self.assertEqual(res.nutrients["sodium"].value, 120.0)
        self.assertTrue(res.nutrients["sodium"].uncertain)

    def test_user_correction_and_different_nutritional_goals(self) -> None:
        ingredients = "Water, rolled oats, sunflower oil, sea salt."
        pred = _make_prediction(ingredients)

        # User 1: Low sugar (product has low sugar -> Suitable)
        u_sugar = register_user(self.sf, "Sugar User", "sugar@example.com", "StrongPass1!")
        upsert_user_profile(self.sf, u_sugar.user_id, nutritional_goal="Low sugar")

        # User 2: Low sodium (product has 520 mg sodium -> Caution)
        u_sodium = register_user(self.sf, "Sodium User", "sodium@example.com", "StrongPass1!")
        upsert_user_profile(self.sf, u_sodium.user_id, nutritional_goal="Low sodium")

        # User 3: Muscle gain (product has 15g protein -> Suitable)
        u_muscle = register_user(self.sf, "Muscle User", "muscle@example.com", "StrongPass1!")
        upsert_user_profile(self.sf, u_muscle.user_id, nutritional_goal="Muscle gain")

        # User 4: Balanced nutrition (summary without health claims)
        u_bal = register_user(self.sf, "Balanced User", "bal@example.com", "StrongPass1!")
        upsert_user_profile(self.sf, u_bal.user_id, nutritional_goal="Balanced nutrition")

        # Simulate user correcting extracted OCR values before confirming
        corrected_facts = NutritionFacts(
            serving_size="1 bowl (60g)",
            calories=220.0,
            total_sugar_g=2.0,
            added_sugar_g=0.0,
            sodium_mg=520.0,
            protein_g=15.0,
            value_basis="per_serving",
            is_confirmed=True,
        )

        res_sugar = assess_food_product(
            ingredients, pred,
            upsert_user_profile(self.sf, u_sugar.user_id, nutritional_goal="Low sugar"),
            [], [], nutrition_facts=corrected_facts,
        )
        res_sodium = assess_food_product(
            ingredients, pred,
            upsert_user_profile(self.sf, u_sodium.user_id, nutritional_goal="Low sodium"),
            [], [], nutrition_facts=corrected_facts,
        )
        res_muscle = assess_food_product(
            ingredients, pred,
            upsert_user_profile(self.sf, u_muscle.user_id, nutritional_goal="Muscle gain"),
            [], [], nutrition_facts=corrected_facts,
        )
        res_bal = assess_food_product(
            ingredients, pred,
            upsert_user_profile(self.sf, u_bal.user_id, nutritional_goal="Balanced nutrition"),
            [], [], nutrition_facts=corrected_facts,
        )

        self.assertEqual(res_sugar.nutritional_goal_finding.status, GOAL_EVALUATED)
        self.assertEqual(res_sugar.overall_suitability, SUITABILITY_SUITABLE)

        self.assertEqual(res_sodium.nutritional_goal_finding.status, GOAL_EVALUATED)
        self.assertTrue(res_sodium.nutritional_goal_finding.requires_caution)
        self.assertEqual(res_sodium.overall_suitability, SUITABILITY_CAUTION)

        self.assertEqual(res_muscle.nutritional_goal_finding.status, GOAL_EVALUATED)
        self.assertEqual(res_muscle.overall_suitability, SUITABILITY_SUITABLE)

        self.assertEqual(res_bal.nutritional_goal_finding.status, GOAL_EVALUATED)
        self.assertIn("220 kcal", res_bal.nutritional_goal_finding.reason)
        self.assertNotIn("healthy", res_bal.nutritional_goal_finding.reason.lower().replace("healthiness", ""))

        # Verify persistence of confirmed nutrition values scoped per user
        save_analysis_history(
            self.sf,
            user_id=u_sodium.user_id,
            product_name="Oat Bowl",
            input_type="image_ocr",
            extracted_ingredients=ingredients,
            analysis_result=json.dumps(
                {
                    "nutrition_facts": corrected_facts.to_dict(),
                    "personalized_assessment": res_sodium.to_dict(),
                }
            ),
        )
        hist_sodium = list_user_analysis_history(self.sf, u_sodium.user_id)
        hist_sugar = list_user_analysis_history(self.sf, u_sugar.user_id)
        self.assertEqual(len(hist_sodium), 1)
        self.assertEqual(len(hist_sugar), 0)
        saved = json.loads(hist_sodium[0].analysis_result)
        self.assertEqual(saved["nutrition_facts"]["sodium_mg"], 520.0)
        self.assertTrue(saved["nutrition_facts"]["is_confirmed"])

        # Missing required nutrient for goal returns GOAL_UNAVAILABLE
        u_wm = register_user(self.sf, "Weight User", "wm@example.com", "StrongPass1!")
        prof_wm = upsert_user_profile(self.sf, u_wm.user_id, nutritional_goal="Weight management")
        partial_facts = NutritionFacts(sodium_mg=100.0, is_confirmed=True)
        res_wm = assess_food_product(
            ingredients, pred, prof_wm, [], [], nutrition_facts=partial_facts
        )
        self.assertEqual(res_wm.nutritional_goal_finding.status, GOAL_UNAVAILABLE)


if __name__ == "__main__":
    unittest.main()
