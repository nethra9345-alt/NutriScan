"""Reliability and end-to-end workflow tests for NutriScan (Task 4)."""

from __future__ import annotations

from datetime import date
import io
import json
from pathlib import Path
import tempfile
import unittest

from PIL import Image

from assessment import (
    ALLERGY_CONFLICT,
    ALLERGY_UNABLE,
    GOAL_EVALUATED,
    GOAL_UNAVAILABLE,
    OCRQualityContext,
    SUITABILITY_CAUTION,
    SUITABILITY_CONFLICT,
    SUITABILITY_INSUFFICIENT,
    assess_food_product,
)
from authentication import (
    InvalidCredentialsError,
    authenticate_user,
    get_session_user,
    login_session,
    logout_session,
    register_user,
)
from database import (
    add_user_allergy,
    add_user_restriction,
    get_analysis_history_entry,
    init_db,
    list_user_allergies,
    list_user_analysis_history,
    list_user_restrictions,
    save_analysis_history,
    update_analysis_history,
    upsert_user_profile,
)
from nutrition_extractor import extract_nutrition_from_ocr
from ocr_processor import (
    ImageValidationError,
    OCRExtractionError,
    OCRLine,
    OCRResult,
    extract_text_from_image,
)
from predictor import ADDITIVE_CATEGORIES, CategoryScore, PredictionResult, format_category_name


class _StubOCREngineBlank:
    """Stub PaddleOCR engine returning no lines to simulate OCR blank/failure cases."""

    def predict(self, _image: object) -> list[dict[str, list[object]]]:
        return [{"rec_texts": [], "rec_scores": [], "dt_polys": []}]


def _make_prediction(input_text: str, active_keys: tuple[str, ...] = ()) -> PredictionResult:
    active_set = set(active_keys)
    scores = tuple(
        CategoryScore(
            key=key,
            display_name=format_category_name(key),
            confidence=0.90 if key in active_set else 0.04,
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


class TestNutriScanReliabilityAndWorkflow(unittest.TestCase):
    """Covers Task 4 reliability, isolation, restart persistence, and workflow order."""

    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmpdir.name) / "nutriscan_e2e.db"
        self.db_url = f"sqlite:///{self.db_path.as_posix()}"
        self.engine, self.sf = init_db(self.db_url)

    def tearDown(self) -> None:
        self.engine.dispose()
        self.tmpdir.cleanup()

    def test_logout_and_user_switching_clears_session_state(self) -> None:
        u1 = register_user(self.sf, "User One", "u1@example.com", "Password123!")
        u2 = register_user(self.sf, "User Two", "u2@example.com", "Password456!")

        state: dict[str, object] = {}
        login_session(state, u1)
        state["last_prediction"] = "pred_1"
        state["last_assessment"] = "assess_1"
        state["last_analysis_id"] = 42
        state["nut_field_calories"] = "160"
        state["ocr_extracted_text"] = "wheat flour"

        self.assertEqual(get_session_user(state, self.sf).user_id, u1.user_id)

        logout_session(state)
        self.assertIsNone(get_session_user(state, self.sf))
        self.assertNotIn("last_prediction", state)
        self.assertNotIn("last_assessment", state)
        self.assertNotIn("last_analysis_id", state)
        self.assertNotIn("nut_field_calories", state)
        self.assertNotIn("ocr_extracted_text", state)

        login_session(state, u2)
        self.assertEqual(get_session_user(state, self.sf).user_id, u2.user_id)

        with self.assertRaises(InvalidCredentialsError):
            authenticate_user(self.sf, "u2@example.com", "WrongPassword")

    def test_ocr_failure_and_invalid_image_handling(self) -> None:
        with self.assertRaises(ImageValidationError):
            extract_text_from_image(b"", _StubOCREngineBlank(), filename="empty.png")

        with self.assertRaises(ImageValidationError):
            extract_text_from_image(b"not-an-image", _StubOCREngineBlank(), filename="bad.jpg")

        buf = io.BytesIO()
        Image.new("RGB", (120, 120), color="white").save(buf, format="PNG")
        with self.assertRaises(OCRExtractionError):
            extract_text_from_image(buf.getvalue(), _StubOCREngineBlank(), filename="blank.png")

    def test_empty_profile_and_missing_nutrition_facts(self) -> None:
        user = register_user(self.sf, "Empty Profile", "empty@example.com", "Password123!")
        ingredients = "Water, sugar, citric acid."
        pred = _make_prediction(ingredients, active_keys=("acidity_regulator",))

        res = assess_food_product(
            ingredient_text=ingredients,
            prediction=pred,
            profile=None,
            allergies=[],
            restrictions=[],
            nutrition_facts=None,
        )
        self.assertEqual(res.overall_suitability, SUITABILITY_INSUFFICIENT)

        # Now add only a nutritional goal with no nutrition facts
        prof = upsert_user_profile(
            self.sf, user.user_id, nutritional_goal="Low sugar"
        )
        res_no_nf = assess_food_product(
            ingredient_text=ingredients,
            prediction=pred,
            profile=prof,
            allergies=[],
            restrictions=[],
            nutrition_facts=None,
        )
        self.assertEqual(res_no_nf.nutritional_goal_finding.status, GOAL_UNAVAILABLE)
        self.assertEqual(res_no_nf.overall_suitability, SUITABILITY_CAUTION)

    def test_incomplete_ocr_extraction_prevents_false_allergy_safety(self) -> None:
        user = register_user(self.sf, "Allergy User", "allergy@example.com", "Password123!")
        add_user_allergy(self.sf, user.user_id, "Milk", "Severe")

        pred = _make_prediction("Water, sugar,")
        res = assess_food_product(
            ingredient_text="Water, sugar,",
            prediction=pred,
            profile=None,
            allergies=list_user_allergies(self.sf, user.user_id),
            restrictions=[],
            allergen_declaration="",
            ocr_context=OCRQualityContext(
                is_ocr_input=True,
                ingredients_section_found=False,
                is_blurry=True,
                average_confidence=0.48,
            ),
        )
        self.assertEqual(res.overall_suitability, SUITABILITY_INSUFFICIENT)
        self.assertEqual(res.allergy_findings[0].status, ALLERGY_UNABLE)

    def test_complete_workflow_and_database_persistence_across_restart(self) -> None:
        # 1. Registration -> Login -> Profile Setup
        user = register_user(self.sf, "Nethra", "nethra@example.com", "SecurePass1!")
        logged = authenticate_user(self.sf, "nethra@example.com", "SecurePass1!")
        profile = upsert_user_profile(
            self.sf,
            logged.user_id,
            date_of_birth=date(2000, 1, 15),
            dietary_preference="Vegetarian",
            nutritional_goal="Low sugar",
        )
        add_user_allergy(self.sf, logged.user_id, "Soy", "Moderate")
        add_user_restriction(self.sf, logged.user_id, "No artificial sweeteners")

        # 2. Simulated OCR Extraction (Ingredients + Nutrition)
        ocr_lines = (
            OCRLine("Nutrition Facts", 0.99, 20, 20, 42, 240),
            OCRLine("Serving size 3 cookies (34g)", 0.98, 50, 20, 72, 280),
            OCRLine("Calories 160", 0.99, 80, 20, 102, 200),
            OCRLine("Total Sugars 14g", 0.98, 110, 20, 132, 220),
            OCRLine("Includes 13g Added Sugars", 0.98, 140, 20, 162, 290),
            OCRLine("INGREDIENTS: ENRICHED FLOUR, SUGAR, SOY LECITHIN.", 0.98, 50, 360, 74, 820),
            OCRLine("CONTAINS: WHEAT, SOY.", 0.99, 80, 360, 102, 610),
        )
        ocr_res = OCRResult(
            raw_text="\n".join(line.text for line in ocr_lines),
            extracted_ingredients="ENRICHED FLOUR, SUGAR, SOY LECITHIN.",
            ingredients_section_found=True,
            line_count=len(ocr_lines),
            average_confidence=0.98,
            blur_score=95.0,
            is_blurry=False,
            image_size=(900, 400),
            warnings=(),
            allergen_declaration="CONTAINS: WHEAT, SOY.",
            ocr_lines=ocr_lines,
        )

        # 3. Ingredient Correction -> Additive Classification -> Nutrition Extraction
        confirmed_ingredients = "Enriched wheat flour, sugar, baking soda, soy lecithin."
        pred = _make_prediction(confirmed_ingredients, active_keys=("raising_agent", "emulsifier"))
        nut_ext = extract_nutrition_from_ocr(ocr_res)
        extracted_nf = nut_ext.to_nutrition_facts(confirmed=False)

        # 4. Nutrition Correction & Confirmation -> Personalized Assessment -> Save Analysis
        confirmed_nf = nut_ext.to_nutrition_facts(confirmed=True)
        assessment = assess_food_product(
            ingredient_text=confirmed_ingredients,
            prediction=pred,
            profile=profile,
            allergies=list_user_allergies(self.sf, logged.user_id),
            restrictions=list_user_restrictions(self.sf, logged.user_id),
            allergen_declaration=ocr_res.allergen_declaration,
            ocr_context=OCRQualityContext(
                is_ocr_input=True,
                ingredients_section_found=True,
                is_blurry=False,
                average_confidence=0.98,
                user_edited=True,
            ),
            nutrition_facts=confirmed_nf,
        )
        self.assertEqual(assessment.overall_suitability, SUITABILITY_CONFLICT)
        self.assertEqual(assessment.allergy_findings[0].status, ALLERGY_CONFLICT)
        self.assertEqual(assessment.nutritional_goal_finding.status, GOAL_EVALUATED)

        payload_v1 = json.dumps(
            {
                "product_name": "Sandwich Cookies",
                "input_type": "image_ocr",
                "original_extracted_ingredients": ocr_res.extracted_ingredients,
                "confirmed_ingredients": confirmed_ingredients,
                "allergen_declaration": ocr_res.allergen_declaration,
                "predicted_categories": [{"key": c.key, "confidence": c.confidence} for c in pred.predicted_categories],
                "extracted_nutrition_facts": extracted_nf.to_dict(),
                "confirmed_nutrition_facts": confirmed_nf.to_dict(),
                "personalized_assessment": assessment.to_dict(),
            }
        )
        saved = save_analysis_history(
            self.sf,
            user_id=logged.user_id,
            product_name="Sandwich Cookies",
            input_type="image_ocr",
            extracted_ingredients=confirmed_ingredients,
            analysis_result=payload_v1,
        )

        # Verify update_analysis_history updates existing record cleanly & blocks other users
        other_user = register_user(self.sf, "Other", "other@example.com", "OtherPass1!")
        with self.assertRaises(LookupError):
            update_analysis_history(self.sf, other_user.user_id, saved.analysis_id, "{}")
        self.assertIsNone(get_analysis_history_entry(self.sf, other_user.user_id, saved.analysis_id))

        # 5. Simulate Streamlit restart (dispose engine & reconnect to existing SQLite file)
        self.engine.dispose()
        self.engine, self.sf = init_db(self.db_url)

        reloaded_user = authenticate_user(self.sf, "nethra@example.com", "SecurePass1!")
        history = list_user_analysis_history(self.sf, reloaded_user.user_id)
        self.assertEqual(len(history), 1)
        self.assertEqual(history[0].product_name, "Sandwich Cookies")
        self.assertEqual(history[0].extracted_ingredients, confirmed_ingredients)
        parsed = json.loads(history[0].analysis_result)
        self.assertEqual(parsed["original_extracted_ingredients"], "ENRICHED FLOUR, SUGAR, SOY LECITHIN.")
        self.assertEqual(parsed["confirmed_ingredients"], confirmed_ingredients)
        self.assertEqual(parsed["allergen_declaration"], "CONTAINS: WHEAT, SOY.")
        self.assertEqual(parsed["confirmed_nutrition_facts"]["total_sugar_g"], 14.0)
        self.assertEqual(parsed["personalized_assessment"]["overall_suitability"], SUITABILITY_CONFLICT)

        # Other user still sees zero history after restart
        self.assertEqual(list_user_analysis_history(self.sf, other_user.user_id), [])


if __name__ == "__main__":
    unittest.main()
