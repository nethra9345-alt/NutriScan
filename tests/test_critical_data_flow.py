"""Regression tests for critical OCR-to-Nutrition-to-Recommendation data flow."""

from __future__ import annotations

import io
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image
from streamlit.testing.v1 import AppTest

from assessment import (
    ALLERGY_CONFLICT,
    ALLERGY_UNABLE,
    DIET_NO_CONFLICT,
    DIET_UNABLE,
    NutritionFacts,
    OCRQualityContext,
    SUITABILITY_INSUFFICIENT,
    assess_food_product,
)
from authentication import register_user
from consumption_recommender import (
    DECISION_AVOID_CONFLICT,
    DECISION_INSUFFICIENT,
    DECISION_PORTION_CAUTION,
    QUANTITY_TYPE_NONE,
    recommend_consumption,
)
from database import (
    AllergyRecord,
    RestrictionRecord,
    UserProfileRecord,
    init_db,
    list_user_analysis_history,
)
from nutrition_extractor import extract_nutrition_from_lines
from ocr_processor import OCRLine, OCRResult
from predictor import (
    ADDITIVE_CATEGORIES,
    CATEGORY_DISPLAY_NAMES,
    DEFAULT_THRESHOLD,
    CategoryScore,
    PredictionResult,
)
from product_lookup import validate_ingredient_text


def _stub_prediction(
    ingredient_text: str, active_keys: tuple[str, ...] = ("acidity_regulator", "colour")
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


def _lays_indian_ocr_lines() -> tuple[OCRLine, ...]:
    """Simulate spatial OCR boxes for a real Indian Lay's packet (% RDA per serve column + centered heading)."""
    return (
        OCRLine("Nutritional Information*", 0.99, y_min=20, x_min=160, y_max=45, x_max=340),
        OCRLine("Serve size: 20g", 0.98, y_min=52, x_min=40, y_max=74, x_max=190),
        OCRLine("Per 100g", 0.99, y_min=85, x_min=360, y_max=108, x_max=460),
        OCRLine("% RDA per serve (20g)", 0.97, y_min=85, x_min=490, y_max=108, x_max=670),
        OCRLine("Energy (kcal)", 0.99, y_min=120, x_min=40, y_max=142, x_max=210),
        OCRLine("539", 0.99, y_min=120, x_min=380, y_max=142, x_max=440),
        OCRLine("5 %", 0.98, y_min=120, x_min=540, y_max=142, x_max=590),
        OCRLine("Protein (g)", 0.99, y_min=150, x_min=40, y_max=172, x_max=190),
        OCRLine("6.9", 0.99, y_min=150, x_min=380, y_max=172, x_max=430),
        OCRLine("Carbohydrate (g)", 0.99, y_min=180, x_min=40, y_max=202, x_max=230),
        OCRLine("53.4", 0.99, y_min=180, x_min=380, y_max=202, x_max=435),
        OCRLine("Total Sugars (g)", 0.98, y_min=210, x_min=40, y_max=232, x_max=225),
        OCRLine("2.5", 0.98, y_min=210, x_min=380, y_max=232, x_max=430),
        OCRLine("Added Sugars (g)", 0.98, y_min=240, x_min=40, y_max=262, x_max=230),
        OCRLine("0.2", 0.98, y_min=240, x_min=380, y_max=262, x_max=430),
        OCRLine("0 %", 0.97, y_min=240, x_min=540, y_max=262, x_max=590),
        OCRLine("Total Fat (g)", 0.99, y_min=270, x_min=40, y_max=292, x_max=195),
        OCRLine("33.1", 0.99, y_min=270, x_min=380, y_max=292, x_max=435),
        OCRLine("Saturated Fat (g)", 0.98, y_min=300, x_min=40, y_max=322, x_max=235),
        OCRLine("14.9g* / 7.6g#", 0.98, y_min=300, x_min=350, y_max=322, x_max=475),
        OCRLine("Trans Fat (g)", 0.98, y_min=330, x_min=40, y_max=352, x_max=195),
        OCRLine("0.19", 0.98, y_min=330, x_min=380, y_max=352, x_max=435),
        OCRLine("Sodium (mg)", 0.99, y_min=360, x_min=40, y_max=382, x_max=195),
        OCRLine("826", 0.99, y_min=360, x_min=380, y_max=382, x_max=435),
    )


class TestCriticalDataFlowAudit(unittest.TestCase):
    """Covers all 13 critical OCR-to-Nutrition-to-Recommendation regression requirements."""

    def test_01_02_04_06_lays_ocr_percent_rda_added_sugars_basis_and_ambiguous_sat_fat(self) -> None:
        # Req 1, 2, 4, 6: % RDA per serve must not hijack Per 100g, "0 %" must not overwrite 0.2 g,
        # Serving Size metadata must not override Per 100g, and ambiguous saturated fat stays unresolved.
        res = extract_nutrition_from_lines(_lays_indian_ocr_lines())
        self.assertTrue(res.nutrition_section_found)
        self.assertEqual(res.value_basis, "per_100g")
        self.assertEqual(res.serving_size, "20g")
        self.assertEqual(res.nutrients["calories"].value, 539.0)
        self.assertEqual(res.nutrients["protein"].value, 6.9)
        self.assertEqual(res.nutrients["total_carbohydrates"].value, 53.4)
        self.assertEqual(res.nutrients["total_sugars"].value, 2.5)
        self.assertEqual(res.nutrients["added_sugars"].value, 0.2)
        self.assertEqual(res.nutrients["total_fat"].value, 33.1)
        self.assertEqual(res.nutrients["trans_fat"].value, 0.19)
        self.assertEqual(res.nutrients["sodium"].value, 826.0)
        self.assertIsNone(res.nutrients["saturated_fat"].value)
        self.assertTrue(res.nutrients["saturated_fat"].uncertain)
        self.assertIsNone(res.nutrients["dietary_fiber"].value)
        self.assertIsNone(res.nutrients["cholesterol"].value)

    def test_03_explicit_zero_vs_missing_none(self) -> None:
        # Req 3: Explicit zero stays 0.0; unreported nutrients stay None.
        lines = [
            "Nutrition Facts",
            "Per 100g",
            "Calories 400 kcal",
            "Added Sugars 0 g",
            "Dietary Fiber 0 g",
        ]
        res = extract_nutrition_from_lines(lines)
        nf = res.to_nutrition_facts(confirmed=True)
        self.assertEqual(nf.added_sugar_g, 0.0)
        self.assertEqual(nf.fiber_g, 0.0)
        self.assertIsNone(nf.sodium_mg)
        self.assertIsNone(nf.total_sugar_g)
        self.assertIsNone(nf.protein_g)
        self.assertIn("Sodium", nf.missing_fields())

    def test_05_serving_size_20g_per_100g_calculation(self) -> None:
        # Req 5: Serving size 20g on Per 100g data computes 0.20x per serving (and 0.10x on 0.5 portion caution).
        profile = UserProfileRecord(1, 1, None, "None / General", "Balanced nutrition")
        facts = NutritionFacts(
            serving_size="20g",
            value_basis="per_100g",
            calories=539.0,
            protein_g=6.9,
            total_carbohydrates_g=53.4,
            total_sugar_g=2.5,
            added_sugar_g=0.2,
            total_fat_g=33.1,
            saturated_fat_g=None,
            trans_fat_g=0.19,
            sodium_mg=826.0,
            is_confirmed=True,
        )
        ing = (
            "Potato (83%), edible vegetable oil, seasoning (spices and condiments, "
            "iodised salt, sugar, acidity regulators (330, 296, 334), colour (160c))."
        )
        assess = assess_food_product(
            ing, _stub_prediction(ing), profile, allergies=(), restrictions=(),
            allergen_declaration="CONTAINS: None.", nutrition_facts=facts,
        )
        rec = recommend_consumption(assess, facts, profile)
        self.assertEqual(rec.decision, DECISION_PORTION_CAUTION)
        # Portion caution halves 20g -> 10g (total scale = 0.20 * 0.5 = 0.10 of per_100g values)
        self.assertIn("10 g", rec.suggested_quantity or "")
        self.assertAlmostEqual(rec.calories_for_suggested_quantity or 0.0, 53.9, places=2)
        self.assertAlmostEqual(rec.suggested_nutrients["sodium_mg"] or 0.0, 82.6, places=2)
        self.assertAlmostEqual(rec.suggested_nutrients["added_sugar_g"] or 0.0, 0.02, places=4)
        self.assertIsNone(rec.suggested_nutrients["saturated_fat_g"])

    def test_07_dataset_footer_rejected_as_ingredients(self) -> None:
        # Req 7: Promotional/footer/barcode text must be rejected before inference.
        ok, reason = validate_ingredient_text("Find us on: facebook.com/laysindia 8 901491 101820")
        self.assertFalse(ok)
        self.assertTrue(bool(reason))

    def test_08_09_10_incomplete_ingredients_lactose_vs_milk_allergy_and_withheld_qty(self) -> None:
        # Req 8, 9, 10: Incomplete ingredient text cannot produce false No Conflict; milk allergy & lactose-free remain separate; missing allergen blocks qty.
        profile = UserProfileRecord(1, 1, None, "None / General", "Balanced nutrition")
        facts = NutritionFacts(serving_size="20g", value_basis="per_100g", calories=539.0, is_confirmed=True)

        # Incomplete OCR -> dietary restriction must return Unable to Determine Reliably (not No Conflict Detected)
        assess_inc = assess_food_product(
            "Potato, salt",
            _stub_prediction("Potato, salt"),
            profile,
            allergies=(AllergyRecord(1, 1, "Milk", "Moderate"),),
            restrictions=(RestrictionRecord(1, 1, "lactose-free"),),
            allergen_declaration="",
            ocr_context=OCRQualityContext(is_ocr_input=True, ingredients_section_found=False, is_blurry=True, data_source="image_ocr"),
            nutrition_facts=facts,
        )
        self.assertEqual(assess_inc.allergy_findings[0].status, ALLERGY_UNABLE)
        self.assertEqual(assess_inc.restriction_findings[0].status, DIET_UNABLE)
        self.assertEqual(assess_inc.overall_suitability, SUITABILITY_INSUFFICIENT)
        rec_inc = recommend_consumption(assess_inc, facts, profile)
        self.assertEqual(rec_inc.decision, DECISION_INSUFFICIENT)
        self.assertIsNone(rec_inc.suggested_quantity)
        self.assertEqual(rec_inc.quantity_guidance_type, QUANTITY_TYPE_NONE)

        # Complete verified milk-free ingredients + missing allergen declaration:
        # Milk allergy -> Unable to Determine Reliably (trace cross-contact unverified, blocks quantity)
        # Lactose-free -> No Conflict Detected (distinct from protein allergy, notes package trace verification)
        clean_ing = (
            "Potato (83%), edible vegetable oil, seasoning (spices and condiments, "
            "iodised salt, sugar, acidity regulators (330, 296), colour (160c))."
        )
        assess_sep = assess_food_product(
            clean_ing,
            _stub_prediction(clean_ing),
            profile,
            allergies=(AllergyRecord(1, 1, "Milk", "Moderate"),),
            restrictions=(RestrictionRecord(1, 1, "lactose-free"),),
            allergen_declaration="",
            ocr_context=OCRQualityContext(is_ocr_input=True, ingredients_section_found=True, average_confidence=0.98, data_source="image_ocr"),
            nutrition_facts=facts,
        )
        self.assertEqual(assess_sep.allergy_findings[0].status, ALLERGY_UNABLE)
        self.assertEqual(assess_sep.restriction_findings[0].status, DIET_NO_CONFLICT)
        self.assertIn("evaluated separately from a milk-protein allergy", assess_sep.restriction_findings[0].reason.lower())
        rec_sep = recommend_consumption(assess_sep, facts, profile)
        self.assertEqual(rec_sep.decision, DECISION_INSUFFICIENT)
        self.assertIsNone(rec_sep.suggested_quantity)

    def test_11_available_nutrition_preserved_when_decision_withheld(self) -> None:
        # Req 11: Nutrition summary stays available on ConsumptionRecommendation even when decision is withheld for allergy conflict.
        profile = UserProfileRecord(1, 1, None, "None / General", "Balanced nutrition")
        facts = NutritionFacts(
            serving_size="20g",
            value_basis="per_100g",
            calories=539.0,
            total_fat_g=33.1,
            saturated_fat_g=None,
            trans_fat_g=0.19,
            sodium_mg=826.0,
            total_carbohydrates_g=53.4,
            total_sugar_g=2.5,
            added_sugar_g=0.2,
            protein_g=6.9,
            is_confirmed=True,
        )
        ing = "Potato, edible vegetable oil, milk powder, salt."
        assess = assess_food_product(
            ing, _stub_prediction(ing), profile,
            allergies=(AllergyRecord(1, 1, "Milk", "Severe"),),
            restrictions=(),
            allergen_declaration="CONTAINS: MILK.",
            nutrition_facts=facts,
        )
        rec = recommend_consumption(assess, facts, profile)
        self.assertEqual(rec.decision, DECISION_AVOID_CONFLICT)
        self.assertIsNone(rec.suggested_quantity)
        self.assertIsNotNone(rec.confirmed_nutrition_summary)
        assert rec.confirmed_nutrition_summary is not None
        self.assertEqual(rec.confirmed_nutrition_summary["calories"], 539.0)
        self.assertEqual(rec.confirmed_nutrition_summary["added_sugar_g"], 0.2)
        self.assertIsNone(rec.confirmed_nutrition_summary["saturated_fat_g"])
        self.assertTrue(any("539 kcal" in n and "Added sugars: 0.2 g" in n for n in rec.nutritional_considerations))

    def test_01_02_11_12_13_streamlit_ocr_form_reruns_withheld_summary_and_no_duplicate_history(self) -> None:
        # Req 1, 2, 11, 12, 13 end-to-end inside Streamlit AppTest
        png_buf = io.BytesIO()
        Image.new("RGB", (220, 120), "white").save(png_buf, format="PNG")
        png_bytes = png_buf.getvalue()

        class _UploadStub:
            name = "lays_packet.png"
            size = len(png_bytes)

            def getvalue(self) -> bytes:
                return png_bytes

        lays_ing = (
            "Potato (83%), edible vegetable oil, seasoning (spices and condiments, "
            "iodised salt, maltodextrin, black salt, tomato powder, sugar, "
            "acidity regulators (330, 296, 334), flavour (natural and nature identical "
            "flavouring substances), colour (160c))."
        )

        def fake_ocr(*_args: object, **_kw: object) -> OCRResult:
            return OCRResult(
                raw_text="NUTRITIONAL INFORMATION ...",
                extracted_ingredients=lays_ing,
                ingredients_section_found=True,
                line_count=24,
                average_confidence=0.985,
                blur_score=190.0,
                is_blurry=False,
                image_size=(1200, 720),
                warnings=(),
                allergen_declaration="",
                ocr_lines=_lays_indian_ocr_lines(),
            )

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            db_file = Path(tmp) / "critical_flow.db"
            prev_db_url = os.environ.get("NUTRISCAN_DB_URL")
            os.environ["NUTRISCAN_DB_URL"] = f"sqlite:///{db_file.as_posix()}"
            try:
                import streamlit as st

                st.cache_data.clear()
                st.cache_resource.clear()

                _, sf = init_db(f"sqlite:///{db_file.as_posix()}")
                user = register_user(sf, "FlowTester", "flow@example.com", "StrongPass1!")

                from database import add_user_allergy
                add_user_allergy(sf, user.user_id, "Milk", "Severe")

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
                    at.text_input[0].set_value("flow@example.com")
                    at.text_input[1].set_value("StrongPass1!")
                    [b for b in at.button if "Sign In" in b.label][0].click().run()

                    at.sidebar.radio[0].set_value("Analyze Food Label").run()
                    self.assertEqual(len(at.exception), 0)

                    # Req 1 & 2 & 4: OCR values populated accurately into form widgets
                    self.assertEqual(at.session_state["nut_value_basis"], "Per 100g")
                    self.assertEqual(at.session_state["nut_serving_size"], "20g")
                    self.assertEqual(at.session_state["nut_field_calories"], "539")
                    self.assertEqual(at.session_state["nut_field_added_sugars"], "0.2")
                    self.assertEqual(at.session_state["nut_field_saturated_fat"], "")

                    # Analyze Ingredients -> creates 1 history entry, Withheld qty, Nutrition retained internally
                    at.button(key="ocr_analyze_btn").click().run()
                    self.assertEqual(len(at.exception), 0)
                    self.assertEqual(len(list_user_analysis_history(sf, user.user_id)), 1)
                    rec = at.session_state["last_recommendation"]
                    self.assertEqual(rec.decision, DECISION_INSUFFICIENT)
                    self.assertIsNone(rec.suggested_quantity)
                    self.assertIsNotNone(rec.confirmed_nutrition_summary)
                    assert rec.confirmed_nutrition_summary is not None
                    self.assertEqual(rec.confirmed_nutrition_summary["calories"], 539.0)
                    self.assertEqual(rec.confirmed_nutrition_summary["added_sugar_g"], 0.2)
                    all_md = " ".join(str(m.value) for m in at.markdown)
                    all_sub = " ".join(str(s.value) for s in at.subheader)
                    self.assertNotIn("B. Nutrition Summary", all_md)
                    self.assertIn("Personalized Nutritional Assessment", all_sub)
                    self.assertNotIn("Rule-Based", all_sub)

                    # Req 12 & 13: Confirm Nutrition Values twice + switch mode & back -> values survive & no duplicate rows!
                    at.button(key="confirm_nutrition_btn_image_ocr").click().run()
                    at.button(key="confirm_nutrition_btn_image_ocr").click().run()
                    at.button(key="ocr_analyze_btn").click().run()
                    self.assertEqual(len(at.exception), 0)
                    self.assertEqual(len(list_user_analysis_history(sf, user.user_id)), 1)

                    at.radio(key="input_mode").set_value("Manual Text Input").run()
                    at.radio(key="input_mode").set_value("Upload Food Label Image (OCR)").run()
                    self.assertEqual(len(at.exception), 0)
                    self.assertEqual(at.session_state["nut_field_added_sugars"], "0.2")
                    self.assertEqual(at.session_state["nut_field_calories"], "539")
            finally:
                if prev_db_url is None:
                    os.environ.pop("NUTRISCAN_DB_URL", None)
                else:
                    os.environ["NUTRISCAN_DB_URL"] = prev_db_url


if __name__ == "__main__":
    unittest.main()
