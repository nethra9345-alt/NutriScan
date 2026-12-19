"""Regression tests for Phase 3 Audit fixes: barcode rules, OCR noise, ambiguous nutrition, chart order, and isolation."""

from __future__ import annotations

import io
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image

from streamlit.testing.v1 import AppTest

import app as nutriscan_app
from assessment import (
    ALLERGY_CONFLICT,
    ALLERGY_UNABLE,
    DIET_NO_CONFLICT,
    DIET_VERIFY,
    NutritionFacts,
    OCRQualityContext,
    SUITABILITY_INSUFFICIENT,
    assess_food_product,
)
from authentication import register_user
from consumption_recommender import (
    DECISION_AVOID_CONFLICT,
    DECISION_INSUFFICIENT,
    QUANTITY_TYPE_NONE,
    recommend_consumption,
)
from database import (
    AllergyRecord,
    RestrictionRecord,
    UserProfileRecord,
    init_db,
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
from product_lookup import (
    DEFAULT_DATASET_PATH,
    load_product_dataset,
    lookup_products,
    validate_ingredient_text,
)


def _stub_prediction(
    ingredient_text: str, active_keys: tuple[str, ...] = ("acidity_regulator", "colour")
) -> PredictionResult:
    scores = tuple(
        CategoryScore(
            key=key,
            display_name=CATEGORY_DISPLAY_NAMES[key],
            confidence=0.84 if key == "acidity_regulator" else 0.67 if key in active_keys else 0.05,
            predicted=key in active_keys,
        )
        for key in ADDITIVE_CATEGORIES
    )
    return PredictionResult(
        input_text=ingredient_text,
        threshold=DEFAULT_THRESHOLD,
        scores=scores,
        predicted_categories=tuple(
            sorted((s for s in scores if s.predicted), key=lambda x: x.confidence, reverse=True)
        ),
        device="cpu",
    )


class TestAuditFixesAndIntegrity(unittest.TestCase):
    """Covers Part 1–9 audit findings and fixes."""

    def test_lays_lookup_barcode_mismatch_and_promo_rejection_on_real_csv(self) -> None:
        if not DEFAULT_DATASET_PATH.exists():
            self.skipTest("Open Food Facts India CSV not present")
        df = load_product_dataset(DEFAULT_DATASET_PATH)

        # 1. Generic "lays" search never locks onto blank-brand row as exact
        res_generic = lookup_products(df, product_name="lays")
        self.assertNotEqual(res_generic.match_tier, "exact")
        self.assertFalse(res_generic.has_exact_match)
        self.assertGreater(len(res_generic.matches), 1)
        self.assertTrue(res_generic.matches[0].record.has_ingredients)
        self.assertEqual(res_generic.matches[0].match_label, "Approximate Product-Name Match")

        # 2. Barcode-only miss returns none (never random 25 products)
        res_bar_only = lookup_products(df, barcode="8901491100151")
        self.assertEqual(res_bar_only.match_tier, "none")
        self.assertEqual(len(res_bar_only.matches), 0)

        # 3. Name + non-matching barcode marks all candidates barcode_mismatch=True
        res_mismatch = lookup_products(df, product_name="lays", barcode="8901491100151")
        self.assertFalse(res_mismatch.has_exact_match)
        self.assertGreater(len(res_mismatch.matches), 0)
        self.assertTrue(all(m.barcode_mismatch for m in res_mismatch.matches))
        self.assertTrue(all("Barcode Differs" in m.match_label for m in res_mismatch.matches))

        # 4. Exact barcode match for promo record still surfaces explicit rejection_reason
        res_promo = lookup_products(df, barcode="8901491101820")
        self.assertEqual(res_promo.match_tier, "exact")
        self.assertTrue(res_promo.has_exact_match)
        self.assertEqual(res_promo.matches[0].match_label, "Exact Barcode Match")
        self.assertFalse(res_promo.matches[0].record.has_ingredients)
        self.assertTrue(bool(res_promo.matches[0].rejection_reason))

    def test_ingredient_validation_rejects_truncation_and_ocr_noise_accepts_lays(self) -> None:
        lays_ground_truth = (
            "Potato (83%), edible vegetable oil, seasoning (spices and condiments, "
            "iodised salt, maltodextrin, black salt, tomato powder, sugar, "
            "acidity regulators (330, 296, 334), flavour (natural and nature identical "
            "flavouring substances), colour (160c))."
        )
        ok, err = validate_ingredient_text(lays_ground_truth)
        self.assertTrue(ok, msg=err)

        for bad in (
            "Potato, e",
            "Water, su...",
            "@ # $ | ^ x q z",
            "Find us on: facebook.com/laysindia 8 901491 101820",
        ):
            with self.subTest(bad=bad):
                valid, reason = validate_ingredient_text(bad)
                self.assertFalse(valid)
                self.assertTrue(bool(reason))

    def test_ambiguous_saturated_fat_never_silently_picked(self) -> None:
        lines = [
            "Nutrition Information",
            "Per 100g",
            "Serving size: 20g",
            "Energy 539 kcal",
            "Total Fat 33.1g",
            "Saturated Fat 14.9g OR 7.6g",
            "Trans Fat 0.19g",
            "Carbohydrate 53.4g",
            "Total Sugars 2.5g",
            "Added Sugars 0.2g",
            "Protein 6.9g",
            "Sodium 826mg",
        ]
        res = extract_nutrition_from_lines(lines)
        self.assertEqual(res.value_basis, "per_100g")
        self.assertEqual(res.serving_size, "20g")
        self.assertEqual(res.nutrients["calories"].value, 539.0)
        self.assertEqual(res.nutrients["total_fat"].value, 33.1)
        self.assertEqual(res.nutrients["trans_fat"].value, 0.19)
        self.assertEqual(res.nutrients["sodium"].value, 826.0)
        # Ambiguous saturated fat must NOT be silently resolved to 14.9, 7.6, or 0
        self.assertIsNone(res.nutrients["saturated_fat"].value)
        self.assertTrue(res.nutrients["saturated_fat"].uncertain)
        self.assertIn("14.9g vs 7.6g", res.nutrients["saturated_fat"].raw_text)
        self.assertTrue(any("Saturated Fat" in w for w in res.warnings))

    def test_lays_safety_scenarios_part5_allergy_lactose_and_vegetarian(self) -> None:
        lays_ing = (
            "Potato (83%), edible vegetable oil, seasoning (spices and condiments, "
            "iodised salt, maltodextrin, black salt, tomato powder, sugar, "
            "acidity regulators (330, 296, 334), flavour (natural and nature identical "
            "flavouring substances), colour (160c))."
        )
        pred = _stub_prediction(lays_ing)
        facts = NutritionFacts(
            calories=539.0,
            protein_g=6.9,
            total_carbohydrates_g=53.4,
            total_sugar_g=2.5,
            added_sugar_g=0.2,
            total_fat_g=33.1,
            saturated_fat_g=None,
            trans_fat_g=0.19,
            sodium_mg=826.0,
            serving_size="20g",
            value_basis="per_100g",
            is_confirmed=False,
            data_source="image_ocr",
        )

        # A. Almond allergy + no allergen declaration -> Unable to Determine Reliably, qty withheld
        prof_a = UserProfileRecord(1, 1, None, "None / General", "Balanced nutrition")
        res_a = assess_food_product(
            lays_ing, pred, prof_a,
            allergies=(AllergyRecord(1, 1, "Almond", "Severe"),),
            restrictions=(),
            allergen_declaration="",
            ocr_context=OCRQualityContext(is_ocr_input=True, ingredients_section_found=True, data_source="image_ocr"),
            nutrition_facts=facts,
        )
        self.assertEqual(res_a.overall_suitability, SUITABILITY_INSUFFICIENT)
        self.assertEqual(res_a.allergy_findings[0].status, ALLERGY_UNABLE)
        rec_a = recommend_consumption(res_a, facts, prof_a)
        self.assertEqual(rec_a.decision, DECISION_INSUFFICIENT)
        self.assertEqual(rec_a.quantity_guidance_type, QUANTITY_TYPE_NONE)
        self.assertIsNone(rec_a.suggested_quantity)

        # B. Lactose-free restriction with milk-free verified Lay's ingredients -> does not invent milk conflict
        res_b = assess_food_product(
            lays_ing, pred, prof_a,
            allergies=(),
            restrictions=(RestrictionRecord(1, 1, "Lactose-free"),),
            allergen_declaration="",
            ocr_context=OCRQualityContext(is_ocr_input=True, ingredients_section_found=True, data_source="image_ocr"),
            nutrition_facts=facts,
        )
        self.assertEqual(res_b.restriction_findings[0].status, DIET_NO_CONFLICT)

        # C. Vegetarian preference -> flags ambiguous natural flavouring for verification
        prof_veg = UserProfileRecord(2, 2, None, "Vegetarian", "Balanced nutrition")
        res_c = assess_food_product(
            lays_ing, pred, prof_veg,
            allergies=(),
            restrictions=(),
            allergen_declaration="CONTAINS: None.",
            ocr_context=OCRQualityContext(is_ocr_input=True, ingredients_section_found=True, data_source="image_ocr"),
            nutrition_facts=facts,
        )
        self.assertIsNotNone(res_c.preference_finding)
        self.assertEqual(res_c.preference_finding.status, DIET_VERIFY)

        # D. Confirmed allergen conflict -> Potential Conflict & quantity withheld
        res_d = assess_food_product(
            lays_ing, pred, prof_a,
            allergies=(AllergyRecord(1, 1, "Almond", "Severe"),),
            restrictions=(),
            allergen_declaration="CONTAINS: ALMOND.",
            ocr_context=OCRQualityContext(is_ocr_input=True, ingredients_section_found=True, data_source="image_ocr"),
            nutrition_facts=facts,
        )
        self.assertEqual(res_d.allergy_findings[0].status, ALLERGY_CONFLICT)
        rec_d = recommend_consumption(res_d, facts, prof_a)
        self.assertEqual(rec_d.decision, DECISION_AVOID_CONFLICT)
        self.assertIsNone(rec_d.suggested_quantity)

    def test_single_ordered_mapping_across_chart_and_cards(self) -> None:
        pred = _stub_prediction("Salt, sugar, citric acid.", active_keys=("acidity_regulator", "colour"))
        df = nutriscan_app.build_scores_dataframe(pred)
        chart = nutriscan_app.render_confidence_chart(df, pred.threshold)
        chart_dict = chart.to_dict()
        y_enc = chart_dict["layer"][0]["encoding"]["y"]
        self.assertEqual(y_enc["sort"], df["Category"].tolist())
        self.assertEqual(
            df.iloc[0]["Label Key"],
            "acidity_regulator",
        )
        self.assertEqual(
            df.iloc[1]["Label Key"],
            "colour",
        )

    def test_apptest_ocr_vs_dataset_nutrition_isolation_and_stale_invalidation(self) -> None:
        _png_buf = io.BytesIO()
        Image.new("RGB", (200, 100), "white").save(_png_buf, format="PNG")
        _real_png_bytes = _png_buf.getvalue()

        class _FakeLaysUpload:
            name = "lays_packet.png"
            size = len(_real_png_bytes)

            def getvalue(self) -> bytes:
                return _real_png_bytes

        def fake_ocr(*_args: object, **_kw: object) -> OCRResult:
            return OCRResult(
                raw_text="Ingredients: Potato (83%), vegetable oil, salt\nCalories 539 kcal\nSodium 826mg",
                extracted_ingredients="Potato (83%), edible vegetable oil, iodised salt, spices.",
                ingredients_section_found=True,
                line_count=4,
                average_confidence=0.981,
                blur_score=180.0,
                is_blurry=False,
                image_size=(900, 600),
                warnings=(),
                allergen_declaration="",
                ocr_lines=(
                    OCRLine("Nutrition Information", 0.99, 10, 10, 30, 200),
                    OCRLine("Per 100g", 0.99, 35, 10, 55, 120),
                    OCRLine("Calories 539 kcal", 0.98, 60, 10, 80, 180),
                    OCRLine("Sodium 826mg", 0.98, 85, 10, 105, 160),
                    OCRLine("INGREDIENTS: Potato (83%), edible vegetable oil, iodised salt, spices.", 0.98, 120, 10, 145, 500),
                ),
            )

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            db_file = Path(tmp) / "audit_isolation.db"
            prev_db_url = os.environ.get("NUTRISCAN_DB_URL")
            os.environ["NUTRISCAN_DB_URL"] = f"sqlite:///{db_file.as_posix()}"
            try:
                import streamlit as st

                st.cache_data.clear()
                st.cache_resource.clear()

                _, sf = init_db(f"sqlite:///{db_file.as_posix()}")
                register_user(sf, "AuditUser", "audit@example.com", "StrongPass1!")

                with (
                    patch("ocr_processor.load_ocr_engine", return_value=object()),
                    patch("ocr_processor.extract_text_from_image", side_effect=fake_ocr),
                    patch("predictor.load_model_artifacts", return_value=object()),
                    patch("app.load_model_artifacts", return_value=object()),
                    patch(
                        "predictor.predict_additives",
                        side_effect=lambda text, _art: _stub_prediction(text, active_keys=()),
                    ),
                    patch(
                        "app.predict_additives",
                        side_effect=lambda text, _art: _stub_prediction(text, active_keys=()),
                    ),
                    patch("streamlit.file_uploader", return_value=_FakeLaysUpload()),
                ):
                    at = AppTest.from_file("app.py", default_timeout=25)
                    at.run()

                    at.text_input[0].set_value("audit@example.com")
                    at.text_input[1].set_value("StrongPass1!")
                    [b for b in at.button if "Sign In" in b.label][0].click().run()
                    at.sidebar.radio[0].set_value("Analyze Food Label").run()
                    self.assertEqual(len(at.exception), 0)

                    # Verify OCR calories (539) loaded and 5 separate OCR indicators rendered
                    self.assertEqual(at.session_state["nut_field_calories"], "539")
                    caps = " ".join(str(c.value) for c in at.caption)
                    self.assertIn("Ingredients Heading:", caps)
                    self.assertIn("Ingredient Validation:", caps)
                    self.assertIn("Allergen Declaration:", caps)
                    self.assertIn("Nutrition Completeness:", caps)

                    # Run analysis on OCR text
                    at.button(key="ocr_analyze_btn").click().run()
                    self.assertEqual(len(at.exception), 0)
                    self.assertIsNotNone(at.session_state["last_prediction"])

                    # Edit OCR text -> stale prediction invalidated automatically
                    at.text_area(key="ocr_extracted_text").set_value("Potato (83%), sunflower oil, iodised salt.").run()
                    self.assertEqual(len(at.exception), 0)
                    self.assertIsNone(at.session_state["last_prediction"])
                    self.assertIsNone(at.session_state["last_recommendation"])

                    # Switch to Manual Input and enter separate manual calories -> switch back to OCR -> OCR 539 preserved!
                    at.radio(key="input_mode").set_value("Manual Text Input").run()
                    self.assertEqual(len(at.exception), 0)
                    self.assertEqual(at.session_state["nut_field_calories"], "")
                    at.text_input(key="nut_field_calories").set_value("120").run()
                    self.assertEqual(len(at.exception), 0)

                    at.radio(key="input_mode").set_value("Upload Food Label Image (OCR)").run()
                    self.assertEqual(len(at.exception), 0)
                    self.assertEqual(at.session_state["nut_field_calories"], "539")
            finally:
                if prev_db_url is None:
                    os.environ.pop("NUTRISCAN_DB_URL", None)
                else:
                    os.environ["NUTRISCAN_DB_URL"] = prev_db_url


if __name__ == "__main__":
    unittest.main()
