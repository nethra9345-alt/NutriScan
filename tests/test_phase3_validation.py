"""Regression tests for Phase 3: dataset ingredient validation, variant matching, and nutrition preservation."""

from __future__ import annotations

import io
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
from streamlit.testing.v1 import AppTest

from assessment import (
    ALLERGY_UNABLE,
    SUITABILITY_INSUFFICIENT,
    assess_food_product,
)
from consumption_recommender import (
    DECISION_INSUFFICIENT,
    QUANTITY_TYPE_NONE,
    recommend_consumption,
)
from database import AllergyRecord, UserProfileRecord, UserRecord, init_db
from ocr_processor import MISSING_INGREDIENTS_WARNING, OCRLine, OCRResult
from predictor import (
    ADDITIVE_CATEGORIES,
    CATEGORY_DISPLAY_NAMES,
    DEFAULT_THRESHOLD,
    CategoryScore,
    PredictionResult,
)
from product_lookup import (
    DEFAULT_DATASET_PATH,
    NutritionFacts,
    _REQUIRED_COLUMNS,
    load_product_dataset,
    lookup_products,
    validate_ingredient_text,
    _row_to_product_record,
)


def _record_from_dict(row: dict[str, object]):
    return _row_to_product_record(pd.Series(row))


def _stub_prediction(
    ingredient_text: str, active_keys: tuple[str, ...] = ("emulsifier",)
) -> PredictionResult:
    scores = tuple(
        CategoryScore(
            key=key,
            display_name=CATEGORY_DISPLAY_NAMES[key],
            confidence=0.89 if key in active_keys else 0.04,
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


def _base_row(**overrides: object) -> dict[str, object]:
    row: dict[str, object] = {col: np.nan for col in _REQUIRED_COLUMNS}
    row.update(
        {
            "code": "1000000000001",
            "product_name": "Sample Snack",
            "brands": "SampleBrand",
            "categories": "Snacks",
            "ingredients_text": "",
            "image_url": "",
            "quantity": "50 g",
            "serving_size": "25 g",
            "allergens": "",
            "allergens_en": "",
            "traces": "",
            "traces_en": "",
            "additives_n": np.nan,
            "additives": "",
            "additives_tags": "",
            "additives_en": "",
            "nutrition_available": True,
        }
    )
    row.update(overrides)
    return row


def _make_sample_png_bytes() -> bytes:
    img = Image.new("RGB", (400, 200), color="white")
    draw = ImageDraw.Draw(img)
    draw.text((20, 40), "BLURRY FRONT PACK", fill="black")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


class _FakeBlurryUpload:
    def __init__(self, name: str = "blurry_lays.png") -> None:
        self.name = name
        self._data = _make_sample_png_bytes()
        self.size = len(self._data)

    def getvalue(self) -> bytes:
        return self._data


class TestPhase3DatasetValidation(unittest.TestCase):
    """Covers ingredient content validation, variant matching, missing vs zero nutrition, and blocking rules."""

    def test_1_promotional_text_rejected_as_ingredients(self) -> None:
        promo = "Find us on: facebook.com/laysindia 8 901491 101820"
        valid, reason = validate_ingredient_text(promo)
        self.assertFalse(valid)
        self.assertTrue(bool(reason))

        row = _base_row(
            code="8901491101820",
            product_name="lays",
            brands="Lay's",
            quantity="50gm 20rs",
            serving_size="1 serving (25 g)",
            ingredients_text=promo,
            **{
                "energy-kcal_100g": 528.0,
                "fat_100g": 32.0,
                "saturated-fat_100g": 12.0,
                "trans-fat_100g": 0.0,
                "carbohydrates_100g": 52.0,
                "sugars_100g": 2.4,
                "added-sugars_100g": 0.0,
                "fiber_100g": 0.0,
                "proteins_100g": 8.0,
                "sodium_100g": 0.64,
            },
        )
        rec = _record_from_dict(row)
        self.assertFalse(rec.has_ingredients)
        self.assertEqual(rec.ingredients_text, "")
        self.assertEqual(rec.raw_ingredients_text, promo)
        self.assertTrue(bool(rec.ingredients_validation_error))

    def test_2_barcode_only_text_rejected(self) -> None:
        for text in ("8901491101820", "8 901491 101820", "Barcode: 8901491101820"):
            with self.subTest(text=text):
                valid, reason = validate_ingredient_text(text)
                self.assertFalse(valid)
                self.assertTrue(bool(reason))

    def test_3_valid_ingredient_list_accepted(self) -> None:
        valid_text = "Potato, Edible Vegetable Oil (Palmolein), Spices & Condiments, Iodised Salt, Sugar"
        valid, reason = validate_ingredient_text(valid_text)
        self.assertTrue(valid, msg=reason)
        self.assertEqual(reason, "")

        row = _base_row(
            product_name="Lay's Magic Masala",
            brands="Lay's",
            ingredients_text=valid_text,
        )
        rec = _record_from_dict(row)
        self.assertTrue(rec.has_ingredients)
        self.assertEqual(rec.ingredients_text, valid_text)

    def test_4_ingredient_list_with_ins_numbers_accepted_and_code_only_rejected(self) -> None:
        with_ins = (
            "Refined Wheat Flour (Maida 62%), Edible Vegetable Oil, Sugar, "
            "Raising Agents (INS 500(ii), INS 503(ii)), Emulsifier (INS 322), Antioxidant (INS 319)"
        )
        valid, reason = validate_ingredient_text(with_ins)
        self.assertTrue(valid, msg=reason)

        code_only_valid, _ = validate_ingredient_text("INS 330, E211, E322")
        self.assertFalse(code_only_valid)

    def test_5_and_6_invalid_ingredient_text_blocks_distilbert_and_assessment(self) -> None:
        import app as nutriscan_app

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            session_factory = init_db(f"sqlite:///{(Path(tmp) / 'block_test.db').as_posix()}")
            dummy_user = UserRecord(user_id=1, name="Test", email="test@example.com", created_at="")
            fake_state: dict[str, object] = {
                "last_prediction": "stale_pred",
                "last_assessment": "stale_assess",
                "last_recommendation": "stale_rec",
            }
            with (
                patch.object(nutriscan_app.st, "session_state", fake_state),
                patch.object(nutriscan_app.st, "error") as mock_error,
                patch("app.predict_additives") as mock_predict,
                patch("app.assess_food_product") as mock_assess,
            ):
                nutriscan_app.run_prediction(
                    "Find us on: facebook.com/laysindia 8 901491 101820",
                    dummy_user,
                    session_factory,
                    input_type="dataset",
                    product_name="lays",
                )
                mock_predict.assert_not_called()
                mock_assess.assert_not_called()
                mock_error.assert_called_once()
                self.assertIn(
                    "Additive classification unavailable — valid ingredient information is required.",
                    str(mock_error.call_args[0][0]),
                )

            self.assertIsNone(fake_state["last_prediction"])
            self.assertIsNone(fake_state["last_assessment"])
            self.assertIsNone(fake_state["last_recommendation"])

    def test_7_missing_nutrition_values_remain_none(self) -> None:
        row = _base_row(
            product_name="Partially Labelled Snack",
            brands="TestBrand",
            ingredients_text="Potatoes, Salt",
            **{
                "energy-kcal_100g": 500.0,
                "fat_100g": np.nan,
                "saturated-fat_100g": "",
                "trans-fat_100g": None,
                "carbohydrates_100g": np.nan,
                "sugars_100g": np.nan,
                "added-sugars_100g": np.nan,
                "fiber_100g": np.nan,
                "proteins_100g": np.nan,
                "sodium_100g": np.nan,
            },
        )
        rec = _record_from_dict(row)
        nf = rec.nutrition_facts
        self.assertIsNotNone(nf)
        assert nf is not None
        self.assertEqual(nf.calories, 500.0)
        self.assertIsNone(nf.total_fat_g)
        self.assertIsNone(nf.saturated_fat_g)
        self.assertIsNone(nf.trans_fat_g)
        self.assertIsNone(nf.total_carbohydrates_g)
        self.assertIsNone(nf.total_sugar_g)
        self.assertIsNone(nf.added_sugar_g)
        self.assertIsNone(nf.fiber_g)
        self.assertIsNone(nf.protein_g)
        self.assertIsNone(nf.sodium_mg)
        self.assertIsNone(nf.cholesterol_mg)

    def test_8_genuine_zero_nutrition_values_remain_zero(self) -> None:
        row = _base_row(
            code="8901491101820",
            product_name="lays",
            brands="Lay's",
            serving_size="1 serving (25 g)",
            ingredients_text="Potatoes, Vegetable Oil, Salt",
            **{
                "energy-kcal_100g": 528.0,
                "trans-fat_100g": 0.0,
                "fiber_100g": 0.0,
                "added-sugars_100g": 0.0,
                "sugars_100g": 2.4,
            },
        )
        rec = _record_from_dict(row)
        nf = rec.nutrition_facts
        assert nf is not None
        self.assertEqual(nf.trans_fat_g, 0.0)
        self.assertEqual(nf.fiber_g, 0.0)
        self.assertEqual(nf.added_sugar_g, 0.0)
        self.assertEqual(nf.value_basis, "per_100g")
        self.assertEqual(nf.serving_size, "1 serving (25 g)")
        # Cholesterol is not in the dataset schema -> stays None, not 0
        self.assertIsNone(nf.cholesterol_mg)

    def test_9_generic_brand_match_not_exact_and_barcode_highest_priority(self) -> None:
        df = pd.DataFrame(
            [
                _base_row(
                    code="8901491101820",
                    product_name="lays",
                    brands="Lay's",
                    quantity="50gm 20rs",
                    serving_size="1 serving (25 g)",
                    ingredients_text="Find us on: facebook.com/laysindia 8 901491 101820",
                ),
                _base_row(
                    code="8901491102001",
                    product_name="Lay's India's Magic Masala Potato Chips",
                    brands="Lay's",
                    quantity="50 g",
                    serving_size="20 g",
                    ingredients_text="Potato, Edible Vegetable Oil (Palmolein), Spices & Condiments, Salt",
                ),
                _base_row(
                    code="8901491102002",
                    product_name="Lay's Classic Salted Potato Chips",
                    brands="Lay's",
                    quantity="50 g",
                    serving_size="20 g",
                    ingredients_text="Potato, Edible Vegetable Oil (Palmolein), Salt",
                ),
            ]
        )

        # Generic query "lays" must NOT be presented as an exact variant match
        generic_res = lookup_products(df, product_name="lays", brand_name="Lay's")
        self.assertNotEqual(generic_res.match_tier, "exact")
        self.assertFalse(generic_res.has_exact_match)
        self.assertTrue(len(generic_res.matches) >= 2)
        self.assertTrue(
            all(not m.variant_verified for m in generic_res.matches),
            msg="Generic brand query should not claim variant verification",
        )
        # Valid-ingredient variants should rank ahead of invalid promotional row
        self.assertTrue(generic_res.matches[0].record.has_ingredients)

        # Specific flavour query matches Magic Masala with verified attributes
        flavour_res = lookup_products(
            df,
            brand_name="Lay's",
            flavour="Magic Masala",
            quantity="50 g",
        )
        self.assertTrue(len(flavour_res.matches) >= 1)
        self.assertIn("Magic Masala", flavour_res.matches[0].record.product_name)
        self.assertTrue(flavour_res.matches[0].variant_verified)
        self.assertTrue(any("Flavour" in a for a in flavour_res.matches[0].matched_attributes))

        # Exact barcode match receives highest priority even if promo text exists
        barcode_res = lookup_products(df, barcode="8901491101820")
        self.assertEqual(barcode_res.match_tier, "exact")
        self.assertTrue(barcode_res.has_exact_match)
        self.assertEqual(barcode_res.matches[0].record.code, "8901491101820")
        self.assertTrue(any("Barcode" in a for a in barcode_res.matches[0].matched_attributes))

    def test_10_missing_allergen_tags_produce_uncertainty_and_no_quantity(self) -> None:
        row = _base_row(
            product_name="Lay's Classic Salted Potato Chips",
            brands="Lay's",
            ingredients_text="Potato, Edible Vegetable Oil, Salt",
            allergens="",
            allergens_en="",
            traces="",
            traces_en="",
            **{
                "energy-kcal_100g": 528.0,
                "fat_100g": 32.0,
                "saturated-fat_100g": 12.0,
                "trans-fat_100g": 0.0,
                "carbohydrates_100g": 52.0,
                "sugars_100g": 2.4,
                "added-sugars_100g": 0.0,
                "fiber_100g": 0.0,
                "proteins_100g": 8.0,
                "sodium_100g": 0.64,
            },
        )
        rec = _record_from_dict(row)
        self.assertEqual(rec.build_allergen_declaration(), "")

        pred = _stub_prediction(rec.ingredients_text, active_keys=())
        profile = UserProfileRecord(
            profile_id=1,
            user_id=1,
            date_of_birth=None,
            dietary_preference="None / General",
            nutritional_goal="Balanced nutrition",
        )
        allergies = (AllergyRecord(allergy_id=1, user_id=1, allergen_name="Milk", severity="Severe"),)
        assessment = assess_food_product(
            ingredient_text=rec.ingredients_text,
            prediction=pred,
            profile=profile,
            allergies=allergies,
            restrictions=(),
            allergen_declaration=rec.build_allergen_declaration(),
            nutrition_facts=rec.nutrition_facts,
        )
        self.assertEqual(assessment.overall_suitability, SUITABILITY_INSUFFICIENT)
        self.assertEqual(assessment.allergy_findings[0].status, ALLERGY_UNABLE)

        recommendation = recommend_consumption(
            assessment=assessment,
            nutrition_facts=rec.nutrition_facts,
            profile=profile,
        )
        self.assertEqual(recommendation.decision, DECISION_INSUFFICIENT)
        self.assertEqual(recommendation.quantity_guidance_type, QUANTITY_TYPE_NONE)
        self.assertIsNone(recommendation.suggested_quantity)

    def test_real_csv_lays_promotional_record_if_present(self) -> None:
        if not DEFAULT_DATASET_PATH.exists():
            self.skipTest("Open Food Facts India CSV not present")
        df = load_product_dataset(DEFAULT_DATASET_PATH)
        res = lookup_products(df, barcode="8901491101820")
        self.assertEqual(len(res.matches), 1)
        rec = res.matches[0].record
        self.assertIn("facebook.com", rec.raw_ingredients_text.lower())
        self.assertFalse(rec.has_ingredients)
        self.assertEqual(rec.ingredients_text, "")
        assert rec.nutrition_facts is not None
        self.assertEqual(rec.nutrition_facts.trans_fat_g, 0.0)
        self.assertEqual(rec.nutrition_facts.fiber_g, 0.0)
        self.assertEqual(rec.nutrition_facts.added_sugar_g, 0.0)
        self.assertIsNone(rec.nutrition_facts.cholesterol_mg)

    def test_apptest_blurry_image_dataset_invalid_ingredients_blocked_and_valid_variant_works(self) -> None:
        sample_df = pd.DataFrame(
            [
                _base_row(
                    code="8901491101820",
                    product_name="lays",
                    brands="Lay's",
                    quantity="50gm 20rs",
                    serving_size="1 serving (25 g)",
                    ingredients_text="Find us on: facebook.com/laysindia 8 901491 101820",
                    **{
                        "energy-kcal_100g": 528.0,
                        "fat_100g": 32.0,
                        "saturated-fat_100g": 12.0,
                        "trans-fat_100g": 0.0,
                        "carbohydrates_100g": 52.0,
                        "sugars_100g": 2.4,
                        "added-sugars_100g": 0.0,
                        "fiber_100g": 0.0,
                        "proteins_100g": 8.0,
                        "sodium_100g": 0.64,
                    },
                ),
                _base_row(
                    code="8901491102001",
                    product_name="Lay's India's Magic Masala",
                    brands="Lay's",
                    quantity="50 g",
                    serving_size="20 g",
                    ingredients_text="Potato, Edible Vegetable Oil (Palmolein), Spices & Condiments, Salt",
                    **{
                        "energy-kcal_100g": 530.0,
                        "fat_100g": 33.0,
                        "saturated-fat_100g": 13.0,
                        "trans-fat_100g": 0.0,
                        "carbohydrates_100g": 51.0,
                        "sugars_100g": 2.0,
                        "added-sugars_100g": 0.0,
                        "fiber_100g": 3.5,
                        "proteins_100g": 7.0,
                        "sodium_100g": 0.68,
                    },
                ),
            ]
        )

        def fake_blurry_ocr(_image: object, _engine: object = None) -> OCRResult:
            return OCRResult(
                raw_text="LAY'S",
                extracted_ingredients="",
                mean_confidence=0.80,
                line_count=1,
                lines_used=0,
                ingredients_detected=False,
                used_fallback=False,
                image_size=(400, 200),
                warnings=(MISSING_INGREDIENTS_WARNING,),
                allergen_declaration="",
                ocr_lines=(OCRLine("LAY'S", 0.80, 10, 10, 40, 120),),
            )

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            db_file = Path(tmp) / "phase3_apptest.db"
            prev_db_url = os.environ.get("NUTRISCAN_DB_URL")
            os.environ["NUTRISCAN_DB_URL"] = f"sqlite:///{db_file.as_posix()}"
            try:
                import streamlit as st

                st.cache_data.clear()
                st.cache_resource.clear()

                with (
                    patch("product_lookup.load_product_dataset", return_value=sample_df),
                    patch("app.load_product_dataset", return_value=sample_df),
                    patch("ocr_processor.load_ocr_engine", return_value=object()),
                    patch("ocr_processor.extract_text_from_image", side_effect=fake_blurry_ocr),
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
                    patch("streamlit.file_uploader", return_value=_FakeBlurryUpload()),
                ):
                    at = AppTest.from_file("app.py", default_timeout=30)
                    at.run()

                    # Register and go to Analyze Food Label
                    at.text_input[2].set_value("PhaseThreeUser")
                    at.text_input[3].set_value("p3@example.com")
                    at.text_input[4].set_value("StrongPass1!")
                    at.text_input[5].set_value("StrongPass1!")
                    [b for b in at.button if "Create Account" in b.label][0].click().run()

                    at.sidebar.radio[0].set_value("Analyze Food Label").run()

                    # OCR missing ingredients -> fallback search for Lay's
                    at.text_input(key="ocr_fallback_product_name").set_value("lays")
                    at.text_input(key="ocr_fallback_brand_name").set_value("Lay's")
                    at.button(key="ocr_fallback_search_btn").click().run()

                    self.assertEqual(at.session_state["input_mode"], "Search Product by Name / Brand")
                    selector = at.selectbox(key="dataset_variant_selector")
                    promo_opt = [o for o in selector.options if "8901491101820" in o][0]
                    selector.set_value(promo_opt).run()
                    at.button(key="dataset_confirm_product_btn").click().run()

                    # Promotional text record must block DistilBERT & assessment
                    self.assertTrue(at.button(key="dataset_analyze_btn").disabled)
                    self.assertIsNone(at.session_state["last_prediction"])
                    self.assertIsNone(at.session_state["last_recommendation"])

                    all_alerts = " ".join(
                        str(getattr(el, "value", ""))
                        for el in list(at.warning) + list(at.info) + list(at.error)
                    )
                    self.assertIn(
                        "Ingredient information unavailable or invalid in the selected dataset record.",
                        all_alerts,
                    )
                    self.assertIn(
                        "Additive classification unavailable — valid ingredient information is required.",
                        all_alerts,
                    )

                    # Nutrition snapshot still shown independently with genuine zeros vs Unavailable
                    df_texts = " ".join(df_el.value.to_string() for df_el in at.dataframe)
                    self.assertIn("0 g", df_texts)
                    md_text = " ".join(str(m.value) for m in at.markdown)
                    self.assertIn("Unavailable", md_text)
                    self.assertEqual(at.text_input(key="nut_field_cholesterol").value, "")

                    # Switching to valid variant unblocks analysis
                    selector2 = at.selectbox(key="dataset_variant_selector")
                    magic_opt = [o for o in selector2.options if "Magic Masala" in o][0]
                    selector2.set_value(magic_opt).run()
                    at.button(key="dataset_confirm_product_btn").click().run()
                    self.assertFalse(at.button(key="dataset_analyze_btn").disabled)
                    at.button(key="dataset_analyze_btn").click().run()
                    self.assertIsNotNone(at.session_state["last_prediction"])
                    self.assertIsNotNone(at.session_state["last_assessment"])
                    self.assertIsNotNone(at.session_state["last_recommendation"])
            finally:
                if prev_db_url is None:
                    os.environ.pop("NUTRISCAN_DB_URL", None)
                else:
                    os.environ["NUTRISCAN_DB_URL"] = prev_db_url


if __name__ == "__main__":
    unittest.main()
