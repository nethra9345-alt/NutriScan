"""Tests for Task 6 Open Food Facts India product dataset search and pipeline integration."""

from __future__ import annotations

import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import pandas as pd
from streamlit.testing.v1 import AppTest

from assessment import (
    ALLERGY_CONFLICT,
    ALLERGY_UNABLE,
    SUITABILITY_CONFLICT,
    assess_food_product,
)
from consumption_recommender import (
    DECISION_AVOID_CONFLICT,
    recommend_consumption,
)
from database import (
    AllergyRecord,
    UserProfileRecord,
    init_db,
    list_user_analysis_history,
)
from predictor import (
    ADDITIVE_CATEGORIES,
    CATEGORY_DISPLAY_NAMES,
    DEFAULT_THRESHOLD,
    CategoryScore,
    PredictionResult,
)
from product_dataset import (
    DATASET_SOURCE_LABEL,
    DatasetLoadError,
    ProductRecord,
    load_product_dataset,
    search_products,
)


def _stub_prediction(ingredient_text: str, active_keys: tuple[str, ...] = ("emulsifier",)) -> PredictionResult:
    """Create a deterministic PredictionResult without downloading Hugging Face weights."""
    scores: list[CategoryScore] = []
    predicted: list[CategoryScore] = []
    for key in ADDITIVE_CATEGORIES:
        is_hit = key in active_keys
        cs = CategoryScore(
            key=key,
            display_name=CATEGORY_DISPLAY_NAMES[key],
            confidence=0.88 if is_hit else 0.04,
            predicted=is_hit,
        )
        scores.append(cs)
        if is_hit:
            predicted.append(cs)
    return PredictionResult(
        input_text=ingredient_text,
        threshold=DEFAULT_THRESHOLD,
        scores=tuple(scores),
        predicted_categories=tuple(predicted),
        device="cpu",
    )


def _sample_dataframe() -> pd.DataFrame:
    """Construct an in-memory Open Food Facts schema DataFrame for isolated edge-case tests."""
    cols = [
        "code",
        "product_name",
        "brands",
        "categories",
        "ingredients_text",
        "image_url",
        "quantity",
        "serving_size",
        "allergens",
        "allergens_en",
        "traces",
        "traces_en",
        "additives_n",
        "additives",
        "additives_tags",
        "additives_en",
        "energy-kj_100g",
        "energy-kcal_100g",
        "fat_100g",
        "saturated-fat_100g",
        "trans-fat_100g",
        "carbohydrates_100g",
        "sugars_100g",
        "added-sugars_100g",
        "fiber_100g",
        "proteins_100g",
        "sodium_100g",
        "nutrition_available",
    ]
    rows = [
        {
            "code": "8901058001001",
            "product_name": "Maggi 2-Minute Masala Noodles",
            "brands": "Nestle",
            "categories": "Instant Noodles",
            "ingredients_text": "Wheat flour, palm oil, salt, mineral, guar gum, flavour enhancer (635)",
            "image_url": "",
            "quantity": "70 g",
            "serving_size": "70 g",
            "allergens": "en:gluten",
            "allergens_en": "Gluten",
            "traces": "en:milk",
            "traces_en": "Milk",
            "additives_n": 1,
            "additives": "E412 - Guar gum",
            "additives_tags": "en:e412",
            "additives_en": "E412 - Guar gum",
            "energy-kj_100g": 1790.0,
            "energy-kcal_100g": 428.0,
            "fat_100g": 15.7,
            "saturated-fat_100g": 7.1,
            "trans-fat_100g": 0.1,
            "carbohydrates_100g": 63.5,
            "sugars_100g": 2.1,
            "added-sugars_100g": None,
            "fiber_100g": 2.4,
            "proteins_100g": 8.2,
            "sodium_100g": 1.03,
            "nutrition_available": True,
        },
        {
            "code": "8901058002002",
            "product_name": "Maggi Nutri-licious Oats Noodles",
            "brands": "Nestle",
            "categories": "Instant Noodles",
            "ingredients_text": "",
            "image_url": "",
            "quantity": "72.5 g",
            "serving_size": None,
            "allergens": "",
            "allergens_en": "",
            "traces": "",
            "traces_en": "",
            "additives_n": None,
            "additives": "",
            "additives_tags": "",
            "additives_en": "",
            "energy-kj_100g": None,
            "energy-kcal_100g": None,
            "fat_100g": None,
            "saturated-fat_100g": None,
            "trans-fat_100g": None,
            "carbohydrates_100g": None,
            "sugars_100g": None,
            "added-sugars_100g": None,
            "fiber_100g": None,
            "proteins_100g": None,
            "sodium_100g": None,
            "nutrition_available": False,
        },
        {
            "code": "7622201751234",
            "product_name": "Oreo Chocolatey Sandwich Biscuits",
            "brands": "Cadbury, Mondelez",
            "categories": "Biscuits",
            "ingredients_text": "Refined wheat flour, sugar, palmolein, cocoa solids, soy lecithin, sodium bicarbonate",
            "image_url": "",
            "quantity": "120 g",
            "serving_size": "30 g",
            "allergens": "en:gluten,en:soybeans",
            "allergens_en": "Gluten, Soybeans",
            "traces": "",
            "traces_en": "",
            "additives_n": 2,
            "additives": "E322i - Soy lecithin, E500ii - Sodium bicarbonate",
            "additives_tags": "en:e322i,en:e500ii",
            "additives_en": "E322i, E500ii",
            "energy-kj_100g": None,
            "energy-kcal_100g": 483.0,
            "fat_100g": 19.6,
            "saturated-fat_100g": 9.3,
            "trans-fat_100g": None,
            "carbohydrates_100g": 71.7,
            "sugars_100g": 38.0,
            "added-sugars_100g": 35.0,
            "fiber_100g": None,
            "proteins_100g": 5.0,
            "sodium_100g": 0.45,
            "nutrition_available": True,
        },
    ]
    return pd.DataFrame(rows, columns=cols)


class TestProductDataset(unittest.TestCase):
    """Covers dataset loading, search, missing-field safety, assessment & AppTest integration."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.real_df = load_product_dataset()

    def test_real_dataset_loads_with_expected_row_count(self) -> None:
        self.assertEqual(len(self.real_df), 23000)
        with self.assertRaises(DatasetLoadError):
            load_product_dataset(Path("data/does_not_exist_12345.csv"))

    def test_case_insensitive_partial_search_and_multiple_variants(self) -> None:
        matches = search_products(self.real_df, "oreo", limit=15)
        self.assertGreater(len(matches), 1)
        self.assertTrue(
            all(
                "oreo" in m.product_name.lower() or "oreo" in m.brands.lower()
                for m in matches
            )
        )
        # Search by brand + product partial tokens
        nestle_matches = search_products(self.real_df, "nestle maggi", limit=15)
        self.assertGreater(len(nestle_matches), 0)

        # Barcode exact search on synthetic sample
        df = _sample_dataframe()
        barcode_hits = search_products(df, "7622201751234")
        self.assertEqual(len(barcode_hits), 1)
        self.assertEqual(barcode_hits[0].product_name, "Oreo Chocolatey Sandwich Biscuits")

        # Empty query returns no results
        self.assertEqual(search_products(df, "   "), [])

    def test_nutrition_mapping_and_missing_fields_preserved(self) -> None:
        df = _sample_dataframe()
        noodles = search_products(df, "Masala Noodles")[0]
        self.assertTrue(noodles.has_ingredients)
        self.assertTrue(noodles.has_nutrition)
        self.assertIsNotNone(noodles.nutrition_facts)
        nf = noodles.nutrition_facts
        assert nf is not None
        self.assertEqual(nf.value_basis, "per_100g")
        self.assertFalse(nf.is_confirmed)
        self.assertEqual(nf.calories, 428.0)
        # 1.03 g sodium/100g -> 1030.0 mg/100g
        self.assertAlmostEqual(nf.sodium_mg or 0.0, 1030.0, places=2)
        # Added sugars absent in dataset row must stay None (never 0)
        self.assertIsNone(nf.added_sugar_g)
        self.assertEqual(noodles.source, DATASET_SOURCE_LABEL)
        self.assertIn("CONTAINS (Open Food Facts allergens): Gluten", noodles.build_allergen_declaration())
        self.assertIn("MAY CONTAIN (Open Food Facts traces): Milk", noodles.build_allergen_declaration())

    def test_incomplete_record_never_fabricates_or_claims_allergen_safe(self) -> None:
        df = _sample_dataframe()
        incomplete = search_products(df, "Oats Noodles")[0]
        self.assertFalse(incomplete.has_ingredients)
        self.assertFalse(incomplete.has_nutrition)
        self.assertFalse(incomplete.has_allergen_info)
        self.assertTrue(incomplete.is_incomplete)
        self.assertEqual(incomplete.build_allergen_declaration(), "")
        self.assertGreaterEqual(len(incomplete.completeness_warnings), 3)

        # Evaluate assessment with missing allergen declaration + milk allergy:
        # missing allergen tags in dataset must NEVER report safe.
        pred = _stub_prediction("oats flour", active_keys=())
        milk_allergy = (
            AllergyRecord(allergy_id=1, user_id=1, allergen_name="Milk", severity="Severe"),
        )
        assessment = assess_food_product(
            ingredient_text="oats flour",
            prediction=pred,
            profile=None,
            allergies=milk_allergy,
            restrictions=(),
            allergen_declaration=incomplete.build_allergen_declaration(),
            nutrition_facts=incomplete.nutrition_facts,
        )
        self.assertEqual(assessment.allergy_findings[0].status, ALLERGY_UNABLE)

    def test_allergen_conflict_and_personalized_consumption_decision(self) -> None:
        df = _sample_dataframe()
        oreo = search_products(df, "Oreo Chocolatey")[0]
        pred = _stub_prediction(oreo.ingredients_text, active_keys=("emulsifier", "raising_agent"))

        soy_allergy_user_profile = UserProfileRecord(
            profile_id=1,
            user_id=1,
            date_of_birth=None,
            dietary_preference="None / General",
            nutritional_goal="Low sugar",
        )
        soy_allergy = (
            AllergyRecord(allergy_id=1, user_id=1, allergen_name="Soy", severity="Severe"),
        )
        assessment = assess_food_product(
            ingredient_text=oreo.ingredients_text,
            prediction=pred,
            profile=soy_allergy_user_profile,
            allergies=soy_allergy,
            restrictions=(),
            allergen_declaration=oreo.build_allergen_declaration(),
            nutrition_facts=oreo.nutrition_facts,
        )
        self.assertEqual(assessment.overall_suitability, SUITABILITY_CONFLICT)
        self.assertEqual(assessment.allergy_findings[0].status, ALLERGY_CONFLICT)

        rec = recommend_consumption(
            assessment=assessment,
            nutrition_facts=oreo.nutrition_facts,
            profile=soy_allergy_user_profile,
        )
        self.assertEqual(rec.decision, DECISION_AVOID_CONFLICT)

    def test_streamlit_apptest_product_search_fallback_missing_ingredients_and_full_pipeline(self) -> None:
        sample_df = _sample_dataframe()

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            db_file = Path(tmp) / "product_search_test.db"
            prev_db_url = os.environ.get("NUTRISCAN_DB_URL")
            os.environ["NUTRISCAN_DB_URL"] = f"sqlite:///{db_file.as_posix()}"
            try:
                import streamlit as st
                st.cache_data.clear()
                st.cache_resource.clear()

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
                    at = AppTest.from_file("app.py", default_timeout=15)
                    at.run()

                    # Register & sign in user
                    at.text_input[2].set_value("DatasetUser")
                    at.text_input[3].set_value("dataset@example.com")
                    at.text_input[4].set_value("StrongPass1!")
                    at.text_input[5].set_value("StrongPass1!")
                    [b for b in at.button if "Create Account" in b.label][0].click().run()

                    # Navigate to Analyze Food Label and pick "Search Product by Name / Brand"
                    at.sidebar.radio[0].set_value("Analyze Food Label").run()
                    at.radio(key="input_mode").set_value("Search Product by Name / Brand").run()

                    # 1. Non-existent product fallback
                    at.text_input(key="product_search_query").set_value("zzzznonexistent999")
                    at.button(key="product_search_btn").click().run()
                    warnings = [w.value for w in at.warning]
                    self.assertIn("Product not found in the available dataset.", warnings)

                    # Click fallback switch to Manual Text Input and switch back
                    at.button(key="dataset_fallback_manual_btn").click().run()
                    self.assertEqual(at.session_state["input_mode"], "Manual Text Input")
                    at.radio(key="input_mode").set_value("Search Product by Name / Brand").run()

                    # 2. Search "Maggi" returning 2 variants -> confirm incomplete Oats variant -> DistilBERT blocked
                    at.text_input(key="product_search_query").set_value("Maggi")
                    at.button(key="product_search_btn").click().run()
                    self.assertIsNotNone(at.session_state["product_lookup_result"])
                    self.assertFalse(at.session_state["dataset_product_confirmed"])

                    selector = at.selectbox(key="dataset_variant_selector")
                    oats_opt = [o for o in selector.options if "Oats Noodles" in o][0]
                    selector.set_value(oats_opt).run()
                    at.button(key="dataset_confirm_product_btn").click().run()
                    self.assertTrue(at.session_state["dataset_product_confirmed"])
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

                    # 3. Switch to Masala Noodles variant -> confirm -> run full pipeline
                    selector = at.selectbox(key="dataset_variant_selector")
                    masala_opt = [o for o in selector.options if "Masala Noodles" in o][0]
                    selector.set_value(masala_opt).run()
                    self.assertFalse(at.session_state["dataset_product_confirmed"])
                    at.button(key="dataset_confirm_product_btn").click().run()
                    self.assertTrue(at.session_state["dataset_product_confirmed"])
                    at.button(key="dataset_analyze_btn").click().run()

                    self.assertIsNotNone(at.session_state["last_prediction"])
                    self.assertIsNotNone(at.session_state["last_assessment"])
                    self.assertIsNotNone(at.session_state["last_recommendation"])

                    subheaders = [s.value for s in at.subheader]
                    self.assertTrue(
                        any("AI Additive Functional Category Classification" in s for s in subheaders)
                    )
                    self.assertTrue(
                        any("Personalized Nutritional Assessment" in s for s in subheaders)
                    )
                    self.assertTrue(
                        any("Personalized Consumption Recommendation" in s for s in subheaders)
                    )

                    # Verify saved in analysis_history with product_dataset input_type
                    _, sf = init_db(f"sqlite:///{db_file.as_posix()}")
                    history = list_user_analysis_history(sf, user_id=1)
                    self.assertEqual(len(history), 1)
                    self.assertEqual(history[0].input_type, "product_dataset")
                    self.assertIn("Masala Noodles", history[0].product_name)
            finally:
                if prev_db_url is None:
                    os.environ.pop("NUTRISCAN_DB_URL", None)
                else:
                    os.environ["NUTRISCAN_DB_URL"] = prev_db_url


if __name__ == "__main__":
    unittest.main()
