"""Tests for Task 5.3 product lookup (exact/brand/fuzzy), confirmation gate, & dashboard nav."""

from __future__ import annotations

import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import pandas as pd
from streamlit.testing.v1 import AppTest

from database import get_user_profile, init_db, list_user_allergies, list_user_analysis_history
from predictor import (
    ADDITIVE_CATEGORIES,
    CATEGORY_DISPLAY_NAMES,
    DEFAULT_THRESHOLD,
    CategoryScore,
    PredictionResult,
)
from product_lookup import (
    load_product_dataset,
    lookup_products,
    normalize_lookup_text,
)


def _stub_prediction(ingredient_text: str, active_keys: tuple[str, ...] = ("emulsifier",)) -> PredictionResult:
    """Create deterministic DistilBERT prediction output for AppTest without HF download."""
    scores: list[CategoryScore] = []
    predicted: list[CategoryScore] = []
    for key in ADDITIVE_CATEGORIES:
        hit = key in active_keys
        cs = CategoryScore(
            key=key,
            display_name=CATEGORY_DISPLAY_NAMES[key],
            confidence=0.91 if hit else 0.03,
            predicted=hit,
        )
        scores.append(cs)
        if hit:
            predicted.append(cs)
    return PredictionResult(
        input_text=ingredient_text,
        threshold=DEFAULT_THRESHOLD,
        scores=tuple(scores),
        predicted_categories=tuple(predicted),
        device="cpu",
    )


def _lookup_test_df() -> pd.DataFrame:
    """Construct representative dataset records with Oreo, Nestle, missing fields, and duplicates."""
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
            "code": "7622201750001",
            "product_name": "Oreo Double Stuf",
            "brands": "Oreo, Mondelez",
            "categories": "Biscuits",
            "ingredients_text": "Sugar, unbleached enriched wheat flour, palm oil, cocoa, soy lecithin",
            "image_url": "",
            "quantity": "157 g",
            "serving_size": "29 g",
            "allergens": "en:gluten,en:soybeans",
            "allergens_en": "Gluten, Soybeans",
            "traces": "",
            "traces_en": "",
            "additives_n": 1,
            "additives": "E322i - Soy lecithin",
            "additives_tags": "en:e322i",
            "additives_en": "E322i - Soy lecithin",
            "energy-kj_100g": None,
            "energy-kcal_100g": 489.0,
            "fat_100g": 22.0,
            "saturated-fat_100g": 8.5,
            "trans-fat_100g": None,
            "carbohydrates_100g": 69.0,
            "sugars_100g": 44.8,
            "added-sugars_100g": None,
            "fiber_100g": 2.0,
            "proteins_100g": 3.4,
            "sodium_100g": 0.34,
            "nutrition_available": True,
        },
        {
            "code": "7622201750002",
            "product_name": "Oreo Original Biscuit",
            "brands": "Cadbury, Oreo",
            "categories": "Biscuits",
            "ingredients_text": "Wheat flour, sugar, palm oil, cocoa solids, sodium bicarbonate, soy lecithin",
            "image_url": "",
            "quantity": "120 g",
            "serving_size": "30 g",
            "allergens": "en:gluten,en:soybeans",
            "allergens_en": "Gluten, Soybeans",
            "traces": "en:milk",
            "traces_en": "Milk",
            "additives_n": 2,
            "additives": "E500ii, E322i",
            "additives_tags": "en:e500ii,en:e322i",
            "additives_en": "E500ii, E322i",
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
        {
            "code": "8901058009999",
            "product_name": "Maggi Special Noodles",
            "brands": "Nestle",
            "categories": "Noodles",
            "ingredients_text": "",
            "image_url": "",
            "quantity": "70 g",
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
    ]
    return pd.DataFrame(rows, columns=cols)


class TestProductLookupAndNavigation(unittest.TestCase):
    """Covers Task 5.3 lookup tiers, missing fields, confirmation gate, isolation, and nav fix."""

    def test_normalization_and_exact_product_name_match(self) -> None:
        self.assertEqual(normalize_lookup_text("  Oreo - Double!  Stuf "), "oreo double stuf")
        df = _lookup_test_df()
        res = lookup_products(df, product_name="  oreo, double-stuf!! ")
        self.assertEqual(res.match_tier, "approximate")
        self.assertFalse(res.has_exact_match)
        self.assertFalse(res.has_fuzzy_only)
        self.assertEqual(len(res.matches), 1)
        self.assertEqual(res.matches[0].record.product_name, "Oreo Double Stuf")
        self.assertEqual(res.matches[0].match_label, "Approximate Product-Name Match")

    def test_exact_brand_name_match_and_case_insensitive_multiple_matches(self) -> None:
        df = _lookup_test_df()
        res = lookup_products(df, brand_name="  OREO ")
        self.assertEqual(res.match_tier, "partial")
        self.assertFalse(res.has_exact_match)
        self.assertTrue(res.is_ambiguous)
        self.assertEqual(len(res.matches), 2)
        self.assertFalse(res.matches[0].variant_verified)
        names = {m.record.product_name for m in res.matches}
        self.assertEqual(names, {"Oreo Double Stuf", "Oreo Original Biscuit"})

        # Partial normalized lookup combining product name & brand
        partial_res = lookup_products(df, product_name="Oreo Biscuit", brand_name="Cadbury")
        self.assertEqual(partial_res.match_tier, "partial")
        self.assertEqual(partial_res.matches[0].record.product_name, "Oreo Original Biscuit")

    def test_fuzzy_product_name_matching_as_secondary_tier_and_not_found(self) -> None:
        df = _lookup_test_df()
        # Typo "Oreoo Doubl Stuf" fails exact & partial, falls back to secondary fuzzy tier
        fuzzy_res = lookup_products(df, product_name="Oreoo Doubl Stuf")
        self.assertEqual(fuzzy_res.match_tier, "fuzzy")
        self.assertTrue(fuzzy_res.has_fuzzy_only)
        self.assertTrue(fuzzy_res.is_ambiguous)
        self.assertTrue(fuzzy_res.requires_user_confirmation)
        self.assertGreater(len(fuzzy_res.matches), 0)
        self.assertTrue(fuzzy_res.matches[0].is_fuzzy)
        self.assertEqual(fuzzy_res.matches[0].record.product_name, "Oreo Double Stuf")

        # Non-existent product returns "none"
        none_res = lookup_products(df, product_name="zzzzunrelated999", brand_name="no_brand")
        self.assertEqual(none_res.match_tier, "none")
        self.assertEqual(len(none_res.matches), 0)
        self.assertEqual(none_res.message, "Product not found in the available dataset.")

    def test_missing_ingredients_and_missing_nutrition_preserved_as_unavailable(self) -> None:
        df = _lookup_test_df()
        res = lookup_products(df, product_name="Maggi Special Noodles", brand_name="Nestle")
        self.assertEqual(res.match_tier, "approximate")
        self.assertEqual(res.matches[0].match_label, "Approximate Product-Name + Brand Match")
        rec = res.matches[0].record
        self.assertFalse(rec.has_ingredients)
        self.assertEqual(rec.ingredients_text, "")
        self.assertFalse(rec.has_nutrition)
        self.assertIsNone(rec.nutrition_facts)
        self.assertTrue(rec.is_incomplete)

        # Real CSV inspection sanity check: no crash on missing fields in real Open Food Facts data
        real_df = load_product_dataset()
        real_hits = lookup_products(real_df, product_name="Oreo", limit=10)
        self.assertGreater(len(real_hits.matches), 0)

    def test_dashboard_navigation_fix_confirmation_gate_pipeline_and_user_isolation(self) -> None:
        sample_df = _lookup_test_df()

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            db_file = Path(tmp) / "task53_nav_lookup.db"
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
                    at = AppTest.from_file("app.py", default_timeout=25)
                    at.run()

                    # 1. Register User A
                    at.text_input[2].set_value("Alice")
                    at.text_input[3].set_value("alice@example.com")
                    at.text_input[4].set_value("StrongPass1!")
                    at.text_input[5].set_value("StrongPass1!")
                    [b for b in at.button if "Create Account" in b.label][0].click().run()
                    self.assertEqual(at.session_state["active_nav"], "Personal Dashboard")

                    # 2. Test ALL Dashboard Navigation buttons without StreamlitAPIException!
                    at.button(key="dash_goto_profile").click().run()
                    self.assertEqual(len(at.exception), 0)
                    self.assertEqual(at.session_state["active_nav"], "Profile, Allergies & Restrictions")

                    # Save User A profile (Vegan, Low sugar)
                    at.selectbox[0].set_value("Vegan")
                    at.text_input[0].set_value("Low sugar")
                    [b for b in at.button if "Save Profile" in b.label][0].click().run()

                    # Navigate back to Personal Dashboard -> View Full History -> back -> Analyze Food Label
                    at.sidebar.radio[0].set_value("Personal Dashboard").run()
                    at.button(key="dash_goto_history").click().run()
                    self.assertEqual(len(at.exception), 0)
                    self.assertEqual(at.session_state["active_nav"], "Analysis History")

                    at.sidebar.radio[0].set_value("Personal Dashboard").run()
                    at.button(key="dash_goto_analyzer").click().run()
                    self.assertEqual(len(at.exception), 0)
                    self.assertEqual(at.session_state["active_nav"], "Analyze Food Label")

                    # 3. Search "Oreo" -> multiple matches -> confirm required before Analyze button exists
                    at.radio(key="input_mode").set_value("Search Product by Name / Brand").run()
                    at.text_input(key="product_search_query").set_value("Oreo Biscuit")
                    at.text_input(key="product_brand_query").set_value("Oreo")
                    at.button(key="product_search_btn").click().run()

                    self.assertFalse(at.session_state["dataset_product_confirmed"])
                    # Analyze button must NOT appear until product is explicitly confirmed!
                    self.assertFalse(any(b.key == "dataset_analyze_btn" for b in at.button))

                    # Confirm matched product -> now ingredients & nutrition load -> analyze
                    at.button(key="dataset_confirm_product_btn").click().run()
                    self.assertTrue(at.session_state["dataset_product_confirmed"])
                    self.assertTrue(
                        any("Dataset" in cap.value for cap in at.caption)
                    )

                    at.button(key="dataset_analyze_btn").click().run()
                    self.assertIsNotNone(at.session_state["last_prediction"])
                    self.assertIsNotNone(at.session_state["last_assessment"])
                    self.assertIsNotNone(at.session_state["last_recommendation"])

                    # 4. Logout User A & Register User B -> User A's profile/history stays isolated
                    at.button(key="sidebar_logout_btn").click().run()
                    self.assertEqual(len(at.exception), 0)

                    at.text_input[2].set_value("Bob")
                    at.text_input[3].set_value("bob@example.com")
                    at.text_input[4].set_value("StrongPass2!")
                    at.text_input[5].set_value("StrongPass2!")
                    [b for b in at.button if "Create Account" in b.label][0].click().run()

                    # Dataset state cleared on user switch
                    self.assertFalse(at.session_state["dataset_product_confirmed"])
                    self.assertIsNone(at.session_state["selected_dataset_product"])

                    _, sf = init_db(f"sqlite:///{db_file.as_posix()}")
                    alice_prof = get_user_profile(sf, user_id=1)
                    bob_prof = get_user_profile(sf, user_id=2)
                    self.assertEqual(alice_prof.dietary_preference, "Vegan")
                    self.assertEqual(alice_prof.nutritional_goal, "Low sugar")
                    self.assertIsNotNone(bob_prof)
                    self.assertEqual(bob_prof.dietary_preference, "")
                    self.assertEqual(bob_prof.nutritional_goal, "")
                    self.assertEqual(len(list_user_analysis_history(sf, user_id=1)), 1)
                    self.assertEqual(len(list_user_analysis_history(sf, user_id=2)), 0)
            finally:
                if prev_db_url is None:
                    os.environ.pop("NUTRISCAN_DB_URL", None)
                else:
                    os.environ["NUTRISCAN_DB_URL"] = prev_db_url


if __name__ == "__main__":
    unittest.main()
