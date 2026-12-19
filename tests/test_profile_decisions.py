"""Tests for strictly profile-scoped assessment, product switching, and YES/NO/UNABLE decisions."""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import streamlit as st
from streamlit.testing.v1 import AppTest

import app as nutriscan_app
from assessment import (
    ALLERGY_CONFLICT,
    ALLERGY_NO_MATCH,
    ALLERGY_UNABLE,
    DIET_CONFLICT,
    DIET_NO_CONFLICT,
    DIET_UNABLE,
    DIET_VERIFY,
    OCRQualityContext,
    assess_food_product,
)
from authentication import register_user
from database import (
    AllergyRecord,
    RestrictionRecord,
    UserProfileRecord,
    add_user_allergy,
    add_user_restriction,
    init_db,
    list_user_allergies,
    upsert_user_profile,
)
from predictor import (
    ADDITIVE_CATEGORIES,
    CATEGORY_DISPLAY_NAMES,
    DEFAULT_THRESHOLD,
    CategoryScore,
    PredictionResult,
)
from product_lookup import DEFAULT_DATASET_PATH, load_product_dataset, lookup_products


def _stub_prediction(ingredient_text: str) -> PredictionResult:
    scores = tuple(
        CategoryScore(
            key=k,
            display_name=CATEGORY_DISPLAY_NAMES[k],
            confidence=0.88 if k == "raising_agent" else 0.05,
            predicted=(k == "raising_agent"),
        )
        for k in ADDITIVE_CATEGORIES
    )
    return PredictionResult(
        input_text=ingredient_text,
        threshold=DEFAULT_THRESHOLD,
        scores=scores,
        predicted_categories=tuple(s for s in scores if s.predicted),
        device="cpu",
    )


class TestProfileScopedDecisions(unittest.TestCase):
    """Verify user-profile isolation, real dataset products, and YES/NO/UNABLE outcomes."""

    @classmethod
    def setUpClass(cls) -> None:
        if not DEFAULT_DATASET_PATH.exists():
            raise unittest.SkipTest("Open Food Facts India CSV not present")
        cls.df = load_product_dataset(DEFAULT_DATASET_PATH)

    def _get_product(self, name: str, brand: str = "", barcode: str = ""):
        res = lookup_products(self.df, product_name=name, brand_name=brand, barcode=barcode, limit=10)
        self.assertGreater(len(res.matches), 0, f"No product found for {name} / {brand}")
        if barcode:
            for m in res.matches:
                if m.record.code == barcode:
                    return m.record
        return res.matches[0].record

    def test_almond_and_lactose_free_across_real_products(self) -> None:
        prof = UserProfileRecord(1, 1, None, "None / General", "Balanced nutrition")
        allergies = (AllergyRecord(1, 1, "Almond", "Moderate"),)
        restrictions = (RestrictionRecord(1, 1, "Lactose-Free"),)

        # 1. Good Day (8901063093676): contains Almonds (5%) AND Milk Solids -> NO
        good_day = self._get_product("Good Day", "Britannia", barcode="8901063093676")
        res_gd = assess_food_product(
            good_day.ingredients_text,
            _stub_prediction(good_day.ingredients_text),
            prof,
            allergies,
            restrictions,
            allergen_declaration=good_day.build_allergen_declaration(),
            ocr_context=OCRQualityContext(is_ocr_input=False, data_source="product_dataset"),
        )
        self.assertIsNone(res_gd.preference_finding)
        self.assertEqual(res_gd.allergy_findings[0].status, ALLERGY_CONFLICT)
        self.assertEqual(res_gd.restriction_findings[0].status, DIET_CONFLICT)
        code, headline, _ = nutriscan_app._compute_direct_consumption_decision(res_gd)
        self.assertEqual(code, "NO")
        self.assertIn("FINAL DECISION: NO", headline)

        # 2. Britannia 5050(72g) (8901063016781): complete wheat biscuit, allergens='gluten, sulphur...',
        #    no almond and no milk/lactose -> NO CONFLICT DETECTED for both -> YES
        b5050 = self._get_product("Britannia 5050", "Britannia", barcode="8901063016781")
        res_5050 = assess_food_product(
            b5050.ingredients_text,
            _stub_prediction(b5050.ingredients_text),
            prof,
            allergies,
            restrictions,
            allergen_declaration=b5050.build_allergen_declaration(),
            ocr_context=OCRQualityContext(is_ocr_input=False, data_source="product_dataset"),
        )
        self.assertEqual(res_5050.allergy_findings[0].status, ALLERGY_NO_MATCH)
        self.assertEqual(res_5050.restriction_findings[0].status, DIET_NO_CONFLICT)
        code, headline, _ = nutriscan_app._compute_direct_consumption_decision(res_5050)
        self.assertEqual(code, "YES")
        self.assertEqual(headline, "FINAL DECISION: YES — No conflict detected with your registered profile.")

        # 3. Oreo 43.75g (7622201756697): allergens='gluten, soybeans...', traces='gluten, milk'
        oreo = self._get_product("Oreo", "Cadbury", barcode="7622201756697")
        res_or = assess_food_product(
            oreo.ingredients_text,
            _stub_prediction(oreo.ingredients_text),
            prof,
            allergies,
            restrictions,
            allergen_declaration=oreo.build_allergen_declaration(),
            ocr_context=OCRQualityContext(is_ocr_input=False, data_source="product_dataset"),
        )
        self.assertEqual(res_or.allergy_findings[0].status, ALLERGY_NO_MATCH)
        self.assertEqual(res_or.restriction_findings[0].status, DIET_VERIFY)
        code, _, _ = nutriscan_app._compute_direct_consumption_decision(res_or)
        self.assertEqual(code, "UNABLE")

        # 4a. Lay's Sizzlin Hot (8901491001809): actually contains Buttermilk Powder -> CONFLICT -> NO
        lays_hot = self._get_product("Lay's Sizzlin Hot", "Lay's", barcode="8901491001809")
        res_hot = assess_food_product(
            lays_hot.ingredients_text,
            _stub_prediction(lays_hot.ingredients_text),
            prof,
            allergies,
            restrictions,
            allergen_declaration=lays_hot.build_allergen_declaration(),
            ocr_context=OCRQualityContext(is_ocr_input=False, data_source="product_dataset"),
        )
        self.assertEqual(res_hot.restriction_findings[0].status, DIET_CONFLICT)
        self.assertEqual(nutriscan_app._compute_direct_consumption_decision(res_hot)[0], "NO")

        # 4b. Yellow Salted Lays (8901491503013): no milk, no almond, but allergens='' -> UNABLE (never CONFLICT/NO!)
        lays = self._get_product("Yellow Salted Lays", "Lay's", barcode="8901491503013")
        res_ly = assess_food_product(
            lays.ingredients_text,
            _stub_prediction(lays.ingredients_text),
            prof,
            allergies,
            restrictions,
            allergen_declaration=lays.build_allergen_declaration(),
            ocr_context=OCRQualityContext(is_ocr_input=False, data_source="product_dataset"),
        )
        self.assertEqual(res_ly.allergy_findings[0].status, ALLERGY_UNABLE)
        self.assertEqual(res_ly.restriction_findings[0].status, DIET_NO_CONFLICT)
        code, headline, _ = nutriscan_app._compute_direct_consumption_decision(res_ly)
        self.assertEqual(code, "UNABLE")
        self.assertTrue(headline.startswith("UNABLE TO VERIFY"))

    def test_no_allergies_or_restrictions_returns_yes_even_when_allergens_missing(self) -> None:
        prof = UserProfileRecord(1, 1, None, "None / General", "Balanced nutrition")
        for prod in [
            self._get_product("Good Day", "Britannia", barcode="8901063093676"),
            self._get_product("Oreo", "Cadbury", barcode="7622201756697"),
            self._get_product("Lay's Sizzlin Hot", "Lay's", barcode="8901491001809"),
            self._get_product("Marie GOLD", "Britannia", barcode="8901063023949"),
            self._get_product("Maggi", "Nestle", barcode="0008146801666"),
        ]:
            res = assess_food_product(
                prod.ingredients_text,
                _stub_prediction(prod.ingredients_text),
                prof,
                (),
                (),
                allergen_declaration=prod.build_allergen_declaration(),
                ocr_context=OCRQualityContext(is_ocr_input=False, data_source="product_dataset"),
            )
            self.assertEqual(res.allergy_findings, ())
            self.assertEqual(res.restriction_findings, ())
            self.assertIsNone(res.preference_finding)
            code, _, _ = nutriscan_app._compute_direct_consumption_decision(res)
            self.assertEqual(code, "YES", f"Failed YES for {prod.display_title()}")

    def test_gluten_and_vegetarian_profiles_across_products(self) -> None:
        prof_gluten = UserProfileRecord(1, 1, None, "None / General", "")
        gluten_rest = (RestrictionRecord(1, 1, "Gluten-Free"),)

        # Marie Gold has wheat flour -> NO (CONFLICT)
        marie = self._get_product("Marie GOLD", "Britannia", barcode="8901063023949")
        res_mg = assess_food_product(
            marie.ingredients_text,
            _stub_prediction(marie.ingredients_text),
            prof_gluten,
            (),
            gluten_rest,
            allergen_declaration=marie.build_allergen_declaration(),
        )
        self.assertEqual(res_mg.restriction_findings[0].status, DIET_CONFLICT)
        self.assertEqual(nutriscan_app._compute_direct_consumption_decision(res_mg)[0], "NO")

        # Maggie 55g ("Flour, Masala") has unqualified flour -> UNABLE TO VERIFY (not false YES)
        maggie_flour = self._get_product("Maggie", "Nestle", barcode="36903690")
        res_mf = assess_food_product(
            maggie_flour.ingredients_text,
            _stub_prediction(maggie_flour.ingredients_text),
            prof_gluten,
            (),
            gluten_rest,
            allergen_declaration=maggie_flour.build_allergen_declaration(),
        )
        self.assertEqual(res_mf.restriction_findings[0].status, DIET_VERIFY)
        self.assertEqual(nutriscan_app._compute_direct_consumption_decision(res_mf)[0], "UNABLE")

        # Vegetarian preference evaluated ONLY when selected (toastea premium rusk has clean veg list)
        prof_veg = UserProfileRecord(2, 2, None, "Vegetarian", "")
        rusk = self._get_product("toastea premium rusk", "Britannia", barcode="8901063325746")
        res_veg_rusk = assess_food_product(
            rusk.ingredients_text,
            _stub_prediction(rusk.ingredients_text),
            prof_veg,
            (),
            (),
            allergen_declaration=rusk.build_allergen_declaration(),
            ocr_context=OCRQualityContext(is_ocr_input=False, data_source="product_dataset"),
        )
        self.assertIsNotNone(res_veg_rusk.preference_finding)
        self.assertEqual(res_veg_rusk.preference_finding.status, DIET_NO_CONFLICT)
        self.assertEqual(nutriscan_app._compute_direct_consumption_decision(res_veg_rusk)[0], "YES")

    def test_distilbert_threshold_preserved_at_050(self) -> None:
        self.assertEqual(DEFAULT_THRESHOLD, 0.5)

    def test_apptest_product_switching_profile_edits_and_user_isolation(self) -> None:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            db_file = Path(tmp) / "profile_decisions.db"
            prev_db = os.environ.get("NUTRISCAN_DB_URL")
            os.environ["NUTRISCAN_DB_URL"] = f"sqlite:///{db_file.as_posix()}"
            try:
                st.cache_data.clear()
                st.cache_resource.clear()
                _, sf = init_db(f"sqlite:///{db_file.as_posix()}")

                # User A: Almond + Lactose-Free (NO Vegetarian preference!)
                ua = register_user(sf, "Alice", "alice@example.com", "StrongPass1!")
                upsert_user_profile(sf, ua.user_id, None, "None / General", "Balanced nutrition")
                add_user_allergy(sf, ua.user_id, "Almond", "Moderate")
                add_user_restriction(sf, ua.user_id, "Lactose-Free")

                # User B: No allergies or restrictions
                ub = register_user(sf, "Bob", "bob@example.com", "StrongPass1!")
                upsert_user_profile(sf, ub.user_id, None, "None / General", "")

                with (
                    patch("app.load_model_artifacts", return_value=object()),
                    patch("predictor.load_model_artifacts", return_value=object()),
                    patch("app.predict_additives", side_effect=lambda t, _a: _stub_prediction(t)),
                    patch("predictor.predict_additives", side_effect=lambda t, _a: _stub_prediction(t)),
                ):
                    at = AppTest.from_file("app.py", default_timeout=25)
                    at.run()
                    at.text_input[0].set_value("alice@example.com")
                    at.text_input[1].set_value("StrongPass1!")
                    [b for b in at.button if "Sign In" in b.label][0].click().run()

                    at.sidebar.radio[0].set_value("Analyze Food Label").run()
                    at.radio(key="input_mode").set_value("Manual Text Input").run()

                    # Analyze Good Day (has Almond + Milk Solids) -> NO, no Vegetarian warning!
                    at.text_area(key="ingredient_input").set_value(
                        "Refined Wheat Flour (Maida), Sugar, Almonds (5%), Milk Solids, Emulsifier (E322)."
                    )
                    at.button(key="manual_analyze_btn").click().run()
                    md1 = " ".join(str(m.value) for m in at.markdown)
                    self.assertIn("FINAL DECISION: NO", md1)
                    self.assertNotIn("Vegetarian", md1)

                    # Switch product in Manual Text to Marie Gold style (wheat flour, sugar, palm oil, no almond, no milk)
                    # Wait: manual text has no allergen_declaration -> Almond UNABLE TO VERIFY, Lactose-Free NO CONFLICT DETECTED!
                    at.text_area(key="ingredient_input").set_value(
                        "Refined Wheat Flour, Sugar, Palm Oil, Salt."
                    )
                    at.button(key="manual_analyze_btn").click().run()
                    md2 = " ".join(str(m.value) for m in at.markdown)
                    self.assertIn("Lactose-Free — NO CONFLICT DETECTED", md2)
                    self.assertIn("Almond Allergy (Moderate) — UNABLE TO VERIFY", md2)
                    self.assertNotIn("FINAL DECISION: NO", md2)

                    # Remove Alice's Almond allergy on Profile page -> return to Analyze Food Label
                    # Cached prediction on same text must auto-reassess with fresh profile -> YES!
                    at.sidebar.radio[0].set_value("Profile, Allergies & Restrictions").run()
                    alice_allergies = list_user_allergies(sf, ua.user_id)
                    at.button(key=f"del_allergy_{alice_allergies[0].allergy_id}").click().run()
                    at.sidebar.radio[0].set_value("Analyze Food Label").run()
                    md3 = " ".join(str(m.value) for m in at.markdown)
                    self.assertIn("FINAL DECISION: YES", md3)
                    self.assertNotIn("Almond", md3)

                    # Logout Alice -> Login Bob -> clean isolated state
                    at.button(key="sidebar_logout_btn").click().run()
                    at.text_input[0].set_value("bob@example.com")
                    at.text_input[1].set_value("StrongPass1!")
                    [b for b in at.button if "Sign In" in b.label][0].click().run()
                    self.assertIsNone(at.session_state["last_assessment"])
                    self.assertIsNone(at.session_state["last_prediction"])
            finally:
                if prev_db is None:
                    os.environ.pop("NUTRISCAN_DB_URL", None)
                else:
                    os.environ["NUTRISCAN_DB_URL"] = prev_db


if __name__ == "__main__":
    unittest.main()
