"""Regression tests for additive classification preprocessing, calibration, and ingredient verification."""

from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import streamlit as st
from streamlit.testing.v1 import AppTest

from additive_verifier import verify_prediction_against_ingredients
from authentication import register_user
from database import init_db
from predictor import (
    ADDITIVE_CATEGORIES,
    CALIBRATED_CATEGORY_THRESHOLDS,
    CATEGORY_DISPLAY_NAMES,
    DEFAULT_THRESHOLD,
    CategoryScore,
    PredictionResult,
    clean_ingredient_text,
)
import app as nutriscan_app


def _make_prediction(
    text: str,
    scores_map: dict[str, float],
    use_calibrated: bool = True,
) -> PredictionResult:
    score_objs = []
    for key in ADDITIVE_CATEGORIES:
        conf = float(scores_map.get(key, 0.04))
        thr = (
            CALIBRATED_CATEGORY_THRESHOLDS[key]
            if use_calibrated
            else DEFAULT_THRESHOLD
        )
        score_objs.append(
            CategoryScore(
                key=key,
                display_name=CATEGORY_DISPLAY_NAMES[key],
                confidence=conf,
                predicted=conf >= thr,
            )
        )
    predicted = tuple(
        sorted((s for s in score_objs if s.predicted), key=lambda x: x.confidence, reverse=True)
    )
    return PredictionResult(
        input_text=clean_ingredient_text(text),
        threshold=DEFAULT_THRESHOLD,
        scores=tuple(score_objs),
        predicted_categories=predicted,
        device="cpu",
    )


class TestAdditiveVerificationAndCalibration(unittest.TestCase):
    """Covers Good Day validation, 14-category verification, HTML cleaning, and UI distinction."""

    GOOD_DAY_INGREDIENTS = (
        "Refined Wheat Flour (Maida), Sugar, Edible Vegetable Oil (Palm Oil), "
        "Cashew Nuts (5%), Almonds (5%), Invert Sugar Syrup, "
        "Leavening Agents (Ammonium Bicarbonate, Sodium Bicarbonate), "
        "Salt, Milk Solids, Emulsifier (E322), "
        "Artificial & Natural Flavouring Substances (Vanilla)"
    )

    def test_clean_ingredient_text_decodes_html_entities(self) -> None:
        raw = "Potato (83%), Edible Vegetable Oil&quot;.   *Seasoning (Salt, Sugar)"
        cleaned = clean_ingredient_text(raw)
        self.assertEqual(
            cleaned,
            'Potato (83%), Edible Vegetable Oil". *Seasoning (Salt, Sugar)',
        )

    def test_calibrated_thresholds_cover_exact_14_categories(self) -> None:
        self.assertEqual(tuple(CALIBRATED_CATEGORY_THRESHOLDS.keys()), ADDITIVE_CATEGORIES)
        for key, thr in CALIBRATED_CATEGORY_THRESHOLDS.items():
            self.assertGreaterEqual(thr, 0.50, key)
            self.assertLessEqual(thr, 0.90, key)

    def test_good_day_distinguishes_supported_vs_unverified_acidity_regulator(self) -> None:
        pred = _make_prediction(
            self.GOOD_DAY_INGREDIENTS,
            {
                "raising_agent": 0.9723,
                "emulsifier": 0.9163,
                "acidity_regulator": 0.9076,
            },
        )
        summary = verify_prediction_against_ingredients(self.GOOD_DAY_INGREDIENTS, pred)

        supported_keys = [item.key for item in summary.supported_predictions]
        unverified_keys = [item.key for item in summary.unverified_predictions]

        self.assertEqual(supported_keys, ["raising_agent", "emulsifier"])
        self.assertEqual(unverified_keys, ["acidity_regulator"])

        raising_ev = summary.by_key["raising_agent"]
        self.assertIn("ammonium bicarbonate", [t.lower() for t in raising_ev.evidence_terms])
        self.assertIn("sodium bicarbonate", [t.lower() for t in raising_ev.evidence_terms])

        emuls_ev = summary.by_key["emulsifier"]
        self.assertIn("E322", emuls_ev.evidence_terms)

        acid_ev = summary.by_key["acidity_regulator"]
        self.assertFalse(acid_ev.ingredient_supported)
        self.assertEqual(acid_ev.status, "Unverified")
        self.assertIn("Raising/Leavening Agent", acid_ev.explanation)
        self.assertIn("Codex acidity-regulator", acid_ev.explanation)

    def test_all_14_categories_supported_by_explicit_names_and_codes(self) -> None:
        all_14_text = (
            "Citric acid (330), silicon dioxide (551), tbhq (319), colour (160c), "
            "soy lecithin (E322), disodium inosinate (631), pectin (E440), "
            "glycerol (E422), potassium sorbate (E202), sodium bicarbonate (500(ii)), "
            "xanthan gum (E415), sucralose (E955), modified food starch (INS 1422), "
            "calcium chloride (E509)."
        )
        pred = _make_prediction(all_14_text, {k: 0.95 for k in ADDITIVE_CATEGORIES})
        summary = verify_prediction_against_ingredients(all_14_text, pred)
        self.assertEqual(len(summary.supported_predictions), 14)
        self.assertEqual(len(summary.unverified_predictions), 0)

    def test_numeric_weights_never_false_match_ins_codes(self) -> None:
        text = "Wheat flour (500 g), purified water (330 ml), salt (10 g), cane sugar (100%)."
        pred = _make_prediction(
            text,
            {"raising_agent": 0.85, "acidity_regulator": 0.80, "sweetener": 0.80},
        )
        summary = verify_prediction_against_ingredients(text, pred)
        self.assertEqual(len(summary.supported_predictions), 0)
        self.assertEqual(len(summary.unverified_predictions), 3)

    def test_lazy_import_preserved_after_verifier_integration(self) -> None:
        # Ensure additive_verifier imports cleanly and does not break lazy loading in app.py
        self.assertTrue(callable(nutriscan_app.verify_prediction_against_ingredients))
        import subprocess

        proc = subprocess.run(
            [
                sys.executable,
                "-c",
                "import sys, app; assert 'torch' not in sys.modules; assert 'transformers' not in sys.modules",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)

    def test_apptest_ui_separates_supported_and_unverified_predictions_on_good_day(self) -> None:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            db_file = Path(tmp) / "good_day_ui.db"
            prev_db = os.environ.get("NUTRISCAN_DB_URL")
            os.environ["NUTRISCAN_DB_URL"] = f"sqlite:///{db_file.as_posix()}"
            try:
                st.cache_data.clear()
                st.cache_resource.clear()
                _, sf = init_db(f"sqlite:///{db_file.as_posix()}")
                register_user(sf, "AuditUser", "audit@example.com", "StrongPass1!")

                gd_pred = _make_prediction(
                    self.GOOD_DAY_INGREDIENTS,
                    {
                        "raising_agent": 0.9723,
                        "emulsifier": 0.9163,
                        "acidity_regulator": 0.9076,
                    },
                )
                with (
                    patch("app.load_model_artifacts", return_value=object()),
                    patch("predictor.load_model_artifacts", return_value=object()),
                    patch("app.predict_additives", return_value=gd_pred),
                    patch("predictor.predict_additives", return_value=gd_pred),
                ):
                    at = AppTest.from_file("app.py", default_timeout=25)
                    at.run()
                    at.text_input[0].set_value("audit@example.com")
                    at.text_input[1].set_value("StrongPass1!")
                    [b for b in at.button if "Sign In" in b.label][0].click().run()

                    at.sidebar.radio[0].set_value("Analyze Food Label").run()
                    at.radio(key="input_mode").set_value("Manual Text Input").run()
                    at.text_area(key="ingredient_input").set_value(self.GOOD_DAY_INGREDIENTS)
                    at.button(key="manual_analyze_btn").click().run()

                    all_md = " ".join(str(m.value) for m in at.markdown)
                    self.assertIn("Ingredient-Supported Categories", all_md)
                    self.assertIn("Predicted Categories That Could Not Be Verified", all_md)
                    self.assertIn("Raising Agent — 97.2% (Supported)", all_md)
                    self.assertIn("Emulsifier — 91.6% (Supported)", all_md)
                    self.assertIn("Acidity Regulator — 90.8% (Unverified)", all_md)
            finally:
                if prev_db is None:
                    os.environ.pop("NUTRISCAN_DB_URL", None)
                else:
                    os.environ["NUTRISCAN_DB_URL"] = prev_db


if __name__ == "__main__":
    unittest.main()
