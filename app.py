"""Streamlit web application for NutriScan multi-user food additive analysis."""

from __future__ import annotations

from datetime import date, datetime, timezone
import hashlib
from html import escape as _html_escape
import inspect
import io
import json
import re
import time
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any
from urllib.request import Request, urlopen

import altair as alt
import pandas as pd
from PIL import Image
from sqlalchemy.orm import Session, sessionmaker
import streamlit as st

from additive_verifier import verify_prediction_against_ingredients
from assessment import (
    ALLERGY_CONFLICT,
    ALLERGY_NO_MATCH,
    ALLERGY_UNABLE,
    DIET_CONFLICT,
    DIET_NO_CONFLICT,
    DIET_UNABLE,
    DIET_VERIFY,
    EVIDENCE_CONTAINS,
    EVIDENCE_INGREDIENT,
    EVIDENCE_MAY_CONTAIN,
    EVIDENCE_UNAVAILABLE,
    GOAL_EVALUATED,
    GOAL_NOT_CONFIGURED,
    GOAL_UNAVAILABLE,
    NutritionFacts,
    OCRQualityContext,
    PersonalizedAssessmentResult,
    SUITABILITY_CAUTION,
    SUITABILITY_CONFLICT,
    SUITABILITY_INSUFFICIENT,
    SUITABILITY_SUITABLE,
    assess_food_product,
)
from nutrition_extractor import (
    DEFAULT_NUTRIENT_UNITS,
    NUTRIENT_DISPLAY_LABELS,
    NUTRIENT_FIELD_ORDER,
    NutritionExtractionResult,
    extract_nutrition_from_ocr,
)
from authentication import (
    AuthenticationError,
    DuplicateEmailError,
    InvalidCredentialsError,
    authenticate_user,
    get_session_user,
    login_session,
    logout_session,
    register_user,
)
from consumption_recommender import (
    ConsumptionRecommendation,
    DECISION_AVOID_CONFLICT,
    DECISION_INSUFFICIENT,
    DECISION_PORTION_CAUTION,
    DECISION_SUITABLE,
    recommend_consumption,
)
from database import (
    ALLOWED_ALLERGY_SEVERITIES,
    UserRecord,
    add_user_allergy,
    add_user_restriction,
    delete_user_allergy,
    delete_user_restriction,
    get_user_profile,
    init_db,
    list_user_allergies,
    list_user_analysis_history,
    list_user_restrictions,
    save_analysis_history,
    update_analysis_history,
    update_user_allergy,
    update_user_restriction,
    upsert_user_profile,
)
from ocr_processor import (
    ImageValidationError,
    MISSING_INGREDIENTS_WARNING,
    OCRExtractionError,
    OCRLoadError,
    OCRResult,
    extract_text_from_image,
    load_ocr_engine,
)
if TYPE_CHECKING:
    from predictor import ModelArtifacts, PredictionResult

MODEL_REPO_ID: str = "NethraRathinam/nutriscan-distilbert"
TOKENIZER_NAME: str = "distilbert-base-uncased"
MAX_SEQUENCE_LENGTH: int = 256
DEFAULT_THRESHOLD: float = 0.5
CALIBRATED_CATEGORY_THRESHOLDS: dict[str, float] = {
    "acidity_regulator": 0.70,
    "anti_caking_agent": 0.85,
    "antioxidant": 0.55,
    "colour": 0.65,
    "emulsifier": 0.50,
    "flavour_enhancer": 0.85,
    "gelling_agent": 0.75,
    "humectant": 0.75,
    "preservative": 0.55,
    "raising_agent": 0.80,
    "stabilizer": 0.55,
    "sweetener": 0.75,
    "thickener": 0.65,
    "firming_agent": 0.70,
}
ADDITIVE_CATEGORIES: tuple[str, ...] = (
    "acidity_regulator",
    "anti_caking_agent",
    "antioxidant",
    "colour",
    "emulsifier",
    "flavour_enhancer",
    "gelling_agent",
    "humectant",
    "preservative",
    "raising_agent",
    "stabilizer",
    "sweetener",
    "thickener",
    "firming_agent",
)


def format_category_name(label_key: str) -> str:
    """Format snake_case additive key cleanly without importing ML dependencies."""
    return label_key.replace("_", " ").title()


def load_model_artifacts() -> Any:
    """Lazily import predictor (torch/transformers) only when inference artifacts are needed."""
    from predictor import load_model_artifacts as _impl

    return _impl()


def predict_additives(ingredient_text: str, artifacts: Any) -> Any:
    """Lazily invoke predictor.predict_additives on confirmed ingredient text."""
    from predictor import predict_additives as _impl

    return _impl(ingredient_text, artifacts)
from product_lookup import (
    DATASET_SOURCE_LABEL,
    DATASET_SOURCE_NAME,
    DatasetLoadError,
    ProductLookupResult,
    ProductMatch,
    ProductRecord,
    load_product_dataset,
    lookup_products,
    validate_ingredient_text,
)

SAMPLE_INGREDIENTS: dict[str, str] = {
    "Carbonated Beverage": (
        "Carbonated water, high fructose corn syrup, caramel colour, "
        "phosphoric acid, sodium benzoate, potassium sorbate, natural flavours, "
        "caffeine, acesulfame potassium, sucralose."
    ),
    "Packaged Bakery Item": (
        "Enriched wheat flour, sugar, vegetable oil, sodium bicarbonate, "
        "monocalcium phosphate, mono- and diglycerides, soy lecithin, "
        "xanthan gum, calcium propionate, sorbic acid, ascorbic acid."
    ),
    "Plain Whole Food": (
        "Organic rolled oats, roasted almonds, dried cranberries, honey."
    ),
}

TEST_METRICS: dict[str, str] = {
    "Macro F1": "83.07%",
    "Micro F1": "86.42%",
    "Precision": "80.48%",
    "Recall": "93.30%",
}

DIETARY_PREFERENCES: tuple[str, ...] = (
    "None / General",
    "Vegetarian",
    "Vegan",
    "Pescatarian",
    "Gluten-Free",
    "Ketogenic",
    "Halal",
    "Kosher",
    "Low-Sodium",
    "Other",
)

INPUT_MODE_SEARCH = "Search Product by Name / Brand"
INPUT_MODE_IMAGE = "Upload Food Label Image (OCR)"
INPUT_MODE_MANUAL = "Manual Text Input"

NAV_DASHBOARD = "Personal Dashboard"
NAV_ANALYZER = "Analyze Food Label"
NAV_HISTORY = "Analysis History"
NAV_PROFILE = "Profile, Allergies & Restrictions"

PAGE_CSS = """
<style>
    .block-container {
        padding-top: 1.4rem;
        padding-bottom: 2.2rem;
        max-width: 1180px;
    }
    .nutriscan-hero {
        background: linear-gradient(135deg, #0d2b2b 0%, #10383a 60%, #154540 100%);
        border-radius: 12px;
        padding: 1.05rem 1.4rem;
        color: #f1f5f9;
        margin-bottom: 1.0rem;
        border: 1px solid rgba(148, 163, 184, 0.16);
    }
    .nutriscan-badge {
        display: inline-block;
        background: rgba(34, 197, 94, 0.14);
        color: #86efac;
        font-size: 0.72rem;
        font-weight: 600;
        letter-spacing: 0.05em;
        text-transform: uppercase;
        padding: 0.18rem 0.55rem;
        border-radius: 999px;
        margin-bottom: 0.35rem;
    }
    .nutriscan-hero h1 {
        margin: 0;
        font-size: 1.6rem;
        font-weight: 700;
        color: #f8fafc;
        line-height: 1.2;
    }
    .nutriscan-hero p {
        margin: 0.3rem 0 0 0;
        font-size: 0.9rem;
        color: #cbd5e1;
        line-height: 1.4;
    }
    .category-card {
        background: #131d27;
        border: 1px solid rgba(34, 197, 94, 0.28);
        border-left: 4px solid #22c55e;
        border-radius: 8px;
        padding: 0.65rem 0.9rem;
        margin-bottom: 0.5rem;
    }
    .category-card-title {
        font-size: 0.94rem;
        font-weight: 600;
        color: #f1f5f9;
        margin: 0;
    }
    .category-card-meta {
        font-size: 0.8rem;
        color: #94a3b8;
        margin-top: 0.15rem;
    }
    .user-pill {
        background: #15212c;
        border: 1px solid rgba(148, 163, 184, 0.2);
        border-radius: 8px;
        padding: 0.65rem 0.85rem;
        margin-bottom: 0.6rem;
        color: #f1f5f9;
    }
    .ns-status-row {
        border-radius: 8px;
        padding: 0.62rem 0.85rem;
        margin-bottom: 0.45rem;
        font-size: 0.9rem;
        line-height: 1.45;
        color: #e2e8f0;
    }
    .ns-tone-green {
        background: rgba(34, 197, 94, 0.10);
        border-left: 4px solid #22c55e;
    }
    .ns-tone-amber {
        background: rgba(245, 158, 11, 0.11);
        border-left: 4px solid #f59e0b;
    }
    .ns-tone-red {
        background: rgba(239, 68, 68, 0.12);
        border-left: 4px solid #ef4444;
    }
    .ns-tone-blue {
        background: rgba(59, 130, 246, 0.11);
        border-left: 4px solid #3b82f6;
    }
    .ns-tone-neutral {
        background: rgba(148, 163, 184, 0.10);
        border-left: 4px solid #64748b;
    }
    .ns-status-tag {
        font-weight: 700;
        margin-right: 0.35rem;
    }
    .ns-tone-green .ns-status-tag { color: #4ade80; }
    .ns-tone-amber .ns-status-tag { color: #fbbf24; }
    .ns-tone-red .ns-status-tag { color: #f87171; }
    .ns-tone-blue .ns-status-tag { color: #60a5fa; }
    .ns-tone-neutral .ns-status-tag { color: #cbd5e1; }
    .disclaimer-box {
        background: #131b24;
        border: 1px solid rgba(148, 163, 184, 0.2);
        border-radius: 8px;
        padding: 0.7rem 0.85rem;
        font-size: 0.82rem;
        color: #cbd5e1;
        margin-top: 0.6rem;
    }
    .ns-final-decision {
        border-radius: 10px;
        padding: 0.95rem 1.15rem;
        margin: 0.85rem 0 0.75rem 0;
        color: #f8fafc;
    }
    .ns-final-decision-kicker {
        font-size: 0.76rem;
        font-weight: 700;
        letter-spacing: 0.06em;
        text-transform: uppercase;
        color: #cbd5e1;
        margin-bottom: 0.25rem;
    }
    .ns-final-decision-title {
        font-size: 1.14rem;
        font-weight: 700;
        line-height: 1.35;
        margin-bottom: 0.25rem;
    }
    .ns-final-decision-sub {
        font-size: 0.92rem;
        color: #e2e8f0;
        line-height: 1.45;
    }
</style>
"""


def _render_status_row(tone: str, label: str, message: str) -> None:
    """Render a compact dark-theme status strip with accessible text (never color alone)."""
    tone_cls = {
        "green": "ns-tone-green",
        "amber": "ns-tone-amber",
        "red": "ns-tone-red",
        "blue": "ns-tone-blue",
        "neutral": "ns-tone-neutral",
    }.get(tone, "ns-tone-neutral")
    safe_label = _html_escape(label)
    safe_msg = _html_escape(message)
    st.markdown(
        f'<div class="ns-status-row {tone_cls}">'
        f'<span class="ns-status-tag">{safe_label}:</span> {safe_msg}'
        f"</div>",
        unsafe_allow_html=True,
    )


@st.cache_resource(show_spinner="Connecting to NutriScan database...")
def get_cached_session_factory() -> sessionmaker[Session]:
    """Initialize SQLite + SQLAlchemy once and return a cached session factory."""
    _, session_factory = init_db()
    return session_factory


@st.cache_resource(show_spinner="Loading NutriScan DistilBERT model from Hugging Face...")
def get_cached_model() -> ModelArtifacts:
    """Load and cache the Hugging Face model and tokenizer across Streamlit reruns."""
    return load_model_artifacts()


@st.cache_resource(show_spinner="Initializing PaddleOCR engine...")
def get_cached_ocr_engine() -> Any:
    """Load and cache the PaddleOCR engine across Streamlit reruns."""
    return load_ocr_engine(lang="en")


@st.cache_resource(show_spinner="Loading Open Food Facts India product dataset...")
def get_cached_product_dataset() -> pd.DataFrame:
    """Load and cache the Open Food Facts India product dataset across reruns."""
    return load_product_dataset()


@st.cache_data(ttl=3600, max_entries=64, show_spinner=False)
def _fetch_valid_product_image_bytes(image_url: str) -> bytes | None:
    """Fetch and validate remote product image bytes; return None instead of broken <img>."""
    cleaned = (image_url or "").strip()
    if not cleaned.lower().startswith(("http://", "https://")):
        return None
    try:
        req = Request(cleaned, headers={"User-Agent": "NutriScan/1.0"})
        with urlopen(req, timeout=2.5) as resp:
            if getattr(resp, "status", 200) >= 400:
                return None
            raw = resp.read(2 * 1024 * 1024)
        if not raw:
            return None
        with Image.open(io.BytesIO(raw)) as img:
            img.verify()
        return raw
    except Exception:
        return None


@st.cache_data(show_spinner=False, max_entries=32)
def run_cached_ocr_pipeline(
    image_hash: str,
    _image_bytes: bytes,
    filename: str,
) -> tuple[OCRResult, NutritionExtractionResult]:
    """Run and cache OCR + Nutrition Facts extraction keyed by image SHA-256 hash."""
    ocr_engine = get_cached_ocr_engine()
    ocr_result = extract_text_from_image(
        image_bytes=_image_bytes,
        ocr_engine=ocr_engine,
        filename=filename,
    )
    nutrition_res = extract_nutrition_from_ocr(ocr_result)
    return ocr_result, nutrition_res


def build_scores_dataframe(result: PredictionResult) -> pd.DataFrame:
    """Build a sorted DataFrame of all 14 category scores for charts and tables."""
    rows = [
        {
            "Category": score.display_name,
            "Label Key": score.key,
            "Confidence": score.confidence,
            "Confidence (%)": round(score.confidence * 100, 2),
            "Score Label": f"{score.confidence * 100:.1f}%",
            "Threshold": float(result.threshold),
            "Status": "Predicted" if score.predicted else "Below Threshold",
            "Predicted": score.predicted,
        }
        for score in result.scores
    ]
    df = pd.DataFrame(rows)
    return df.sort_values(by="Confidence", ascending=False).reset_index(drop=True)


def render_confidence_chart(df: pd.DataFrame, threshold: float) -> alt.LayerChart:
    """Create a spacious, readable 14-category horizontal bar chart sorted descending."""
    ordered_categories = df["Category"].tolist()
    if "Score Label" not in df.columns:
        df = df.copy()
        df["Score Label"] = df["Confidence"].map(lambda val: f"{float(val) * 100:.1f}%")

    bars = (
        alt.Chart(df)
        .mark_bar(cornerRadiusTopRight=5, cornerRadiusBottomRight=5, size=18)
        .encode(
            x=alt.X(
                "Confidence:Q",
                scale=alt.Scale(domain=[0, 1.15]),
                axis=alt.Axis(
                    values=[0.0, 0.25, 0.50, 0.75, 1.0],
                    format=".0%",
                    title="Prediction Score (%)",
                    labelFontSize=11,
                    titleFontSize=12,
                    gridOpacity=0.25,
                ),
            ),
            y=alt.Y(
                "Category:N",
                sort=ordered_categories,
                scale=alt.Scale(paddingInner=0.35),
                axis=alt.Axis(
                    title=None,
                    labelLimit=240,
                    labelFontSize=12,
                    labelPadding=8,
                ),
            ),
            color=alt.Color(
                "Status:N",
                scale=alt.Scale(
                    domain=["Predicted", "Below Threshold"],
                    range=["#22c55e", "#475569"],
                ),
                legend=None,
            ),
            tooltip=[
                alt.Tooltip("Category:N", title="Category"),
                alt.Tooltip("Label Key:N", title="Model Label"),
                alt.Tooltip("Confidence (%):Q", title="Prediction Score (%)", format=".2f"),
                alt.Tooltip("Status:N", title="Classification"),
            ],
        )
    )

    value_labels = (
        alt.Chart(df)
        .mark_text(
            align="left",
            baseline="middle",
            dx=6,
            fontSize=11.5,
            color="#e2e8f0",
        )
        .encode(
            x=alt.X("Confidence:Q"),
            y=alt.Y("Category:N", sort=ordered_categories),
            text=alt.Text("Score Label:N"),
        )
    )

    threshold_rule = (
        alt.Chart(pd.DataFrame({"threshold": [threshold]}))
        .mark_rule(color="#ef4444", strokeDash=[5, 4], strokeWidth=2)
        .encode(x="threshold:Q")
    )

    threshold_label = (
        alt.Chart(pd.DataFrame({"threshold": [threshold], "label": ["50% Threshold"]}))
        .mark_text(
            align="left",
            dx=5,
            dy=-6,
            fontSize=11,
            fontWeight="bold",
            color="#f87171",
        )
        .encode(
            x="threshold:Q",
            y=alt.value(8),
            text="label:N",
        )
    )

    return (bars + value_labels + threshold_rule + threshold_label).properties(
        height=460,
        padding={"left": 6, "right": 20, "top": 14, "bottom": 6},
    )


def _navigate_to(target_page: str) -> None:
    """Safely update active navigation target via Streamlit button callback."""
    st.session_state["active_nav"] = target_page


def _logout_callback() -> None:
    """Safely terminate user session via Streamlit callback before widget render."""
    logout_session(st.session_state)


def render_sidebar(current_user: UserRecord | None) -> None:
    """Render account navigation (when authenticated), model profile, and scope notes."""
    with st.sidebar:
        if current_user is not None:
            st.markdown(
                f"""
                <div class="user-pill">
                    <strong>{current_user.name}</strong><br/>
                    <span style="font-size: 0.84rem; opacity: 0.85;">{current_user.email}</span>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.radio(
                "Navigation",
                options=[NAV_DASHBOARD, NAV_ANALYZER, NAV_HISTORY, NAV_PROFILE],
                key="active_nav",
            )
            st.button(
                "Logout",
                use_container_width=True,
                key="sidebar_logout_btn",
                on_click=_logout_callback,
            )
            st.divider()
        else:
            st.info("Sign in or create an account to access your personal NutriScan dashboard.")
            st.divider()

        with st.expander("Model Profile & Metrics", expanded=False):
            st.markdown(
                f"""
                - **Repository:** `{MODEL_REPO_ID}`
                - **Tokenizer:** `{TOKENIZER_NAME}`
                - **Max Sequence Length:** `{MAX_SEQUENCE_LENGTH}`
                - **Activation:** `Sigmoid`
                - **Prediction Threshold:** `{DEFAULT_THRESHOLD:.2f}`
                - **Categories:** `{len(ADDITIVE_CATEGORIES)}`
                - **OCR Engine:** `PaddleOCR (en)`
                """
            )
            col_a, col_b = st.columns(2)
            col_a.metric("Macro F1", TEST_METRICS["Macro F1"])
            col_b.metric("Micro F1", TEST_METRICS["Micro F1"])
            col_a.metric("Precision", TEST_METRICS["Precision"])
            col_b.metric("Recall", TEST_METRICS["Recall"])

        with st.expander("Supported Additive Categories (14)", expanded=False):
            for idx, key in enumerate(ADDITIVE_CATEGORIES, start=1):
                st.markdown(f"{idx}. **{format_category_name(key)}** (`{key}`)")

        st.markdown(
            """
            <div class="disclaimer-box">
                <strong>Scope Notice:</strong> NutriScan identifies the
                <em>technological functional roles</em> of food additives from
                ingredient text. Predicted categories do <strong>not</strong>
                indicate whether an additive or product is harmful or safe.
            </div>
            """,
            unsafe_allow_html=True,
        )


def render_results(result: PredictionResult) -> None:
    """Display model-predicted vs ingredient-supported additive categories and confidence chart."""
    df = build_scores_dataframe(result)
    verification = verify_prediction_against_ingredients(result.input_text, result)
    highest_score = float(df["Confidence"].max()) if not df.empty else 0.0

    st.subheader("A. AI Additive Functional Category Classification")
    st.caption(
        "Model confidence scores reflect statistical predictions from training data — "
        "not confirmation that an additive is present or safe."
    )

    kpi1, kpi2, kpi3, kpi4 = st.columns(4)
    kpi1.metric(
        "Model-Predicted",
        f"{len(result.predicted_categories)} / {len(ADDITIVE_CATEGORIES)}",
    )
    kpi2.metric("Ingredient-Supported", str(len(verification.supported_predictions)))
    kpi3.metric("Could Not Be Verified", str(len(verification.unverified_predictions)))
    kpi4.metric("Highest Model Score", f"{highest_score * 100:.1f}%")

    if verification.supported_predictions:
        st.markdown("##### Ingredient-Supported Categories")
        for item in verification.supported_predictions:
            _render_status_row(
                "green",
                f"{item.display_name} — {item.confidence * 100:.1f}% (Supported)",
                item.explanation,
            )

    if verification.unverified_predictions:
        st.markdown("##### Predicted Categories That Could Not Be Verified")
        for item in verification.unverified_predictions:
            _render_status_row(
                "amber",
                f"{item.display_name} — {item.confidence * 100:.1f}% (Unverified)",
                item.explanation,
            )

    if not verification.supported_predictions and not verification.unverified_predictions:
        _render_status_row(
            "blue",
            "No Categories >= 0.50",
            f"No additive functional category crossed the {result.threshold:.2f} confidence threshold.",
        )

    if verification.unpredicted_supported:
        notes = "; ".join(
            f"{item.display_name} ({', '.join(item.evidence_terms)})"
            for item in verification.unpredicted_supported
        )
        _render_status_row(
            "blue",
            "Additional Ingredient Evidence Below Model Cutoff",
            notes,
        )

    st.altair_chart(render_confidence_chart(df, result.threshold), use_container_width=True)

    with st.expander("Complete 14-Category Score Breakdown", expanded=False):
        display_df = df[
            ["Category", "Label Key", "Confidence (%)", "Threshold", "Status"]
        ].copy()
        display_df["Ingredient Evidence"] = display_df["Label Key"].map(
            lambda k: (
                ", ".join(verification.by_key[k].evidence_terms)
                if k in verification.by_key and verification.by_key[k].evidence_terms
                else "Not identified in text"
            )
        )
        display_df["Confidence (%)"] = display_df["Confidence (%)"].map(
            lambda value: f"{value:.2f}%"
        )
        display_df["Threshold"] = display_df["Threshold"].map(
            lambda value: f"{float(value):.2f}"
        )
        st.dataframe(display_df, use_container_width=True, hide_index=True)


def _compute_history_signature(
    *,
    user_id: int,
    product_name: str,
    input_type: str,
    ingredient_text: str,
    allergen_decl: str,
    nutrition_facts: NutritionFacts | None,
) -> str:
    """Return a deterministic content signature to prevent duplicate history entries."""
    sig_raw = json.dumps(
        {
            "user_id": user_id,
            "product_name": product_name.strip(),
            "input_type": input_type,
            "ingredients": ingredient_text,
            "allergen_decl": allergen_decl.strip(),
            "nutrition": nutrition_facts.to_dict() if nutrition_facts is not None else None,
        },
        sort_keys=True,
    )
    return hashlib.sha256(sig_raw.encode("utf-8")).hexdigest()


def _serialize_analysis_record(
    result: PredictionResult,
    assessment: PersonalizedAssessmentResult,
    nutrition_facts: NutritionFacts | None = None,
    *,
    recommendation: ConsumptionRecommendation | None = None,
    product_name: str = "",
    input_type: str = "manual_text",
    original_extracted_ingredients: str = "",
    allergen_declaration: str = "",
    extracted_nutrition_facts: NutritionFacts | None = None,
    product_metadata: dict[str, Any] | None = None,
) -> str:
    """Serialize complete analysis snapshot for user-scoped analysis_history."""
    payload = {
        "product_name": product_name.strip(),
        "input_type": input_type,
        "product_metadata": product_metadata or {},
        "original_extracted_ingredients": original_extracted_ingredients or result.input_text,
        "confirmed_ingredients": result.input_text,
        "allergen_declaration": allergen_declaration.strip(),
        "threshold": result.threshold,
        "predicted_categories": [
            {
                "key": item.key,
                "display_name": item.display_name,
                "confidence": round(item.confidence, 6),
            }
            for item in result.predicted_categories
        ],
        "scores": {item.key: round(item.confidence, 6) for item in result.scores},
        "extracted_nutrition_facts": (
            extracted_nutrition_facts.to_dict()
            if extracted_nutrition_facts is not None
            else None
        ),
        "confirmed_nutrition_facts": (
            nutrition_facts.to_dict() if nutrition_facts is not None else None
        ),
        "nutrition_facts": (
            nutrition_facts.to_dict() if nutrition_facts is not None else None
        ),
        "personalized_assessment": assessment.to_dict(),
        "consumption_recommendation": (
            recommendation.to_dict() if recommendation is not None else None
        ),
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }
    return json.dumps(payload)


_BASIS_CODE_TO_LABEL: dict[str, str] = {
    "per_serving": "Per Serving",
    "per_100g": "Per 100g",
    "per_100ml": "Per 100ml",
    "unknown": "Unknown",
}
_BASIS_LABEL_TO_CODE: dict[str, str] = {v: k for k, v in _BASIS_CODE_TO_LABEL.items()}


def _format_nutrient_str(value: float | None) -> str:
    """Format numeric nutrient value cleanly without trailing unnecessary zeros."""
    if value is None:
        return ""
    if float(value).is_integer():
        return str(int(value))
    return f"{value:.2f}".rstrip("0").rstrip(".")


def _clear_nutrition_editor_state() -> None:
    """Reset nutrition extraction and editor fields without substituting zeros."""
    st.session_state["nutrition_extraction"] = None
    st.session_state["confirmed_nutrition_facts"] = None
    st.session_state["nut_value_basis"] = "Unknown"
    st.session_state["nut_serving_size"] = ""
    for key in NUTRIENT_FIELD_ORDER:
        st.session_state[f"nut_field_{key}"] = ""
        st.session_state[f"nut_unit_{key}"] = DEFAULT_NUTRIENT_UNITS[key]


def _populate_nutrition_editor_from_extraction(
    extraction: NutritionExtractionResult,
) -> None:
    """Populate editable Nutrition Facts fields from an OCR extraction result."""
    st.session_state["nutrition_extraction"] = extraction
    st.session_state["ocr_nutrition_extraction"] = extraction
    st.session_state["nut_value_basis"] = _BASIS_CODE_TO_LABEL.get(
        extraction.value_basis, "Unknown"
    )
    st.session_state["nut_serving_size"] = extraction.serving_size or ""

    for key in NUTRIENT_FIELD_ORDER:
        item = extraction.nutrients.get(key)
        if item is not None and item.value is not None:
            st.session_state[f"nut_field_{key}"] = _format_nutrient_str(item.value)
            st.session_state[f"nut_unit_{key}"] = item.unit or DEFAULT_NUTRIENT_UNITS[key]
        else:
            st.session_state[f"nut_field_{key}"] = ""
            st.session_state[f"nut_unit_{key}"] = DEFAULT_NUTRIENT_UNITS[key]

    initial_facts = extraction.to_nutrition_facts(confirmed=False)
    st.session_state["confirmed_nutrition_facts"] = (
        initial_facts if (initial_facts.has_any_values() or initial_facts.serving_size) else None
    )


_NUTRIENT_FACTS_ATTR: dict[str, str] = {
    "calories": "calories",
    "total_fat": "total_fat_g",
    "saturated_fat": "saturated_fat_g",
    "trans_fat": "trans_fat_g",
    "cholesterol": "cholesterol_mg",
    "sodium": "sodium_mg",
    "total_carbohydrates": "total_carbohydrates_g",
    "dietary_fiber": "fiber_g",
    "total_sugars": "total_sugar_g",
    "added_sugars": "added_sugar_g",
    "protein": "protein_g",
}


def _populate_nutrition_editor_from_facts(facts: NutritionFacts | None) -> None:
    """Populate editable Nutrition Facts fields from a structured NutritionFacts record."""
    if facts is None:
        _clear_nutrition_editor_state()
        return

    st.session_state["nutrition_extraction"] = None
    st.session_state["nut_value_basis"] = _BASIS_CODE_TO_LABEL.get(
        facts.value_basis, "Unknown"
    )
    st.session_state["nut_serving_size"] = facts.serving_size or ""

    for key in NUTRIENT_FIELD_ORDER:
        attr_name = _NUTRIENT_FACTS_ATTR[key]
        val = getattr(facts, attr_name, None)
        if val is not None:
            st.session_state[f"nut_field_{key}"] = _format_nutrient_str(val)
            st.session_state[f"nut_unit_{key}"] = (
                (facts.units or {}).get(key) or DEFAULT_NUTRIENT_UNITS[key]
            )
        else:
            st.session_state[f"nut_field_{key}"] = ""
            st.session_state[f"nut_unit_{key}"] = DEFAULT_NUTRIENT_UNITS[key]

    st.session_state["confirmed_nutrition_facts"] = (
        facts if (facts.has_any_values() or facts.serving_size) else None
    )


def _parse_nutrition_editor_inputs(
    confirmed: bool,
    data_source: str = "",
) -> tuple[NutritionFacts | None, list[str]]:
    """Parse structured Nutrition Facts editor inputs safely (never substituting zero)."""
    errors: list[str] = []
    parsed_values: dict[str, float | None] = {}
    units: dict[str, str] = {}

    for key in NUTRIENT_FIELD_ORDER:
        raw_val = str(st.session_state.get(f"nut_field_{key}", "")).strip()
        unit = str(
            st.session_state.get(f"nut_unit_{key}", DEFAULT_NUTRIENT_UNITS[key])
        ).strip()
        if not raw_val:
            parsed_values[key] = None
            continue
        try:
            num = float(raw_val)
            if num < 0:
                errors.append(f"{NUTRIENT_DISPLAY_LABELS[key]} cannot be negative.")
                parsed_values[key] = None
                continue
        except ValueError:
            errors.append(
                f"{NUTRIENT_DISPLAY_LABELS[key]} value '{raw_val}' is not a valid number."
            )
            parsed_values[key] = None
            continue

        # Normalize units into NutritionFacts canonical storage units while keeping display units.
        if key == "calories" and unit.lower() == "kj":
            parsed_values[key] = round(num / 4.184, 1)
        elif key in ("sodium", "cholesterol") and unit.lower() == "g":
            parsed_values[key] = round(num * 1000.0, 2)
        elif key not in ("calories", "sodium", "cholesterol") and unit.lower() == "mg":
            parsed_values[key] = round(num / 1000.0, 4)
        else:
            parsed_values[key] = num
        units[key] = unit

    serving_size = str(st.session_state.get("nut_serving_size", "")).strip() or None
    raw_basis = str(st.session_state.get("nut_value_basis", "Unknown"))
    value_basis = _BASIS_LABEL_TO_CODE.get(raw_basis, raw_basis if raw_basis in _BASIS_CODE_TO_LABEL else "unknown")

    facts = NutritionFacts(
        serving_size=serving_size,
        calories=parsed_values["calories"],
        total_fat_g=parsed_values["total_fat"],
        saturated_fat_g=parsed_values["saturated_fat"],
        trans_fat_g=parsed_values["trans_fat"],
        cholesterol_mg=parsed_values["cholesterol"],
        sodium_mg=parsed_values["sodium"],
        total_carbohydrates_g=parsed_values["total_carbohydrates"],
        fiber_g=parsed_values["dietary_fiber"],
        total_sugar_g=parsed_values["total_sugars"],
        added_sugar_g=parsed_values["added_sugars"],
        protein_g=parsed_values["protein"],
        value_basis=value_basis,
        units=units,
        is_confirmed=confirmed,
        data_source=data_source or (
            st.session_state.get("confirmed_nutrition_facts").data_source
            if st.session_state.get("confirmed_nutrition_facts") is not None
            else ""
        ),
    )

    if not facts.has_any_values() and not facts.serving_size:
        return (None, errors)
    return (facts, errors)


def _run_assessment_for_user(
    ingredient_text: str,
    prediction: PredictionResult,
    current_user: UserRecord,
    session_factory: sessionmaker[Session],
    input_type: str,
    nutrition_facts: NutritionFacts | None,
) -> PersonalizedAssessmentResult:
    """Invoke assessment.assess_food_product with current profile and nutrition data."""
    profile = get_user_profile(session_factory, current_user.user_id)
    allergies = list_user_allergies(session_factory, current_user.user_id)
    restrictions = list_user_restrictions(session_factory, current_user.user_id)

    ocr_res: OCRResult | None = (
        st.session_state.get("ocr_result") if input_type == "image_ocr" else None
    )
    selected_product: ProductRecord | None = (
        st.session_state.get("selected_dataset_product")
        if input_type == "product_dataset"
        else None
    )
    if ocr_res is not None:
        allergen_declaration = ocr_res.allergen_declaration
    elif selected_product is not None:
        allergen_declaration = selected_product.build_allergen_declaration()
    else:
        allergen_declaration = ""
    ocr_context = (
        OCRQualityContext(
            is_ocr_input=True,
            ingredients_section_found=ocr_res.ingredients_section_found,
            is_blurry=ocr_res.is_blurry,
            average_confidence=ocr_res.average_confidence,
            user_edited=(
                ingredient_text.strip() != ocr_res.extracted_ingredients.strip()
            ),
            data_source=input_type,
        )
        if ocr_res is not None
        else OCRQualityContext(
            is_ocr_input=(input_type == "image_ocr"),
            data_source=input_type,
        )
    )

    return assess_food_product(
        ingredient_text=prediction.input_text,
        prediction=prediction,
        profile=profile,
        allergies=allergies,
        restrictions=restrictions,
        allergen_declaration=allergen_declaration,
        ocr_context=ocr_context,
        nutrition_facts=nutrition_facts,
    )


def _build_product_metadata(
    input_type: str,
    selected_product: ProductRecord | None,
) -> dict[str, Any]:
    """Build structured provenance metadata for analysis history snapshots."""
    if input_type == "product_dataset" and selected_product is not None:
        return {
            "source_label": DATASET_SOURCE_LABEL,
            "code": selected_product.code,
            "brands": selected_product.brands,
            "quantity": selected_product.quantity,
            "serving_size": selected_product.serving_size or "",
        }
    if input_type == "image_ocr":
        return {"source_label": "Uploaded Label OCR (PaddleOCR)"}
    return {"source_label": "Manual Text Input"}


def render_nutrition_facts_editor(
    current_user: UserRecord,
    session_factory: sessionmaker[Session],
    input_type: str,
    product_name: str,
) -> None:
    """Render Stage 2B: editable Nutrition Facts with concise status and confirmation."""
    extraction: NutritionExtractionResult | None = st.session_state.get(
        "nutrition_extraction"
    )
    confirmed_facts: NutritionFacts | None = st.session_state.get(
        "confirmed_nutrition_facts"
    )

    st.markdown("##### B. Nutrition Facts")
    basis_human = str(st.session_state.get("nut_value_basis", "Unknown"))
    basis_compact = f"Values {basis_human.lower()}" if basis_human != "Unknown" else "Value basis unverified"
    if confirmed_facts is not None and confirmed_facts.is_confirmed:
        status_label = f"Confirmed ({basis_compact})"
    elif confirmed_facts is not None and confirmed_facts.has_any_values():
        status_label = f"Pending confirmation ({basis_compact})"
    else:
        status_label = f"Unavailable ({basis_compact})"

    status_caption_slot = st.empty()
    status_caption_slot.caption(f"Nutrition Status: **{status_label}**")

    if extraction is not None and (extraction.raw_nutrition_text or extraction.warnings):
        with st.expander("Raw Nutrition Facts OCR Text", expanded=False):
            if extraction.raw_nutrition_text:
                st.text(extraction.raw_nutrition_text)
            if extraction.warnings:
                st.caption("OCR notes: " + " | ".join(extraction.warnings))

    # Show per-field Value, Unit, Basis, Source, and Confirmation Status summary cleanly.
    uncertain_map = {
        k: (item.uncertain, item.raw_text)
        for k, item in extraction.nutrients.items()
    } if extraction is not None else {}
    basis_human = str(st.session_state.get("nut_value_basis", "Unknown"))
    src_human = (
        DATASET_SOURCE_NAME
        if input_type == "product_dataset"
        else "Uploaded Label OCR"
        if input_type == "image_ocr"
        else "Manual Entry"
    )
    is_conf_flag = bool(confirmed_facts is not None and confirmed_facts.is_confirmed)
    prov_rows = []
    for k in NUTRIENT_FIELD_ORDER:
        raw_editor_val = str(st.session_state.get(f"nut_field_{k}", "")).strip()
        unit_val = str(st.session_state.get(f"nut_unit_{k}", DEFAULT_NUTRIENT_UNITS[k]))
        is_unc, raw_snip = uncertain_map.get(k, (False, ""))
        if is_unc and not is_conf_flag:
            f_status = f"Ambiguous — Verify ({raw_snip})" if raw_snip else "Ambiguous — Verify"
        elif not raw_editor_val:
            f_status = "Unavailable"
        elif is_conf_flag:
            f_status = "Confirmed"
        else:
            f_status = "Pending Confirmation"
        if raw_editor_val or is_unc:
            prov_rows.append(
                {
                    "Nutrient": NUTRIENT_DISPLAY_LABELS[k],
                    "Value": raw_editor_val if raw_editor_val else "Unavailable",
                    "Unit": unit_val,
                    "Basis": basis_human,
                    "Source": src_human,
                    "Status": f_status,
                }
            )
    if prov_rows:
        if st.checkbox(
            "Show Nutrition Field Provenance & Confirmation Status",
            value=False,
            key=f"nut_prov_toggle_{input_type}",
        ):
            st.dataframe(pd.DataFrame(prov_rows), use_container_width=True, hide_index=True)

    top_c1, top_c2, top_c3 = st.columns([1.2, 1.4, 1.0])
    with top_c1:
        st.selectbox(
            "Value Basis",
            options=tuple(_BASIS_CODE_TO_LABEL.values()),
            key="nut_value_basis",
        )
    with top_c2:
        st.text_input(
            "Serving Size",
            key="nut_serving_size",
            placeholder="Unavailable (e.g., 3 cookies (34g))",
        )
    with top_c3:
        servings_label = (
            extraction.servings_per_container
            if extraction is not None and extraction.servings_per_container
            else "Unavailable"
        )
        st.text_input(
            "Servings per Container",
            value=servings_label,
            disabled=True,
        )

    unit_options: dict[str, tuple[str, ...]] = {
        "calories": ("kcal", "kJ"),
        "cholesterol": ("mg", "g"),
        "sodium": ("mg", "g"),
    }

    left_fields, right_fields = st.columns(2, gap="medium")
    for idx, key in enumerate(NUTRIENT_FIELD_ORDER):
        target_col = left_fields if idx % 2 == 0 else right_fields
        item = extraction.nutrients.get(key) if extraction is not None else None
        label = NUTRIENT_DISPLAY_LABELS[key]
        if item is not None and item.uncertain and not is_conf_flag:
            label = f"{label} (Verify)"

        with target_col:
            val_col, unit_col = st.columns([2.2, 1.0])
            val_col.text_input(
                label,
                key=f"nut_field_{key}",
                placeholder="Unavailable",
            )
            allowed_units = unit_options.get(key, (DEFAULT_NUTRIENT_UNITS[key],))
            if len(allowed_units) > 1:
                unit_col.selectbox(
                    "Unit",
                    options=allowed_units,
                    key=f"nut_unit_{key}",
                    label_visibility="hidden",
                )
            else:
                unit_col.text_input(
                    "Unit",
                    value=allowed_units[0],
                    disabled=True,
                    key=f"nut_unit_ro_{key}",
                    label_visibility="hidden",
                )

    btn_c1, btn_c2, _ = st.columns([1.6, 1.1, 2.3])
    confirm_clicked = btn_c1.button(
        "Confirm Nutrition Values",
        use_container_width=True,
        key=f"confirm_nutrition_btn_{input_type}",
    )
    clear_nut_clicked = btn_c2.button(
        "Clear Nutrition",
        use_container_width=True,
        key=f"clear_nutrition_btn_{input_type}",
    )

    if clear_nut_clicked:
        _clear_nutrition_editor_state()
        st.session_state["last_recommendation"] = None
        st.rerun()

    if confirm_clicked:
        parsed_facts, parse_errors = _parse_nutrition_editor_inputs(
            confirmed=True, data_source=input_type
        )
        if parse_errors:
            for err in parse_errors:
                st.error(err)
            return

        st.session_state["confirmed_nutrition_facts"] = parsed_facts
        _save_mode_nutrition_snapshot(input_type)
        confirmed_basis = str(st.session_state.get("nut_value_basis", "Unknown"))
        confirmed_basis_compact = (
            f"Values {confirmed_basis.lower()}"
            if confirmed_basis != "Unknown"
            else "Value basis unverified"
        )
        status_caption_slot.caption(f"Nutrition Status: **Confirmed ({confirmed_basis_compact})**")
        if parsed_facts is None:
            st.info("Confirmed with no numeric nutrition values.")
        else:
            st.success("Nutrition values confirmed.")

        # Reuse existing DistilBERT prediction; never trigger duplicate inference on confirmation.
        existing_pred: PredictionResult | None = st.session_state.get("last_prediction")
        if existing_pred is None:
            if input_type == "image_ocr":
                source_text = st.session_state.get("ocr_extracted_text", "")
            elif input_type == "product_dataset":
                source_text = st.session_state.get("dataset_ingredients_text", "")
            else:
                source_text = st.session_state.get("ingredient_input", "")
            is_src_valid, _ = validate_ingredient_text(source_text)
            if not (isinstance(source_text, str) and source_text.strip() and is_src_valid):
                _run_incomplete_safety_assessment_and_recommendation(
                    ingredient_text=source_text if isinstance(source_text, str) else "",
                    current_user=current_user,
                    session_factory=session_factory,
                    input_type=input_type,
                    nutrition_facts=parsed_facts,
                )
        else:
            updated_assessment = _run_assessment_for_user(
                ingredient_text=existing_pred.input_text,
                prediction=existing_pred,
                current_user=current_user,
                session_factory=session_factory,
                input_type=input_type,
                nutrition_facts=parsed_facts,
            )
            st.session_state["last_assessment"] = updated_assessment

            user_profile = get_user_profile(session_factory, current_user.user_id)
            updated_recommendation = recommend_consumption(
                assessment=updated_assessment,
                nutrition_facts=parsed_facts,
                profile=user_profile,
            )
            st.session_state["last_recommendation"] = updated_recommendation
            st.session_state["last_analyzed_fingerprint"] = _compute_analysis_fingerprint(
                input_type, existing_pred.input_text
            )

            ocr_res: OCRResult | None = (
                st.session_state.get("ocr_result") if input_type == "image_ocr" else None
            )
            nut_ext: NutritionExtractionResult | None = (
                st.session_state.get("nutrition_extraction")
                if input_type == "image_ocr"
                else None
            )
            selected_product: ProductRecord | None = (
                st.session_state.get("selected_dataset_product")
                if input_type == "product_dataset"
                else None
            )
            if nut_ext is not None and nut_ext.nutrition_section_found:
                extracted_nf = nut_ext.to_nutrition_facts(confirmed=False)
            elif selected_product is not None:
                extracted_nf = selected_product.nutrition_facts
            else:
                extracted_nf = None

            if ocr_res is not None:
                orig_ing = ocr_res.extracted_ingredients
                allergen_decl = ocr_res.allergen_declaration
            elif selected_product is not None:
                orig_ing = selected_product.ingredients_text or existing_pred.input_text
                allergen_decl = selected_product.build_allergen_declaration()
            else:
                orig_ing = existing_pred.input_text
                allergen_decl = ""

            payload_str = _serialize_analysis_record(
                existing_pred,
                updated_assessment,
                parsed_facts,
                recommendation=updated_recommendation,
                product_name=product_name,
                input_type=input_type,
                original_extracted_ingredients=orig_ing,
                allergen_declaration=allergen_decl,
                extracted_nutrition_facts=extracted_nf,
                product_metadata=_build_product_metadata(input_type, selected_product),
            )
            analysis_sig = _compute_history_signature(
                user_id=current_user.user_id,
                product_name=product_name,
                input_type=input_type,
                ingredient_text=existing_pred.input_text,
                allergen_decl=allergen_decl,
                nutrition_facts=parsed_facts,
            )
            existing_analysis_id = st.session_state.get("last_analysis_id")
            if isinstance(existing_analysis_id, int):
                try:
                    update_analysis_history(
                        session_factory=session_factory,
                        user_id=current_user.user_id,
                        analysis_id=existing_analysis_id,
                        analysis_result=payload_str,
                        product_name=product_name,
                    )
                    st.session_state["last_saved_signature"] = analysis_sig
                except LookupError:
                    saved = save_analysis_history(
                        session_factory=session_factory,
                        user_id=current_user.user_id,
                        product_name=product_name,
                        input_type=input_type,
                        extracted_ingredients=existing_pred.input_text,
                        analysis_result=payload_str,
                    )
                    st.session_state["last_analysis_id"] = saved.analysis_id
                    st.session_state["last_saved_signature"] = analysis_sig
            else:
                saved = save_analysis_history(
                    session_factory=session_factory,
                    user_id=current_user.user_id,
                    product_name=product_name,
                    input_type=input_type,
                    extracted_ingredients=existing_pred.input_text,
                    analysis_result=payload_str,
                )
                st.session_state["last_analysis_id"] = saved.analysis_id
                st.session_state["last_saved_signature"] = analysis_sig


def _normalize_restriction_display_name(rule_name: str) -> str:
    """Normalize display typos such as 'No artificial sweetners' without altering DB records."""
    cleaned = (rule_name or "").strip()
    if cleaned.lower() in ("no artificial sweetners", "no artificial sweetner"):
        return "No artificial sweeteners"
    return cleaned


def _format_allergen_heading(allergen_name: str) -> str:
    cleaned = (allergen_name or "").strip()
    if not cleaned:
        return "Allergen"
    display = cleaned[0].upper() + cleaned[1:]
    if "allergy" not in display.lower():
        return f"{display} Allergy"
    return display


def _short_explanation(text: str, max_chars: int = 210) -> str:
    """Return a concise summary (up to two sentences) for cards without cutting key context."""
    cleaned = re.sub(r"\s+", " ", (text or "").strip())
    if not cleaned:
        return ""
    if len(cleaned) <= max_chars:
        return cleaned
    parts = re.split(r"(?<=[.!?])\s+", cleaned)
    first = parts[0]
    if len(parts) > 1 and len(first) + 1 + len(parts[1]) <= max_chars:
        return f"{first} {parts[1]}"
    if len(first) <= max_chars:
        return first
    return first[: max_chars - 3].rstrip(" ,;:") + "..."


def _format_goal_assessment_card(gf: NutritionalGoalFinding) -> str:
    """Format the main Nutritional Goal Assessment card with meaningful goal evaluation details."""
    reason = re.sub(
        r"\s*\(Configurable reference check only;[^)]*\)",
        "",
        gf.reason or "",
    ).strip()
    if reason:
        return _short_explanation(reason, 420)
    return _format_compact_nutrition_profile(gf)


def _format_compact_nutrition_profile(
    gf: NutritionalGoalFinding,
) -> str:
    """Build a compact single-line nutritional profile summary from available confirmed values."""
    nf: NutritionFacts | None = st.session_state.get("confirmed_nutrition_facts")
    if nf is not None and nf.has_any_values():
        key_parts: list[str] = []
        if nf.calories is not None:
            key_parts.append(f"{nf.calories:.0f} kcal")
        if nf.total_fat_g is not None:
            key_parts.append(f"{nf.total_fat_g:.1f} g fat")
        if nf.total_sugar_g is not None:
            key_parts.append(f"{nf.total_sugar_g:.1f} g sugars")
        if nf.sodium_mg is not None:
            key_parts.append(f"{nf.sodium_mg:.0f} mg sodium")
        if nf.protein_g is not None:
            key_parts.append(f"{nf.protein_g:.1f} g protein")
        if key_parts:
            basis_txt = (
                f" ({nf.value_basis.replace('_', ' ')})"
                if getattr(nf, "value_basis", "") and nf.value_basis != "unknown"
                else ""
            )
            return f"Nutritional profile{basis_txt}: " + ", ".join(key_parts[:5]) + "."

    cleaned = re.sub(
        r"\s*\(Configurable reference check only;[^)]*\)",
        "",
        gf.reason or "",
    ).strip()
    if cleaned.lower().startswith("available nutrition summary"):
        return _short_explanation(cleaned, 140)
    return f"Nutritional profile: {_short_explanation(cleaned, 140)}"


def _filter_demo_uncertainties(uncertainties: Sequence[str]) -> list[str]:
    """Filter technical OCR details and missing nutrition-field lists from the demo UI."""
    hidden_markers = (
        "value was not available",
        "missing/unavailable",
        "serving size was not available",
        "ocr input image",
        "ocr recognition confidence",
        "appears truncated",
        "may be incomplete",
        "promotional details",
        "allergen-free",
        "verify the physical",
        "physical packaging",
        "physical label",
        "benchmarks are qualified",
    )
    filtered: list[str] = []
    for item in uncertainties:
        lower = item.lower()
        if any(marker in lower for marker in hidden_markers):
            continue
        if item not in filtered:
            filtered.append(item)
    return filtered


def _is_allergen_declaration_missing(assessment: PersonalizedAssessmentResult) -> bool:
    """Return True when no separate allergen declaration was available in extracted/supplied data."""
    return any(
        "allergen" in note.lower()
        and ("no separate" in note.lower() or "unavailable" in note.lower())
        for note in assessment.uncertainties
    )


def _compute_direct_consumption_decision(
    assessment: PersonalizedAssessmentResult,
) -> tuple[str, str, str]:
    """Return ('YES'|'NO'|'UNABLE', headline, explanation) scoped strictly to the user's profile."""
    allergy_conflicts = [f for f in assessment.allergy_findings if f.status == ALLERGY_CONFLICT]
    diet_conflicts = [
        f
        for f in list(assessment.restriction_findings)
        + ([assessment.preference_finding] if assessment.preference_finding is not None else [])
        if f.status == DIET_CONFLICT
    ]
    if allergy_conflicts or diet_conflicts:
        reasons: list[str] = []
        for f in allergy_conflicts:
            matched_str = ", ".join(f.matched_terms) if f.matched_terms else f.allergen_name
            reasons.append(
                f"{matched_str[:1].upper() + matched_str[1:]} detected — conflicts with your registered {f.allergen_name.lower()} allergy."
            )
        for f in diet_conflicts:
            display_rule = _normalize_restriction_display_name(f.rule_name)
            matched_str = ", ".join(f.matched_terms) if f.matched_terms else "incompatible ingredient"
            reasons.append(
                f"{matched_str[:1].upper() + matched_str[1:]} detected — conflicts with your registered {display_rule} profile."
            )
        return (
            "NO",
            "FINAL DECISION: NO — A conflict with your registered profile was detected.",
            " ".join(reasons),
        )

    if not assessment.allergy_findings and not assessment.restriction_findings and assessment.preference_finding is None:
        return (
            "YES",
            "FINAL DECISION: YES — No conflict detected with your registered profile.",
            "No allergies or dietary restrictions are registered in your profile.",
        )

    allergy_unable = [f for f in assessment.allergy_findings if f.status == ALLERGY_UNABLE]
    diet_unable = [
        f
        for f in list(assessment.restriction_findings)
        + ([assessment.preference_finding] if assessment.preference_finding is not None else [])
        if f.status in (DIET_UNABLE, DIET_VERIFY)
    ]

    if allergy_unable:
        names = ", ".join(
            f.allergen_name[:1].upper() + f.allergen_name[1:] for f in allergy_unable
        )
        return (
            "UNABLE",
            "UNABLE TO VERIFY — Essential allergy safety information is missing or unreliable.",
            f"Registered {names} allergy could not be verified reliably because label or allergen declaration information is incomplete.",
        )

    if diet_unable:
        rules = ", ".join(_normalize_restriction_display_name(f.rule_name) for f in diet_unable)
        return (
            "UNABLE",
            "UNABLE TO VERIFY — Essential dietary information could not be confirmed.",
            f"Registered dietary check ({rules}) could not be confirmed from the available ingredient text.",
        )

    if assessment.text_incomplete:
        return (
            "UNABLE",
            "UNABLE TO VERIFY — Ingredient information is incomplete or unreliable.",
            "Supply or verify a complete ingredient list before relying on this result.",
        )

    return (
        "YES",
        "FINAL DECISION: YES — No conflict detected with your registered profile.",
        "No conflicts detected with your registered allergies and dietary restrictions.",
    )


def _format_diet_direct_heading_and_reason(df: DietaryFinding) -> tuple[str, str, str]:
    """Map DietaryFinding into clear profile-scoped CONFLICT / NO CONFLICT DETECTED / UNABLE TO VERIFY."""
    display_rule = _normalize_restriction_display_name(df.rule_name)
    rule_lower = display_rule.lower()
    if df.status == DIET_CONFLICT:
        if "lactose" in rule_lower:
            return (
                "red",
                f"{display_rule} — CONFLICT",
                _short_explanation(df.reason, 180),
            )
        if "artificial sweetener" in rule_lower:
            return (
                "red",
                f"{display_rule} — CONFLICT",
                _short_explanation(df.reason, 180),
            )
        terms = ", ".join(df.matched_terms) if df.matched_terms else ""
        short = f"Incompatible ingredient detected: {terms}." if terms else _short_explanation(df.reason, 160)
        return ("red", f"{display_rule} — CONFLICT", short)

    if df.status in (DIET_VERIFY, DIET_UNABLE):
        if df.matched_terms:
            lead = ", ".join(df.matched_terms)
            lead_fmt = lead[:1].upper() + lead[1:]
            short = f"{lead_fmt}: source or cross-contact status cannot be confirmed."
        elif df.status == DIET_UNABLE:
            short = "Ingredient information is incomplete or unavailable."
        else:
            short = _short_explanation(df.reason, 150)
        return ("amber", f"{display_rule} — UNABLE TO VERIFY", short)

    if "lactose" in rule_lower:
        return (
            "green",
            f"{display_rule} — NO CONFLICT DETECTED",
            "No lactose or milk-derived ingredient identified in the available list.",
        )
    if "artificial sweetener" in rule_lower:
        return (
            "green",
            f"{display_rule} — NO CONFLICT DETECTED",
            "No recognized artificial sweetener detected in the ingredient list.",
        )
    return (
        "green",
        f"{display_rule} — NO CONFLICT DETECTED",
        "No conflicting ingredients detected for this registered rule.",
    )


def render_personalized_assessment(
    assessment: PersonalizedAssessmentResult,
    current_user: UserRecord,
) -> None:
    """Render profile-scoped Personalized Nutritional Assessment with clear YES / NO / UNABLE decision."""
    st.subheader("Personalized Nutritional Assessment")
    st.caption(f"Profile evaluated: **{current_user.name}**")

    decl_missing = _is_allergen_declaration_missing(assessment)
    col_left, col_right = st.columns(2, gap="large")

    with col_left:
        st.markdown("##### Allergy Findings")
        if not assessment.allergy_findings:
            st.caption("No allergies registered.")
        else:
            for af in assessment.allergy_findings:
                heading_base = _format_allergen_heading(af.allergen_name)
                if af.status == ALLERGY_CONFLICT:
                    matched_str = ", ".join(af.matched_terms) if af.matched_terms else af.allergen_name
                    src_str = ", ".join(af.match_sources) if af.match_sources else "product label"
                    _render_status_row(
                        "red",
                        f"{heading_base} ({af.severity}) — CONFLICT",
                        f"Matched {matched_str} ({src_str}).",
                    )
                elif af.status == ALLERGY_UNABLE:
                    if not af.matched_terms and decl_missing and not assessment.text_incomplete:
                        _render_status_row(
                            "amber",
                            f"{heading_base} ({af.severity}) — UNABLE TO VERIFY",
                            "No direct match in extracted ingredients; allergen declaration unavailable.",
                        )
                    else:
                        _render_status_row(
                            "amber",
                            f"{heading_base} ({af.severity}) — UNABLE TO VERIFY",
                            _short_explanation(af.reason, 180),
                        )
                else:
                    _render_status_row(
                        "green",
                        f"{heading_base} ({af.severity}) — NO CONFLICT DETECTED",
                        "No match identified in available ingredients and allergen declaration.",
                    )
            if decl_missing:
                st.caption("**Allergen Declaration:** Unavailable on label/dataset")

        st.markdown("##### Nutritional Goal Assessment")
        gf = assessment.nutritional_goal_finding
        if gf.status == GOAL_EVALUATED:
            tone = "amber" if gf.requires_caution else "green"
            goal_msg = _format_goal_assessment_card(gf)
            _render_status_row(tone, f"{gf.goal_name}", goal_msg)
        elif gf.status == GOAL_UNAVAILABLE:
            _render_status_row(
                "neutral",
                f"{gf.goal_name} — NUTRITION DATA UNAVAILABLE",
                "Nutritional values were not available for goal evaluation.",
            )
        else:
            st.caption(gf.reason)

    with col_right:
        st.markdown("##### Dietary Restrictions & Preferences")
        diet_items = list(assessment.restriction_findings)
        if assessment.preference_finding is not None:
            diet_items.append(assessment.preference_finding)

        if not diet_items:
            st.caption("No dietary restrictions or preferences set.")
        else:
            for df in diet_items:
                tone, label, short_reason = _format_diet_direct_heading_and_reason(df)
                _render_status_row(tone, label, short_reason)

    decision_code, decision_headline, decision_sub = _compute_direct_consumption_decision(
        assessment
    )
    decision_tone_cls = (
        "ns-tone-green"
        if decision_code == "YES"
        else "ns-tone-red"
        if decision_code == "NO"
        else "ns-tone-amber"
    )
    decision_html = (
        f'<div class="ns-final-decision {decision_tone_cls}">'
        '<div class="ns-final-decision-kicker">CAN I CONSUME THIS PRODUCT?</div>'
        f'<div class="ns-final-decision-title">{_html_escape(decision_headline)}</div>'
        f'<div class="ns-final-decision-sub">{_html_escape(decision_sub)}</div>'
        "</div>"
    )
    st.markdown(decision_html, unsafe_allow_html=True)

    supporting_bullets: list[str] = []
    for af in assessment.allergy_findings:
        supporting_bullets.append(_short_explanation(af.reason, 200))
    for df in list(assessment.restriction_findings) + (
        [assessment.preference_finding] if assessment.preference_finding is not None else []
    ):
        if df.status in (DIET_CONFLICT, DIET_VERIFY, DIET_UNABLE):
            display_rule = _normalize_restriction_display_name(df.rule_name)
            rule_label = (
                f"{display_rule} preference"
                if df.source_type == "Dietary Preference" and "preference" not in display_rule.lower()
                else display_rule
            )
            supporting_bullets.append(f"{rule_label}: {_short_explanation(df.reason, 200)}")
    if gf.status == GOAL_EVALUATED:
        supporting_bullets.append(_format_compact_nutrition_profile(gf))
    elif gf.status == GOAL_UNAVAILABLE:
        supporting_bullets.append("Nutritional profile: Nutrition values unavailable.")
    if not supporting_bullets and assessment.reasons:
        supporting_bullets.append(_short_explanation(assessment.reasons[0], 140))

    concise_uncertainties = _filter_demo_uncertainties(assessment.uncertainties)

    with st.expander("Detailed Supporting Reasons & Uncertainties", expanded=False):
        if supporting_bullets:
            st.markdown("**Supporting Reasons**")
            for bullet in supporting_bullets:
                st.markdown(f"- {bullet}")
        if concise_uncertainties:
            st.markdown("**Uncertainties**")
            for uncertainty in concise_uncertainties:
                st.markdown(f"- {uncertainty}")


def _build_stage4_summary_context(
    recommendation: ConsumptionRecommendation,
    assessment: PersonalizedAssessmentResult | None,
) -> tuple[str, tuple[str, str, str] | None]:
    """Generate concise Stage 4 explanation and primary safety warning dynamically."""
    allergy_findings = list(assessment.allergy_findings) if assessment is not None else []
    diet_findings = (
        list(assessment.restriction_findings)
        + ([assessment.preference_finding] if assessment.preference_finding is not None else [])
        if assessment is not None
        else []
    )

    ing_allergy = [
        f for f in allergy_findings
        if f.status == ALLERGY_CONFLICT and f.evidence_type == EVIDENCE_INGREDIENT
    ]
    contains_allergy = [
        f for f in allergy_findings
        if f.status == ALLERGY_CONFLICT and f.evidence_type == EVIDENCE_CONTAINS
    ]
    trace_allergy = [
        f for f in allergy_findings
        if f.status == ALLERGY_CONFLICT and f.evidence_type == EVIDENCE_MAY_CONTAIN
    ]
    other_allergy_conflict = [f for f in allergy_findings if f.status == ALLERGY_CONFLICT]
    unable_allergies = [f for f in allergy_findings if f.status == ALLERGY_UNABLE]
    diet_conflicts = [f for f in diet_findings if f.status == DIET_CONFLICT]
    diet_trace_verifies = [
        f for f in diet_findings
        if f.status == DIET_VERIFY and f.evidence_type == EVIDENCE_MAY_CONTAIN
    ]
    diet_other_verifies = [
        f for f in diet_findings
        if f.status == DIET_VERIFY and f.evidence_type != EVIDENCE_MAY_CONTAIN
    ]

    primary_warning: tuple[str, str, str] | None = None
    if ing_allergy:
        names = ", ".join(f.allergen_name for f in ing_allergy)
        primary_warning = (
            "red",
            "Confirmed Ingredient Conflict",
            f"Registered allergen ({names}) detected directly in the ingredient list; quantity recommendation is withheld.",
        )
    elif contains_allergy:
        names = ", ".join(f.allergen_name for f in contains_allergy)
        primary_warning = (
            "red",
            "CONTAINS Allergen Declaration",
            f"Product explicitly declares {names} under CONTAINS; quantity recommendation is withheld.",
        )
    elif trace_allergy:
        names = ", ".join(f.allergen_name for f in trace_allergy)
        primary_warning = (
            "amber",
            "MAY CONTAIN Precautionary Warning",
            f"Cross-contact trace warning for {names} declared under MAY CONTAIN (not listed as a direct ingredient); quantity recommendation is withheld until verified.",
        )
    elif other_allergy_conflict:
        names = ", ".join(f.allergen_name for f in other_allergy_conflict)
        primary_warning = (
            "red",
            "Allergen Conflict",
            f"Registered allergen ({names}) matched available product data; quantity recommendation is withheld.",
        )
    elif diet_conflicts:
        df = diet_conflicts[0]
        if df.evidence_type == EVIDENCE_INGREDIENT:
            channel_desc = "in the ingredient list"
        elif df.evidence_type == EVIDENCE_CONTAINS:
            channel_desc = "under CONTAINS"
        else:
            channel_desc = "in the product text"
        primary_warning = (
            "red",
            "Dietary Restriction Conflict",
            f"{df.source_type} '{df.rule_name}' conflicts {channel_desc}; quantity recommendation is withheld.",
        )
    elif unable_allergies:
        # Decision + Recommendation already communicate unverified allergen safety and withheld quantity;
        # avoid emitting a duplicate yellow "Important Warning (Unverified Allergen Information)" card.
        primary_warning = None
    elif diet_trace_verifies:
        rules = ", ".join(f.rule_name for f in diet_trace_verifies)
        primary_warning = (
            "amber",
            "MAY CONTAIN Precautionary Warning",
            f"Precautionary trace declaration relates to {rules} (cross-contact risk; verify physical packaging).",
        )
    elif diet_other_verifies:
        primary_warning = None
    elif assessment is None and recommendation.allergy_and_dietary_warnings:
        first_warn = recommendation.allergy_and_dietary_warnings[0]
        if EVIDENCE_MAY_CONTAIN in first_warn:
            primary_warning = ("amber", "MAY CONTAIN Precautionary Warning", first_warn)
        elif EVIDENCE_CONTAINS in first_warn:
            primary_warning = ("red", "CONTAINS Allergen Declaration", first_warn)
        elif EVIDENCE_INGREDIENT in first_warn:
            primary_warning = ("red", "Confirmed Ingredient Conflict", first_warn)
        elif "Unverified allergy" in first_warn:
            primary_warning = None
        else:
            primary_warning = ("red", "Safety Conflict", first_warn)

    # Generate one concise explanation tailored to the actual decision & driver.
    if recommendation.decision == DECISION_AVOID_CONFLICT:
        if trace_allergy and not (ing_allergy or contains_allergy or diet_conflicts):
            explanation = (
                "A precautionary MAY CONTAIN trace warning matched your profile, so consumption "
                "is not recommended until the physical package is verified."
            )
        elif diet_conflicts and not (ing_allergy or contains_allergy or trace_allergy):
            explanation = (
                "Consumption is avoided because an ingredient or declared allergen conflicts "
                "with your saved dietary restrictions or preference."
            )
        else:
            explanation = (
                "Consumption is avoided because a confirmed ingredient or CONTAINS allergen "
                "declaration conflicts with your saved profile."
            )
    elif recommendation.decision == DECISION_INSUFFICIENT:
        if unable_allergies or any("Unverified allergy" in w for w in recommendation.allergy_and_dietary_warnings):
            explanation = (
                "Allergen safety could not be verified because the available label information "
                "is incomplete."
            )
        elif assessment is not None and assessment.text_incomplete:
            explanation = (
                "Suitability and portion guidance cannot be determined because the extracted "
                "ingredient text is incomplete."
            )
        else:
            explanation = (
                "A portion quantity cannot be calculated because required Nutrition Facts or "
                "value basis information is unavailable."
            )
    elif recommendation.decision == DECISION_PORTION_CAUTION:
        if recommendation.reasoning:
            explanation = recommendation.reasoning[0]
        else:
            explanation = (
                "Product may be consumed with portion moderation based on available label "
                "nutrition and verification notes."
            )
    else:
        explanation = (
            "No conflicts were detected against your profile; a general label-based portion "
            "is suggested."
        )

    return explanation, primary_warning


def _run_incomplete_safety_assessment_and_recommendation(
    *,
    ingredient_text: str,
    current_user: UserRecord,
    session_factory: sessionmaker[Session],
    input_type: str,
    nutrition_facts: NutritionFacts | None,
) -> None:
    """Evaluate safety and recommendation when valid ingredients are missing without calling DistilBERT."""
    cleaned = (ingredient_text or "").strip()
    empty_pred = SimpleNamespace(
        input_text=cleaned,
        threshold=DEFAULT_THRESHOLD,
        scores=tuple(
            SimpleNamespace(
                key=key,
                display_name=format_category_name(key),
                confidence=0.0,
                predicted=False,
            )
            for key in ADDITIVE_CATEGORIES
        ),
        predicted_categories=(),
        device="cpu",
    )
    st.session_state["last_prediction"] = None
    assessment = _run_assessment_for_user(
        ingredient_text=cleaned,
        prediction=empty_pred,
        current_user=current_user,
        session_factory=session_factory,
        input_type=input_type,
        nutrition_facts=nutrition_facts,
    )
    st.session_state["last_assessment"] = assessment
    st.session_state["last_profile_fingerprint"] = _compute_profile_fingerprint(
        session_factory, current_user.user_id
    )
    user_profile = get_user_profile(session_factory, current_user.user_id)
    recommendation = recommend_consumption(
        assessment=assessment,
        nutrition_facts=nutrition_facts,
        profile=user_profile,
    )
    st.session_state["last_recommendation"] = recommendation
    st.session_state["last_analyzed_fingerprint"] = _compute_analysis_fingerprint(
        input_type, cleaned
    )


def run_prediction(
    ingredient_text: str,
    current_user: UserRecord,
    session_factory: sessionmaker[Session],
    input_type: str,
    product_name: str = "",
) -> None:
    """Execute DistilBERT inference, personalized assessment, recommendation, and persist."""
    if not isinstance(ingredient_text, str) or not ingredient_text.strip():
        st.session_state["last_prediction"] = None
        st.session_state["last_assessment"] = None
        st.session_state["last_recommendation"] = None
        st.warning(
            "Ingredient text is empty. Please enter or extract a food ingredient "
            "list before clicking Analyze Ingredients."
        )
        return

    ing_valid, ing_invalid_reason = validate_ingredient_text(ingredient_text)
    if not ing_valid:
        st.session_state["last_prediction"] = None
        st.session_state["last_assessment"] = None
        st.session_state["last_recommendation"] = None
        st.session_state["last_analyzed_fingerprint"] = None
        st.session_state["last_saved_signature"] = None
        st.error(
            "Ingredient text requires manual verification. "
            "Additive classification unavailable — valid ingredient information is required. "
            f"({ing_invalid_reason})"
        )
        return

    try:
        artifacts = get_cached_model()
        with st.spinner("Running DistilBERT multi-label inference..."):
            result = predict_additives(ingredient_text, artifacts)
        st.session_state["last_prediction"] = result

        edited_nutrition, nutrition_errors = _parse_nutrition_editor_inputs(
            confirmed=bool(
                st.session_state.get("confirmed_nutrition_facts")
                and st.session_state["confirmed_nutrition_facts"].is_confirmed
            ),
            data_source=input_type,
        )
        if nutrition_errors:
            for err in nutrition_errors:
                st.warning(f"Nutrition field ignored due to invalid input: {err}")
        if edited_nutrition is not None:
            st.session_state["confirmed_nutrition_facts"] = edited_nutrition

        assessment = _run_assessment_for_user(
            ingredient_text=result.input_text,
            prediction=result,
            current_user=current_user,
            session_factory=session_factory,
            input_type=input_type,
            nutrition_facts=edited_nutrition,
        )
        st.session_state["last_assessment"] = assessment
        st.session_state["last_profile_fingerprint"] = _compute_profile_fingerprint(
            session_factory, current_user.user_id
        )

        user_profile = get_user_profile(session_factory, current_user.user_id)
        recommendation = recommend_consumption(
            assessment=assessment,
            nutrition_facts=edited_nutrition,
            profile=user_profile,
        )
        st.session_state["last_recommendation"] = recommendation
        st.session_state["last_analyzed_fingerprint"] = _compute_analysis_fingerprint(
            input_type, result.input_text
        )

        ocr_res: OCRResult | None = (
            st.session_state.get("ocr_result") if input_type == "image_ocr" else None
        )
        nut_ext: NutritionExtractionResult | None = (
            st.session_state.get("nutrition_extraction")
            if input_type == "image_ocr"
            else None
        )
        selected_product: ProductRecord | None = (
            st.session_state.get("selected_dataset_product")
            if input_type == "product_dataset"
            else None
        )
        if nut_ext is not None and nut_ext.nutrition_section_found:
            extracted_nf = nut_ext.to_nutrition_facts(confirmed=False)
        elif selected_product is not None:
            extracted_nf = selected_product.nutrition_facts
        else:
            extracted_nf = None

        if ocr_res is not None:
            orig_ing = ocr_res.extracted_ingredients
            allergen_decl = ocr_res.allergen_declaration
        elif selected_product is not None:
            orig_ing = selected_product.ingredients_text or result.input_text
            allergen_decl = selected_product.build_allergen_declaration()
        else:
            orig_ing = result.input_text
            allergen_decl = ""

        try:
            payload_str = _serialize_analysis_record(
                result,
                assessment,
                edited_nutrition,
                recommendation=recommendation,
                product_name=product_name,
                input_type=input_type,
                original_extracted_ingredients=orig_ing,
                allergen_declaration=allergen_decl,
                extracted_nutrition_facts=extracted_nf,
                product_metadata=_build_product_metadata(input_type, selected_product),
            )
            analysis_sig = _compute_history_signature(
                user_id=current_user.user_id,
                product_name=product_name,
                input_type=input_type,
                ingredient_text=result.input_text,
                allergen_decl=allergen_decl,
                nutrition_facts=edited_nutrition,
            )
            existing_id = st.session_state.get("last_analysis_id")
            if (
                st.session_state.get("last_saved_signature") == analysis_sig
                and isinstance(existing_id, int)
            ):
                try:
                    updated = update_analysis_history(
                        session_factory=session_factory,
                        user_id=current_user.user_id,
                        analysis_id=existing_id,
                        analysis_result=payload_str,
                        product_name=product_name,
                    )
                    st.session_state["last_analysis_id"] = updated.analysis_id
                except LookupError:
                    saved = save_analysis_history(
                        session_factory=session_factory,
                        user_id=current_user.user_id,
                        product_name=product_name,
                        input_type=input_type,
                        extracted_ingredients=result.input_text,
                        analysis_result=payload_str,
                    )
                    st.session_state["last_analysis_id"] = saved.analysis_id
            else:
                saved = save_analysis_history(
                    session_factory=session_factory,
                    user_id=current_user.user_id,
                    product_name=product_name,
                    input_type=input_type,
                    extracted_ingredients=result.input_text,
                    analysis_result=payload_str,
                )
                st.session_state["last_analysis_id"] = saved.analysis_id
                st.session_state["last_saved_signature"] = analysis_sig
        except Exception as hist_exc:
            st.warning(f"Analysis completed, but history could not be saved: {hist_exc}")
    except ValueError as exc:
        st.session_state["last_prediction"] = None
        st.session_state["last_assessment"] = None
        st.session_state["last_recommendation"] = None
        st.warning(str(exc))
    except Exception as exc:
        st.session_state["last_prediction"] = None
        st.session_state["last_assessment"] = None
        st.session_state["last_recommendation"] = None
        exc_name = type(exc).__name__
        if exc_name == "ModelLoadError":
            st.error(
                "Could not load the Hugging Face model. Verify internet "
                f"connectivity and access to `{MODEL_REPO_ID}`.\n\nDetails: {exc}"
            )
        elif exc_name == "InferenceError":
            st.error(f"An error occurred during model inference.\n\nDetails: {exc}")
        else:
            st.error(f"Unexpected application error: {exc}")


def _render_responsive_image(image_bytes: bytes, caption: str) -> None:
    """Render an uploaded image responsively across Streamlit versions."""
    sig_params = inspect.signature(st.image).parameters
    if "use_container_width" in sig_params:
        st.image(image_bytes, caption=caption, use_container_width=True)
    else:
        st.image(image_bytes, caption=caption, use_column_width=True)


def render_image_ocr_workflow(
    current_user: UserRecord,
    session_factory: sessionmaker[Session],
    product_name: str,
) -> None:
    """Render Stage 1 & Stage 2 for food-label image upload and PaddleOCR extraction."""
    uploaded_file = st.file_uploader(
        "Upload Food Label Image",
        type=["jpg", "jpeg", "png"],
        accept_multiple_files=False,
        label_visibility="collapsed",
    )

    cached_img = st.session_state.get("ocr_cached_image")
    has_cached_for_user = (
        isinstance(cached_img, dict)
        and cached_img.get("user_id") == current_user.user_id
        and bool(cached_img.get("bytes"))
    )

    if uploaded_file is None:
        if has_cached_for_user and (
            st.session_state.get("ocr_result") is not None
            or st.session_state.get("ocr_error") is not None
        ):
            image_bytes = cached_img["bytes"]
            uploaded_name = str(cached_img.get("name") or "uploaded_label.png")
            file_hash = str(cached_img.get("hash") or hashlib.sha256(image_bytes).hexdigest())
            if st.button("Clear Uploaded Image", key="ocr_clear_cached_image_btn"):
                st.session_state["ocr_cached_image"] = None
                st.session_state["ocr_file_hash"] = None
                st.session_state["ocr_result"] = None
                st.session_state["ocr_nutrition_extraction"] = None
                st.session_state["ocr_error"] = None
                st.session_state["ocr_fallback_error"] = None
                st.session_state["ocr_extracted_text"] = ""
                st.session_state["last_prediction"] = None
                st.session_state["last_assessment"] = None
                st.session_state["last_recommendation"] = None
                st.session_state["last_analysis_id"] = None
                st.session_state["last_saved_signature"] = None
                st.session_state["last_analyzed_fingerprint"] = None
                _clear_nutrition_editor_state()
                _save_mode_nutrition_snapshot("image_ocr")
                st.rerun()
        else:
            st.session_state["ocr_cached_image"] = None
            st.session_state["ocr_file_hash"] = None
            st.session_state["ocr_result"] = None
            st.session_state["ocr_nutrition_extraction"] = None
            st.session_state["ocr_error"] = None
            st.session_state["ocr_fallback_error"] = None
            st.session_state["ocr_extracted_text"] = ""
            _clear_nutrition_editor_state()
            st.info("Upload a JPG, JPEG, or PNG food-label image.")
            return
    else:
        image_bytes = uploaded_file.getvalue()
        uploaded_name = uploaded_file.name
        if not image_bytes:
            st.error(
                "The uploaded file is empty (0 bytes). Please select a valid JPG, JPEG, or PNG image."
            )
            return
        file_hash = hashlib.sha256(image_bytes).hexdigest()
        st.session_state["ocr_cached_image"] = {
            "user_id": current_user.user_id,
            "bytes": image_bytes,
            "name": uploaded_name,
            "hash": file_hash,
        }

    if st.session_state.get("ocr_file_hash") != file_hash:
        st.session_state["ocr_file_hash"] = file_hash
        st.session_state["ocr_result"] = None
        st.session_state["ocr_nutrition_extraction"] = None
        st.session_state["ocr_error"] = None
        st.session_state["ocr_fallback_error"] = None
        st.session_state["ocr_extracted_text"] = ""
        st.session_state["last_prediction"] = None
        st.session_state["last_assessment"] = None
        st.session_state["last_recommendation"] = None
        st.session_state["last_analysis_id"] = None
        st.session_state["last_saved_signature"] = None
        _clear_nutrition_editor_state()

        t_ocr_start = time.perf_counter()
        try:
            with st.spinner("Extracting label text and Nutrition Facts..."):
                ocr_result, nutrition_res = run_cached_ocr_pipeline(
                    image_hash=file_hash,
                    _image_bytes=image_bytes,
                    filename=uploaded_name,
                )
            st.session_state["ocr_engine_ready"] = True
            st.session_state["ocr_result"] = ocr_result
            st.session_state["ocr_extracted_text"] = ocr_result.extracted_ingredients
            _populate_nutrition_editor_from_extraction(nutrition_res)
            _save_mode_nutrition_snapshot("image_ocr")
            elapsed_s = time.perf_counter() - t_ocr_start
            st.session_state["ocr_last_elapsed_s"] = elapsed_s
        except ImageValidationError as exc:
            st.session_state["ocr_error"] = ("validation", str(exc))
        except OCRLoadError as exc:
            st.session_state["ocr_error"] = ("load", str(exc))
        except OCRExtractionError as exc:
            st.session_state["ocr_error"] = ("extraction", str(exc))
        except Exception as exc:
            st.session_state["ocr_error"] = ("unexpected", f"Unexpected OCR error: {exc}")

    st.divider()
    st.markdown("#### Stage 2: Extraction and Verification")

    error_state = st.session_state.get("ocr_error")
    ocr_result: OCRResult | None = st.session_state.get("ocr_result")

    st.markdown("##### A. Ingredients and Allergen Declaration")
    preview_col, editor_col = st.columns([0.95, 1.45], gap="large")

    with preview_col:
        if error_state and error_state[0] == "validation":
            st.error(error_state[1])
        else:
            _render_responsive_image(image_bytes, caption=uploaded_name)

        if ocr_result is not None:
            elapsed_val = st.session_state.get("ocr_last_elapsed_s")
            timing_note = f" | Processed in {elapsed_val:.1f}s" if isinstance(elapsed_val, (int, float)) else ""
            st.caption(f"OCR Recognition Confidence: **{ocr_result.average_confidence * 100:.1f}%**{timing_note}")

    with editor_col:
        if error_state:
            err_kind, err_msg = error_state
            if err_kind == "load":
                st.error(err_msg)
            else:
                st.warning(
                    f"{err_msg}\n\nYou can type or paste ingredients manually below."
                )
        elif ocr_result is not None:
            edited_preview_val = str(st.session_state.get("ocr_extracted_text", ""))
            ocr_ing_valid, _ = validate_ingredient_text(edited_preview_val)
            nut_ext: NutritionExtractionResult | None = st.session_state.get(
                "ocr_nutrition_extraction"
            )
            nut_present_count = (
                sum(1 for item in nut_ext.nutrients.values() if item.value is not None)
                if nut_ext is not None and nut_ext.nutrition_section_found
                else 0
            )
            nut_comp_str = (
                f"{nut_present_count}/11 fields"
                if nut_ext is not None and nut_ext.nutrition_section_found
                else "Not Detected"
            )
            st.caption(
                f"**Ingredients Heading:** {'Detected' if ocr_result.ingredients_section_found else 'Not Detected'} | "
                f"**Ingredient Validation:** {'Valid' if ocr_ing_valid else 'Requires Verification'} | "
                f"**Allergen Declaration:** {'Detected' if ocr_result.allergen_declaration else 'Not Detected'} | "
                f"**Nutrition Completeness:** {nut_comp_str}"
            )

            for warning_msg in ocr_result.warnings:
                if "rotated" in warning_msg.lower() and ocr_result.ingredients_section_found:
                    continue
                st.warning(warning_msg)

            if ocr_result.allergen_declaration:
                _render_status_row(
                    "blue",
                    "Allergen Declaration",
                    ocr_result.allergen_declaration,
                )

            with st.expander("Raw OCR & Technical Details", expanded=False):
                st.caption(
                    f"Resolution: {ocr_result.image_size[0]}x{ocr_result.image_size[1]} px | "
                    f"Lines: {ocr_result.line_count} | Focus score: {ocr_result.blur_score:.1f}"
                )
                st.text(ocr_result.raw_text)

        edited_text = st.text_area(
            label="Review and edit extracted ingredients",
            key="ocr_extracted_text",
            height=160,
            placeholder=(
                "Extracted ingredients will appear here. If OCR missed anything, "
                "type or correct the ingredient list before analyzing..."
            ),
            label_visibility="collapsed",
        )
        ocr_text_valid, ocr_text_reason = validate_ingredient_text(edited_text)
        if edited_text.strip() and not ocr_text_valid:
            st.warning(
                f"Ingredient text requires manual verification. ({ocr_text_reason})"
            )

        btn_col1, btn_col2 = st.columns([1.6, 1.0])
        analyze_clicked = btn_col1.button(
            "Analyze Ingredients",
            type="primary",
            use_container_width=True,
            key="ocr_analyze_btn",
        )
        reset_clicked = btn_col2.button(
            "Reset Text",
            use_container_width=True,
            key="ocr_reset_btn",
        )

        if reset_clicked and ocr_result is not None:
            st.session_state["ocr_extracted_text"] = ocr_result.extracted_ingredients
            st.session_state["last_prediction"] = None
            st.session_state["last_assessment"] = None
            st.session_state["last_recommendation"] = None
            st.session_state["last_analysis_id"] = None
            st.session_state["last_saved_signature"] = None
            st.rerun()

        if analyze_clicked:
            if not edited_text.strip():
                st.session_state["last_prediction"] = None
                st.session_state["last_assessment"] = None
                st.session_state["last_recommendation"] = None
                st.session_state["last_saved_signature"] = None
                if ocr_result is not None and not ocr_result.ingredients_section_found:
                    st.warning(MISSING_INGREDIENTS_WARNING)
                else:
                    st.warning(
                        "Ingredient text is empty. Please enter or extract a food "
                        "ingredient list before clicking Analyze Ingredients."
                    )
            else:
                run_prediction(
                    ingredient_text=edited_text,
                    current_user=current_user,
                    session_factory=session_factory,
                    input_type="image_ocr",
                    product_name=product_name,
                )

    needs_dataset_fallback = bool(
        error_state
        or (
            ocr_result is not None
            and (
                ocr_result.is_blurry
                or not ocr_result.ingredients_section_found
                or not ocr_result.extracted_ingredients.strip()
            )
        )
    )
    if needs_dataset_fallback:
        st.divider()
        st.markdown("##### Dataset Fallback Lookup")
        _render_status_row(
            "amber",
            "OCR Incomplete",
            "Look up this product by name or brand in the Open Food Facts India dataset.",
        )
        fb_name_col, fb_brand_col, fb_btn_col = st.columns([2.2, 1.5, 1.3])
        with fb_name_col:
            st.text_input(
                "Product Name for Dataset Lookup",
                key="ocr_fallback_product_name",
                placeholder="e.g., Oreo Biscuit, Maggi Masala Noodles...",
            )
        with fb_brand_col:
            st.text_input(
                "Brand Name (optional)",
                key="ocr_fallback_brand_name",
                placeholder="e.g., Cadbury, Nestle...",
            )
        with fb_btn_col:
            st.markdown("<div style='height: 1.75rem;'></div>", unsafe_allow_html=True)
            st.button(
                "Search Product Dataset",
                type="primary",
                use_container_width=True,
                key="ocr_fallback_search_btn",
                on_click=_ocr_to_dataset_fallback_callback,
            )
        if st.session_state.get("ocr_fallback_error"):
            st.warning(st.session_state["ocr_fallback_error"])

    st.divider()
    render_nutrition_facts_editor(
        current_user=current_user,
        session_factory=session_factory,
        input_type="image_ocr",
        product_name=product_name,
    )


def render_manual_input_workflow(
    current_user: UserRecord,
    session_factory: sessionmaker[Session],
    product_name: str,
) -> None:
    """Render Stage 2 for manual ingredient text entry and optional Nutrition Facts."""
    st.divider()
    st.markdown("#### Stage 2: Extraction and Verification")
    st.markdown("##### A. Ingredients and Allergen Declaration")

    sample_cols = st.columns(len(SAMPLE_INGREDIENTS))
    for idx, (sample_name, sample_text) in enumerate(SAMPLE_INGREDIENTS.items()):
        if sample_cols[idx].button(
            f"Sample: {sample_name}",
            use_container_width=True,
            key=f"sample_btn_{idx}",
        ):
            st.session_state["ingredient_input"] = sample_text
            st.session_state["last_prediction"] = None
            st.session_state["last_assessment"] = None
            st.session_state["last_recommendation"] = None
            st.session_state["last_analysis_id"] = None
            st.session_state["last_saved_signature"] = None

    ingredient_text = st.text_area(
        label="Ingredient Text",
        key="ingredient_input",
        height=150,
        placeholder=(
            "Example: Water, sugar, citric acid, ascorbic acid, xanthan gum, "
            "potassium sorbate, natural flavouring..."
        ),
        label_visibility="collapsed",
    )
    manual_valid, manual_invalid_reason = validate_ingredient_text(ingredient_text)
    if ingredient_text.strip() and not manual_valid:
        st.warning(
            f"Ingredient text requires manual verification. ({manual_invalid_reason})"
        )

    action_col1, action_col2, _ = st.columns([1.4, 0.9, 3.7])
    analyze_clicked = action_col1.button(
        "Analyze Ingredients",
        type="primary",
        use_container_width=True,
        key="manual_analyze_btn",
    )
    clear_clicked = action_col2.button(
        "Clear",
        use_container_width=True,
        key="manual_clear_btn",
    )

    if clear_clicked:
        st.session_state["ingredient_input"] = ""
        st.session_state["last_prediction"] = None
        st.session_state["last_assessment"] = None
        st.session_state["last_recommendation"] = None
        st.session_state["last_analysis_id"] = None
        st.session_state["last_saved_signature"] = None
        st.rerun()

    if analyze_clicked:
        run_prediction(
            ingredient_text=ingredient_text,
            current_user=current_user,
            session_factory=session_factory,
            input_type="manual_text",
            product_name=product_name,
        )

    st.divider()
    with st.expander("B. Optional Nutrition Facts", expanded=False):
        render_nutrition_facts_editor(
            current_user=current_user,
            session_factory=session_factory,
            input_type="manual_text",
            product_name=product_name,
        )


def render_auth_pages(session_factory: sessionmaker[Session]) -> None:
    """Render clean Login and Register views for unauthenticated visitors."""
    left_pad, center_col, right_pad = st.columns([1.0, 2.2, 1.0])
    with center_col:
        login_tab, register_tab = st.tabs(["Login", "Register"])

        with login_tab:
            st.subheader("Sign In to NutriScan")
            st.caption("Access your personal dietary profile, allergies, and label analyzer.")
            with st.form("login_form", clear_on_submit=False):
                login_email = st.text_input("Email Address", placeholder="you@example.com")
                login_password = st.text_input("Password", type="password")
                submitted = st.form_submit_button(
                    "Sign In",
                    type="primary",
                    use_container_width=True,
                )

            if submitted:
                try:
                    user = authenticate_user(
                        session_factory=session_factory,
                        email=login_email,
                        password=login_password,
                    )
                    login_session(st.session_state, user)
                    st.rerun()
                except InvalidCredentialsError as exc:
                    st.error(str(exc))
                except Exception as exc:
                    st.error(f"Sign-in failed due to an unexpected error: {exc}")

        with register_tab:
            st.subheader("Create Your NutriScan Account")
            st.caption("Your allergies, dietary restrictions, and scan history remain private to your account.")
            with st.form("register_form", clear_on_submit=False):
                reg_name = st.text_input("Full Name", placeholder="Jane Doe")
                reg_email = st.text_input("Email Address", placeholder="you@example.com")
                reg_password = st.text_input(
                    "Password",
                    type="password",
                    help="At least 8 characters.",
                )
                reg_confirm = st.text_input("Confirm Password", type="password")
                reg_submitted = st.form_submit_button(
                    "Create Account",
                    type="primary",
                    use_container_width=True,
                )

            if reg_submitted:
                if reg_password != reg_confirm:
                    st.error("Passwords do not match.")
                else:
                    try:
                        user = register_user(
                            session_factory=session_factory,
                            name=reg_name,
                            email=reg_email,
                            password=reg_password,
                        )
                        login_session(st.session_state, user)
                        st.rerun()
                    except DuplicateEmailError as exc:
                        st.error(str(exc))
                    except AuthenticationError as exc:
                        st.warning(str(exc))
                    except Exception as exc:
                        st.error(f"Registration failed due to an unexpected error: {exc}")


def render_personal_dashboard(
    current_user: UserRecord,
    session_factory: sessionmaker[Session],
) -> None:
    """Render a compact personal overview dashboard without duplicating Profile or History pages."""
    profile = get_user_profile(session_factory, current_user.user_id)
    allergies = list_user_allergies(session_factory, current_user.user_id)
    restrictions = list_user_restrictions(session_factory, current_user.user_id)
    history = list_user_analysis_history(session_factory, current_user.user_id, limit=500)

    st.subheader(f"Welcome, {current_user.name}")
    st.caption(f"Account: `{current_user.email}`")

    k1, k2, k3, k4 = st.columns(4)
    k1.metric(
        "Dietary Preference",
        (profile.dietary_preference if profile and profile.dietary_preference else "Not set"),
    )
    k2.metric("Registered Allergies", str(len(allergies)))
    k3.metric("Dietary Restrictions", str(len(restrictions)))
    k4.metric("Saved Analyses", str(len(history)))

    action_col1, action_col2, action_col3, _ = st.columns([1.3, 1.3, 1.3, 1.5])
    action_col1.button(
        "Analyse Food Label",
        type="primary",
        use_container_width=True,
        key="dash_goto_analyzer",
        on_click=_navigate_to,
        args=(NAV_ANALYZER,),
    )
    action_col2.button(
        "Manage Profile",
        use_container_width=True,
        key="dash_goto_profile",
        on_click=_navigate_to,
        args=(NAV_PROFILE,),
    )
    action_col3.button(
        "View History",
        use_container_width=True,
        key="dash_goto_history",
        on_click=_navigate_to,
        args=(NAV_HISTORY,),
    )

    has_profile_setup = bool(
        (profile and (profile.dietary_preference or profile.nutritional_goal))
        or allergies
        or restrictions
    )
    if not has_profile_setup:
        _render_status_row(
            "blue",
            "Profile Incomplete",
            "Add your allergies, dietary restrictions, and nutritional goal under Profile & Dietary Preferences for personalized checks.",
        )

    st.divider()
    st.markdown("#### Recent Five Analyses")
    if history:
        for item in history[:5]:
            try:
                parsed = json.loads(item.analysis_result)
                detected = parsed.get("predicted_categories", [])
                suitability = (
                    parsed.get("personalized_assessment", {}).get("overall_suitability")
                    or "Not recorded"
                )
            except Exception:
                detected = []
                suitability = "Not recorded"

            tone = {
                SUITABILITY_CONFLICT: "red",
                SUITABILITY_CAUTION: "amber",
                SUITABILITY_INSUFFICIENT: "blue",
                SUITABILITY_SUITABLE: "green",
            }.get(suitability, "blue")
            label_title = item.product_name or "Untitled Food Label"
            src_label = _format_input_source_label(item.input_type)
            summary_msg = (
                f"{src_label} | {item.created_at.strftime('%Y-%m-%d %H:%M')} | "
                f"Suitability: {suitability} | Additives detected: {len(detected)}"
            )
            _render_status_row(tone, label_title, summary_msg)
        st.caption("Open **Analysis History** or click **View History** above to inspect complete saved records.")
    else:
        _render_status_row(
            "blue",
            "No Saved Analyses",
            "Run your first scan under Analyze Food Label to see recent activity here.",
        )


def _format_input_source_label(input_type: str) -> str:
    """Format persisted input_type into clear user-facing source labels."""
    return {
        "product_dataset": "Dataset",
        "image_ocr": "Uploaded Label OCR",
        "manual_text": "Manual Text Input",
    }.get(input_type, input_type)


def _format_evidence_suffix(finding_dict: dict[str, Any]) -> str:
    ev = str(finding_dict.get("evidence_type") or "").strip()
    return f" [{ev}]" if ev else ""


def render_analysis_history_page(
    current_user: UserRecord,
    session_factory: sessionmaker[Session],
) -> None:
    """Render Stage 5: full user-scoped Analysis History with six collapsible sections."""
    st.subheader("Stage 5: Analysis History")
    st.caption(
        f"Saved food-label analyses for `{current_user.email}`. "
        "Every section below displays exact saved snapshot data for the selected scan."
    )

    history = list_user_analysis_history(session_factory, current_user.user_id, limit=500)
    if not history:
        st.info(
            "You have no saved analyses yet. Open **Analyze Food Label** to upload a "
            "food label image or search the product dataset."
        )
        return

    option_labels = [
        f"#{item.analysis_id} — {item.product_name or 'Untitled Food Label'} "
        f"({item.created_at.strftime('%Y-%m-%d %H:%M UTC')})"
        for item in history
    ]
    label_to_record = dict(zip(option_labels, history))
    selected_label = st.selectbox(
        "Select an analysis record to inspect",
        options=option_labels,
        key="history_record_selector",
    )
    selected = label_to_record[selected_label]

    try:
        payload = json.loads(selected.analysis_result)
    except Exception:
        payload = {}

    assessment_dict = payload.get("personalized_assessment") or {}
    rec_dict = payload.get("consumption_recommendation") or {}
    src_label = _format_input_source_label(selected.input_type)

    st.divider()
    h1, h2, h3, h4 = st.columns(4)
    h1.metric("Product", selected.product_name or "Untitled")
    h2.metric("Data Source", src_label)
    h3.metric("Timestamp", selected.created_at.strftime("%Y-%m-%d %H:%M"))
    h4.metric(
        "Overall Suitability",
        assessment_dict.get("overall_suitability") or "Not recorded",
    )

    # 1. Product details and provenance
    with st.expander("1. Product Details and Provenance", expanded=False):
        meta = payload.get("product_metadata") or {}
        st.markdown(f"- **Analysis ID:** `#{selected.analysis_id}`")
        st.markdown(f"- **Product Name:** {selected.product_name or 'Untitled'}")
        st.markdown(f"- **Data Source:** {meta.get('source_label') or src_label}")
        if meta.get("brands"):
            st.markdown(f"- **Brand:** {meta['brands']}")
        if meta.get("code"):
            st.markdown(f"- **Barcode:** {meta['code']}")
        if meta.get("quantity"):
            st.markdown(f"- **Pack Quantity:** {meta['quantity']}")
        st.markdown(f"- **Recorded At:** {selected.created_at.strftime('%Y-%m-%d %H:%M:%S UTC')}")

    # 2. Ingredients and allergen declaration
    with st.expander("2. Ingredients and Allergen Declaration", expanded=False):
        orig_ing = payload.get("original_extracted_ingredients")
        conf_ing = payload.get("confirmed_ingredients") or selected.extracted_ingredients
        if orig_ing and orig_ing != conf_ing:
            st.markdown(f"**Original {src_label} Ingredients:**")
            st.text(orig_ing)
        st.markdown("**Confirmed Ingredient Text:**")
        st.text(conf_ing)

        allergen_decl = payload.get("allergen_declaration") or ""
        if allergen_decl:
            _render_status_row("blue", f"{src_label} Allergen Declaration", allergen_decl)
        else:
            st.caption(f"{src_label} Allergen Declaration: None recorded separately.")

    # 3. AI additive predictions
    with st.expander("3. AI Additive Predictions", expanded=False):
        preds = payload.get("predicted_categories") or []
        threshold = payload.get("threshold", DEFAULT_THRESHOLD)
        st.caption(
            f"Multi-label DistilBERT predictions (threshold {float(threshold):.2f}; "
            "technological roles only, not safety or toxicity ratings)."
        )
        if preds:
            pred_rows = [
                {
                    "Category": p.get("display_name", p.get("key", "")),
                    "Label Key": p.get("key", ""),
                    "Confidence (%)": f"{float(p.get('confidence', 0.0)) * 100:.2f}%",
                }
                for p in preds
            ]
            st.dataframe(pd.DataFrame(pred_rows), use_container_width=True, hide_index=True)
        else:
            st.info("No additive functional categories crossed the 0.50 threshold.")

    # 4. Saved Nutrition Facts
    with st.expander("4. Saved Nutrition Facts", expanded=False):
        ext_nf = payload.get("extracted_nutrition_facts")
        conf_nf = payload.get("confirmed_nutrition_facts") or payload.get("nutrition_facts")
        if conf_nf or ext_nf:
            nf_ref = conf_nf or ext_nf
            st.caption(
                f"Serving Size: {nf_ref.get('serving_size') or 'Unavailable'} | "
                f"Basis: {str(nf_ref.get('value_basis', 'unknown')).replace('_', ' ')} | "
                f"Confirmed: {'Yes' if nf_ref.get('is_confirmed') else 'No'}"
            )
            nf_keys = (
                ("Calories (kcal)", "calories"),
                ("Total Fat (g)", "total_fat_g"),
                ("Saturated Fat (g)", "saturated_fat_g"),
                ("Trans Fat (g)", "trans_fat_g"),
                ("Cholesterol (mg)", "cholesterol_mg"),
                ("Sodium (mg)", "sodium_mg"),
                ("Total Carbs (g)", "total_carbohydrates_g"),
                ("Dietary Fiber (g)", "fiber_g"),
                ("Total Sugars (g)", "total_sugar_g"),
                ("Added Sugars (g)", "added_sugar_g"),
                ("Protein (g)", "protein_g"),
            )
            nf_table = [
                {
                    "Nutrient": label,
                    "Extracted": (
                        _format_nutrient_str(float(ext_nf.get(field)))
                        if ext_nf and ext_nf.get(field) is not None
                        else "Unavailable"
                    ),
                    "Confirmed": (
                        _format_nutrient_str(float(conf_nf.get(field)))
                        if conf_nf and conf_nf.get(field) is not None
                        else "Unavailable"
                    ),
                }
                for label, field in nf_keys
            ]
            st.dataframe(pd.DataFrame(nf_table), use_container_width=True, hide_index=True)
        else:
            st.caption("No Nutrition Facts were recorded for this analysis.")

    # 5. Personalized assessment
    with st.expander("5. Personalized Assessment", expanded=False):
        if assessment_dict:
            st.markdown(f"**Summary:** {assessment_dict.get('overall_summary', '')}")
            for af in assessment_dict.get("allergy_findings", []):
                ev_suffix = _format_evidence_suffix(af)
                st.markdown(
                    f"- **Allergy ({af.get('allergen_name')} - {af.get('severity')}):** "
                    f"{af.get('status')}{ev_suffix} — {af.get('reason')}"
                )
            for df_item in assessment_dict.get("restriction_findings", []):
                ev_suffix = _format_evidence_suffix(df_item)
                st.markdown(
                    f"- **Restriction ({df_item.get('rule_name')}):** "
                    f"{df_item.get('status')}{ev_suffix} — {df_item.get('reason')}"
                )
            pf = assessment_dict.get("preference_finding")
            if pf:
                ev_suffix = _format_evidence_suffix(pf)
                st.markdown(
                    f"- **Dietary Preference ({pf.get('rule_name')}):** "
                    f"{pf.get('status')}{ev_suffix} — {pf.get('reason')}"
                )
            gf = assessment_dict.get("nutritional_goal_finding") or {}
            if gf:
                st.markdown(
                    f"- **Nutritional Goal ({gf.get('goal_name')}):** "
                    f"{gf.get('status')} — {gf.get('reason')}"
                )
            uncertainties = assessment_dict.get("uncertainties") or []
            if uncertainties:
                st.markdown("**Uncertainties & Missing Information:**")
                for u in uncertainties:
                    st.markdown(f"- {u}")
        else:
            st.caption("No personalized assessment details recorded for this entry.")

    # 6. Consumption recommendation
    with st.expander("6. Consumption Recommendation", expanded=False):
        if rec_dict:
            st.markdown(
                f"- **Decision:** {rec_dict.get('decision', 'Not recorded')} "
                f"({rec_dict.get('can_consume', '')})\n"
                f"- **Suggested Quantity:** {rec_dict.get('suggested_quantity') or 'Withheld / Unavailable'}\n"
                f"- **Calories for Suggested Quantity:** "
                f"{rec_dict.get('calories_for_suggested_quantity') if rec_dict.get('calories_for_suggested_quantity') is not None else 'Unavailable'}"
            )
            if rec_dict.get("nutritional_considerations"):
                st.markdown("**Considerations:**")
                for note in rec_dict["nutritional_considerations"]:
                    st.markdown(f"- {note}")
            if rec_dict.get("allergy_and_dietary_warnings"):
                st.markdown("**Allergy & Dietary Warnings:**")
                for warn in rec_dict["allergy_and_dietary_warnings"]:
                    st.markdown(f"- {warn}")
            if rec_dict.get("reasoning"):
                st.markdown("**Reasoning:**")
                for reason in rec_dict["reasoning"]:
                    st.markdown(f"- {reason}")
        else:
            st.caption("No consumption recommendation recorded for this entry.")


def _invalidate_profile_assessment_cache() -> None:
    """Clear stale assessment/recommendation whenever profile, allergies, or restrictions change."""
    st.session_state["last_assessment"] = None
    st.session_state["last_recommendation"] = None
    st.session_state["last_profile_fingerprint"] = None


def _update_allergy_cb(
    session_factory: sessionmaker[Session],
    user_id: int,
    allergy_id: int,
) -> None:
    """Safely update an allergy entry inside a button callback without post-render rerun."""
    edit_name = str(st.session_state.get(f"edit_allergy_name_{allergy_id}", ""))
    edit_sev = str(st.session_state.get(f"edit_allergy_sev_{allergy_id}", "Moderate"))
    try:
        update_user_allergy(
            session_factory=session_factory,
            user_id=user_id,
            allergy_id=allergy_id,
            allergen_name=edit_name,
            severity=edit_sev,
        )
        _invalidate_profile_assessment_cache()
        st.session_state["profile_feedback"] = ("success", "Allergy updated.")
    except (ValueError, LookupError) as exc:
        st.session_state["profile_feedback"] = ("warning", str(exc))


def _delete_allergy_cb(
    session_factory: sessionmaker[Session],
    user_id: int,
    allergy_id: int,
) -> None:
    """Safely delete an allergy entry inside a button callback."""
    delete_user_allergy(
        session_factory=session_factory,
        user_id=user_id,
        allergy_id=allergy_id,
    )
    _invalidate_profile_assessment_cache()
    st.session_state["profile_feedback"] = ("info", "Allergy removed.")


def _update_restriction_cb(
    session_factory: sessionmaker[Session],
    user_id: int,
    restriction_id: int,
) -> None:
    """Safely update a dietary restriction inside a button callback."""
    edit_res = str(st.session_state.get(f"edit_res_name_{restriction_id}", ""))
    try:
        update_user_restriction(
            session_factory=session_factory,
            user_id=user_id,
            restriction_id=restriction_id,
            restriction_name=edit_res,
        )
        _invalidate_profile_assessment_cache()
        st.session_state["profile_feedback"] = ("success", "Dietary restriction updated.")
    except (ValueError, LookupError) as exc:
        st.session_state["profile_feedback"] = ("warning", str(exc))


def _delete_restriction_cb(
    session_factory: sessionmaker[Session],
    user_id: int,
    restriction_id: int,
) -> None:
    """Safely delete a dietary restriction inside a button callback."""
    delete_user_restriction(
        session_factory=session_factory,
        user_id=user_id,
        restriction_id=restriction_id,
    )
    _invalidate_profile_assessment_cache()
    st.session_state["profile_feedback"] = ("info", "Dietary restriction removed.")


def render_profile_management(
    current_user: UserRecord,
    session_factory: sessionmaker[Session],
) -> None:
    """Render user profile editor and full CRUD controls for allergies and restrictions."""
    st.subheader("Profile, Allergies & Dietary Restrictions")
    st.caption(f"Changes apply exclusively to your account (`{current_user.email}`).")

    feedback = st.session_state.pop("profile_feedback", None)
    if feedback:
        kind, msg = feedback
        if kind == "success":
            st.success(msg)
        elif kind == "warning":
            st.warning(msg)
        else:
            st.info(msg)

    profile = get_user_profile(session_factory, current_user.user_id)
    current_pref = (
        profile.dietary_preference
        if profile and profile.dietary_preference in DIETARY_PREFERENCES
        else "None / General"
    )
    pref_index = DIETARY_PREFERENCES.index(current_pref)

    with st.form("profile_form"):
        st.markdown("#### Personal Profile")
        col1, col2 = st.columns(2)
        with col1:
            dob_val = st.date_input(
                "Date of Birth",
                value=profile.date_of_birth if profile else None,
                min_value=date(1900, 1, 1),
                max_value=date.today(),
            )
            dietary_pref = st.selectbox(
                "Dietary Preference",
                options=DIETARY_PREFERENCES,
                index=pref_index,
            )
        with col2:
            nutritional_goal = st.text_input(
                "Nutritional Goal",
                value=profile.nutritional_goal if profile else "",
                placeholder="e.g., Reduce artificial preservatives, Balanced diet",
            )

        save_profile = st.form_submit_button("Save Profile", type="primary")
        if save_profile:
            try:
                upsert_user_profile(
                    session_factory=session_factory,
                    user_id=current_user.user_id,
                    date_of_birth=dob_val,
                    dietary_preference=dietary_pref,
                    nutritional_goal=nutritional_goal,
                )
                _invalidate_profile_assessment_cache()
                st.success("Profile updated.")
            except ValueError as exc:
                st.warning(str(exc))

    st.divider()
    allergy_col, restriction_col = st.columns(2, gap="large")

    with allergy_col:
        st.markdown("#### Allergies")
        with st.form("add_allergy_form", clear_on_submit=True):
            new_allergen = st.text_input(
                "Add Allergen",
                placeholder="e.g., Peanuts, Soy, Milk, Wheat",
            )
            new_severity = st.selectbox(
                "Severity",
                options=ALLOWED_ALLERGY_SEVERITIES,
                index=1,
            )
            add_allergy_btn = st.form_submit_button("Add Allergy", use_container_width=True)

        if add_allergy_btn:
            try:
                add_user_allergy(
                    session_factory=session_factory,
                    user_id=current_user.user_id,
                    allergen_name=new_allergen,
                    severity=new_severity,
                )
                _invalidate_profile_assessment_cache()
                st.success(f"Added allergy '{new_allergen.strip()}'.")
            except ValueError as exc:
                st.warning(str(exc))

        allergies = list_user_allergies(session_factory, current_user.user_id)
        if not allergies:
            st.caption("No allergy entries yet.")
        for entry in allergies:
            with st.expander(
                f"{entry.allergen_name} ({entry.severity})",
                expanded=False,
            ):
                st.text_input(
                    "Allergen Name",
                    value=entry.allergen_name,
                    key=f"edit_allergy_name_{entry.allergy_id}",
                )
                sev_idx = (
                    ALLOWED_ALLERGY_SEVERITIES.index(entry.severity)
                    if entry.severity in ALLOWED_ALLERGY_SEVERITIES
                    else 1
                )
                st.selectbox(
                    "Severity",
                    options=ALLOWED_ALLERGY_SEVERITIES,
                    index=sev_idx,
                    key=f"edit_allergy_sev_{entry.allergy_id}",
                )
                c1, c2 = st.columns(2)
                c1.button(
                    "Save",
                    key=f"save_allergy_{entry.allergy_id}",
                    use_container_width=True,
                    on_click=_update_allergy_cb,
                    args=(session_factory, current_user.user_id, entry.allergy_id),
                )
                c2.button(
                    "Delete",
                    key=f"del_allergy_{entry.allergy_id}",
                    use_container_width=True,
                    on_click=_delete_allergy_cb,
                    args=(session_factory, current_user.user_id, entry.allergy_id),
                )

    with restriction_col:
        st.markdown("#### Dietary Restrictions")
        with st.form("add_restriction_form", clear_on_submit=True):
            new_restriction = st.text_input(
                "Add Dietary Restriction",
                placeholder="e.g., No artificial sweeteners, Lactose-free",
            )
            add_restriction_btn = st.form_submit_button(
                "Add Restriction",
                use_container_width=True,
            )

        if add_restriction_btn:
            try:
                add_user_restriction(
                    session_factory=session_factory,
                    user_id=current_user.user_id,
                    restriction_name=new_restriction,
                )
                _invalidate_profile_assessment_cache()
                st.success(f"Added restriction '{new_restriction.strip()}'.")
            except ValueError as exc:
                st.warning(str(exc))

        restrictions = list_user_restrictions(session_factory, current_user.user_id)
        if not restrictions:
            st.caption("No dietary restrictions yet.")
        for entry in restrictions:
            display_restriction = _normalize_restriction_display_name(entry.restriction_name)
            with st.expander(display_restriction, expanded=False):
                st.text_input(
                    "Restriction Name",
                    value=display_restriction,
                    key=f"edit_res_name_{entry.restriction_id}",
                )
                c1, c2 = st.columns(2)
                c1.button(
                    "Save",
                    key=f"save_res_{entry.restriction_id}",
                    use_container_width=True,
                    on_click=_update_restriction_cb,
                    args=(session_factory, current_user.user_id, entry.restriction_id),
                )
                c2.button(
                    "Delete",
                    key=f"del_res_{entry.restriction_id}",
                    use_container_width=True,
                    on_click=_delete_restriction_cb,
                    args=(session_factory, current_user.user_id, entry.restriction_id),
                )


def _mode_to_code(input_mode_label: str) -> str:
    if input_mode_label == INPUT_MODE_IMAGE:
        return "image_ocr"
    if input_mode_label == INPUT_MODE_SEARCH:
        return "product_dataset"
    return "manual_text"


def _compute_profile_fingerprint(
    session_factory: sessionmaker[Session],
    user_id: int,
) -> str:
    """Fingerprint active user ID, profile preference/goal, allergies, and restrictions."""
    profile = get_user_profile(session_factory, user_id)
    allergies = list_user_allergies(session_factory, user_id)
    restrictions = list_user_restrictions(session_factory, user_id)
    payload = {
        "user_id": user_id,
        "pref": (profile.dietary_preference or "").strip().lower() if profile else "",
        "goal": (profile.nutritional_goal or "").strip().lower() if profile else "",
        "allergies": sorted(
            (a.allergen_name.strip().lower(), a.severity.strip().lower()) for a in allergies
        ),
        "restrictions": sorted(r.restriction_name.strip().lower() for r in restrictions),
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()


def _compute_analysis_fingerprint(
    input_type: str,
    ingredient_text: str,
) -> str:
    """Fingerprint active product + ingredients to invalidate stale downstream outputs."""
    product_key = ""
    if input_type == "product_dataset":
        prod: ProductRecord | None = st.session_state.get("selected_dataset_product")
        if prod is not None:
            product_key = f"{prod.code}|{prod.product_name}|{prod.quantity}"
    elif input_type == "image_ocr":
        product_key = str(st.session_state.get("ocr_file_hash") or "")
    norm_ing = re.sub(r"\s+", " ", (ingredient_text or "").strip())
    raw = f"{input_type}||{product_key}||{norm_ing}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _save_mode_nutrition_snapshot(mode_code: str) -> None:
    """Persist the current mode's editable Nutrition Facts independently in session state."""
    snapshots = dict(st.session_state.get("mode_nutrition_snapshots") or {})
    snapshots[mode_code] = {
        "nutrition_extraction": st.session_state.get("nutrition_extraction"),
        "confirmed_nutrition_facts": st.session_state.get("confirmed_nutrition_facts"),
        "nut_value_basis": st.session_state.get("nut_value_basis", "Unknown"),
        "nut_serving_size": st.session_state.get("nut_serving_size", ""),
        "fields": {k: st.session_state.get(f"nut_field_{k}", "") for k in NUTRIENT_FIELD_ORDER},
        "units": {
            k: st.session_state.get(f"nut_unit_{k}", DEFAULT_NUTRIENT_UNITS[k])
            for k in NUTRIENT_FIELD_ORDER
        },
    }
    st.session_state["mode_nutrition_snapshots"] = snapshots


def _restore_mode_nutrition_snapshot(mode_code: str) -> bool:
    """Restore an existing nutrition snapshot for ``mode_code`` if available."""
    snapshots = st.session_state.get("mode_nutrition_snapshots") or {}
    snap = snapshots.get(mode_code)
    if not snap:
        return False
    st.session_state["nutrition_extraction"] = snap.get("nutrition_extraction")
    st.session_state["confirmed_nutrition_facts"] = snap.get("confirmed_nutrition_facts")
    st.session_state["nut_value_basis"] = snap.get("nut_value_basis", "Unknown")
    st.session_state["nut_serving_size"] = snap.get("nut_serving_size", "")
    fields = snap.get("fields") or {}
    units = snap.get("units") or {}
    for k in NUTRIENT_FIELD_ORDER:
        st.session_state[f"nut_field_{k}"] = fields.get(k, "")
        st.session_state[f"nut_unit_{k}"] = units.get(k, DEFAULT_NUTRIENT_UNITS[k])
    return True


def _on_input_mode_change() -> None:
    """Isolate predictions, assessments, recommendations, and per-mode nutrition across modes."""
    prev_mode_code = str(st.session_state.get("last_nutrition_source_mode") or "")
    new_mode_label = st.session_state.get("input_mode", INPUT_MODE_IMAGE)
    new_mode_code = _mode_to_code(new_mode_label)
    if prev_mode_code and prev_mode_code != new_mode_code:
        _save_mode_nutrition_snapshot(prev_mode_code)

    st.session_state["last_prediction"] = None
    st.session_state["last_assessment"] = None
    st.session_state["last_recommendation"] = None
    st.session_state["last_analysis_id"] = None
    st.session_state["last_saved_signature"] = None
    st.session_state["last_analyzed_fingerprint"] = None
    st.session_state["last_nutrition_source_mode"] = new_mode_code

    if new_mode_code == "image_ocr":
        if not _restore_mode_nutrition_snapshot("image_ocr"):
            ocr_nut: NutritionExtractionResult | None = st.session_state.get(
                "ocr_nutrition_extraction"
            )
            if ocr_nut is not None:
                _populate_nutrition_editor_from_extraction(ocr_nut)
            else:
                _clear_nutrition_editor_state()
    elif new_mode_code == "product_dataset":
        confirmed_prod: ProductRecord | None = st.session_state.get(
            "selected_dataset_product"
        )
        if not _restore_mode_nutrition_snapshot("product_dataset"):
            if st.session_state.get("dataset_product_confirmed") and confirmed_prod is not None:
                _populate_nutrition_editor_from_facts(confirmed_prod.nutrition_facts)
            else:
                _clear_nutrition_editor_state()
    else:
        if not _restore_mode_nutrition_snapshot("manual_text"):
            _clear_nutrition_editor_state()


def _switch_input_mode_callback(target_mode: str) -> None:
    """Safely switch input mode inside a button callback and isolate state."""
    st.session_state["input_mode"] = target_mode
    _on_input_mode_change()


def _ocr_to_dataset_fallback_callback() -> None:
    """Search the product dataset from unclear/failed OCR inputs and switch to lookup view."""
    fallback_prod = str(st.session_state.get("ocr_fallback_product_name", "")).strip()
    if not fallback_prod:
        fallback_prod = str(st.session_state.get("last_product_name", "")).strip()
    fallback_brand = str(st.session_state.get("ocr_fallback_brand_name", "")).strip()

    if not fallback_prod and not fallback_brand:
        st.session_state["ocr_fallback_error"] = (
            "Please enter a product name or brand before searching the dataset."
        )
        return

    st.session_state["ocr_fallback_error"] = None
    try:
        dataset_df = get_cached_product_dataset()
        lookup_result = lookup_products(
            dataset_df,
            product_name=fallback_prod,
            brand_name=fallback_brand,
            limit=25,
        )
    except DatasetLoadError as exc:
        st.session_state["ocr_fallback_error"] = f"Unable to load the product dataset: {exc}"
        return

    st.session_state["product_search_error"] = None
    st.session_state["product_search_query"] = fallback_prod
    st.session_state["product_brand_query"] = fallback_brand
    st.session_state["product_lookup_result"] = lookup_result
    st.session_state["product_search_results"] = [
        m.record for m in lookup_result.matches
    ]
    st.session_state["selected_dataset_key"] = (
        _dataset_match_option_key(lookup_result.matches[0], 0)
        if lookup_result.matches
        else None
    )
    st.session_state.pop("dataset_variant_selector", None)
    _save_mode_nutrition_snapshot("image_ocr")
    _reset_dataset_confirmation_state()
    st.session_state["last_nutrition_source_mode"] = "product_dataset"
    st.session_state["input_mode"] = INPUT_MODE_SEARCH


def _dataset_match_option_key(match: ProductMatch, index: int) -> str:
    """Create a unique, readable selector label with match label, barcode, variant, and availability."""
    product = match.record
    pct = int(round(match.similarity_score * 100))
    if match.match_label:
        badge = (
            match.match_label
            if match.match_type == "exact" and not match.barcode_mismatch
            else f"{match.match_label} ({pct}%)"
        )
    elif match.match_type == "exact" and match.variant_verified and not match.barcode_mismatch:
        badge = "Exact Barcode Match"
    elif match.match_type == "partial":
        badge = (
            f"Brand Candidate ({pct}%)"
            if match.matched_on == "brand_generic"
            else f"Approximate Product-Name Match ({pct}%)"
        )
    else:
        badge = f"Approximate Fuzzy Match ({pct}%)"

    parts = [f"[{badge}] {product.display_title()}"]
    if match.barcode_mismatch:
        parts.append("Barcode Differs")
    elif not match.variant_verified:
        parts.append("Variant Unverified")
    parts.append(
        "Ingredients: Valid" if product.has_ingredients else "Ingredients: Unavailable/Invalid"
    )
    parts.append("Nutrition: Yes" if product.has_nutrition else "Nutrition: Missing")
    return f"{index + 1}. " + " | ".join(parts)


def _confirm_dataset_product(product: ProductRecord) -> None:
    """Load confirmed dataset product ingredients and Nutrition Facts into session state."""
    st.session_state["dataset_product_confirmed"] = True
    st.session_state["selected_dataset_product"] = product
    st.session_state["dataset_ingredients_text"] = product.ingredients_text
    st.session_state["last_prediction"] = None
    st.session_state["last_assessment"] = None
    st.session_state["last_recommendation"] = None
    st.session_state["last_analysis_id"] = None
    st.session_state["last_saved_signature"] = None
    st.session_state["last_analyzed_fingerprint"] = None
    _populate_nutrition_editor_from_facts(product.nutrition_facts)
    _save_mode_nutrition_snapshot("product_dataset")


def _reset_dataset_confirmation_state() -> None:
    """Clear previously confirmed product data before a new product is confirmed."""
    st.session_state["dataset_product_confirmed"] = False
    st.session_state["selected_dataset_product"] = None
    st.session_state["dataset_ingredients_text"] = ""
    st.session_state["last_prediction"] = None
    st.session_state["last_assessment"] = None
    st.session_state["last_recommendation"] = None
    st.session_state["last_analysis_id"] = None
    st.session_state["last_saved_signature"] = None
    st.session_state["last_analyzed_fingerprint"] = None
    _clear_nutrition_editor_state()
    _save_mode_nutrition_snapshot("product_dataset")


def render_product_search_workflow(
    current_user: UserRecord,
    session_factory: sessionmaker[Session],
    product_name: str,
) -> None:
    """Render Stage 1 & Stage 2 for Open Food Facts India dataset product search."""
    try:
        dataset_df = get_cached_product_dataset()
    except DatasetLoadError as exc:
        st.error(
            f"Unable to load the product dataset: {exc}\n\n"
            "You can still use **Upload Food Label Image (OCR)** or **Manual Text Input**."
        )
        return

    name_col, brand_col, btn_col = st.columns([2.2, 1.5, 1.0])
    with name_col:
        query_text = st.text_input(
            "Product Name *",
            key="product_search_query",
            placeholder="Product name (e.g., Lay's Magic Masala, Oreo)...",
        )
    with brand_col:
        brand_text = st.text_input(
            "Brand Name (optional)",
            key="product_brand_query",
            placeholder="Brand (e.g., Lay's, Nestle, Cadbury)...",
        )
    with btn_col:
        st.markdown("<div style='height: 1.75rem;'></div>", unsafe_allow_html=True)
        search_clicked = st.button(
            "Search Product",
            type="primary",
            use_container_width=True,
            key="product_search_btn",
        )

    if search_clicked:
        cleaned_prod = (query_text or "").strip()
        cleaned_brand = (brand_text or "").strip()
        if not cleaned_prod and not cleaned_brand:
            st.session_state["product_search_error"] = (
                "Enter a Product Name to search the dataset."
            )
            st.session_state["product_lookup_result"] = None
            st.session_state["product_search_results"] = None
            st.session_state["selected_dataset_key"] = None
            st.session_state.pop("dataset_variant_selector", None)
            _reset_dataset_confirmation_state()
        else:
            st.session_state["product_search_error"] = None
            lookup_result = lookup_products(
                dataset_df,
                product_name=cleaned_prod,
                brand_name=cleaned_brand,
                limit=25,
            )
            st.session_state["product_lookup_result"] = lookup_result
            st.session_state["product_search_results"] = [
                m.record for m in lookup_result.matches
            ]
            st.session_state["selected_dataset_key"] = (
                _dataset_match_option_key(lookup_result.matches[0], 0)
                if lookup_result.matches
                else None
            )
            st.session_state.pop("dataset_variant_selector", None)
            _reset_dataset_confirmation_state()

    if st.session_state.get("product_search_error"):
        st.warning(st.session_state["product_search_error"])

    lookup_result: ProductLookupResult | None = st.session_state.get("product_lookup_result")
    if lookup_result is None:
        return

    if not lookup_result.matches:
        st.warning("Product not found in the available dataset.")
        st.caption(
            "No reliable dataset record matched your query. Do not guess product contents — "
            "switch to image upload or manual ingredient entry below:"
        )
        fb_col1, fb_col2, _ = st.columns([1.6, 1.6, 2.0])
        fb_col1.button(
            "Switch to Upload Food Label Image (OCR)",
            use_container_width=True,
            key="dataset_fallback_ocr_btn",
            on_click=_switch_input_mode_callback,
            args=(INPUT_MODE_IMAGE,),
        )
        fb_col2.button(
            "Switch to Manual Text Input",
            use_container_width=True,
            key="dataset_fallback_manual_btn",
            on_click=_switch_input_mode_callback,
            args=(INPUT_MODE_MANUAL,),
        )
        return

    if lookup_result.has_fuzzy_only:
        st.caption(f"Approximate fuzzy matches ({len(lookup_result.matches)}) — verify selected product details.")

    option_map = {
        _dataset_match_option_key(item, idx): item
        for idx, item in enumerate(lookup_result.matches)
    }
    option_keys = list(option_map.keys())
    current_key = st.session_state.get("selected_dataset_key")
    default_idx = option_keys.index(current_key) if current_key in option_keys else 0

    chosen_key = st.selectbox(
        "Matching Dataset Products (Select One)",
        options=option_keys,
        index=default_idx,
        key="dataset_variant_selector",
    )

    if chosen_key != st.session_state.get("selected_dataset_key"):
        st.session_state["selected_dataset_key"] = chosen_key
        _reset_dataset_confirmation_state()

    selected_match = option_map[chosen_key]
    candidate = selected_match.record

    match_badge = selected_match.match_label or selected_match.match_type.title()
    with st.expander("Technical Details & Data Completeness", expanded=False):
        st.markdown(
            f"- **Match Classification:** {match_badge} "
            f"({int(round(selected_match.similarity_score * 100))}% on `{selected_match.matched_on}`)\n"
            f"- **Provenance:** Open Food Facts India Dataset — missing allergen tags never confirm allergen safety.\n"
            f"- **Matched Attributes:** {', '.join(selected_match.matched_attributes) if selected_match.matched_attributes else 'None'}\n"
            f"- **Unavailable Attributes:** {', '.join(selected_match.unavailable_attributes) if selected_match.unavailable_attributes else 'None'}"
        )
        if selected_match.barcode_mismatch:
            st.warning(
                selected_match.variant_warning
                or "Dataset barcode does not match the searched barcode."
            )
        elif not selected_match.variant_verified and selected_match.variant_warning:
            st.info(selected_match.variant_warning)
        if selected_match.rejection_reason:
            st.warning(f"Candidate Note: {selected_match.rejection_reason}")
        if candidate.completeness_warnings:
            st.caption("Data completeness: " + " | ".join(candidate.completeness_warnings))

    info_col, preview_col = st.columns([1.0, 1.45], gap="large")
    with info_col:
        valid_img_bytes = (
            _fetch_valid_product_image_bytes(candidate.image_url)
            if candidate.image_url
            else None
        )
        if valid_img_bytes is not None:
            st.image(
                valid_img_bytes,
                caption=candidate.display_title(),
                width=180,
            )

        st.markdown(f"**Product:** {candidate.product_name or 'Unavailable'}")
        st.markdown(f"**Brand:** {candidate.brands or 'Unavailable'}")
        st.markdown(
            f"**Barcode:** {candidate.code or 'Unavailable'} | "
            f"**Pack:** {candidate.quantity or 'Unavailable'} | "
            f"**Serving:** {candidate.serving_size or 'Unavailable'}"
        )

    with preview_col:
        st.markdown(
            f"- **Ingredients Available:** {'Yes (Validated)' if candidate.has_ingredients else 'No (Unavailable / Invalid in dataset)'}\n"
            f"- **Nutrition Facts Available:** {'Yes (per 100g)' if candidate.has_nutrition else 'No (Unavailable in dataset)'}"
        )
        if candidate.has_ingredients:
            with st.expander("Raw Dataset Ingredients Text", expanded=False):
                st.text(candidate.ingredients_text)
        else:
            st.error("Ingredient information unavailable or invalid in the selected dataset record.")
            if candidate.raw_ingredients_text:
                with st.expander("Rejected Dataset Ingredients Field", expanded=False):
                    st.text(candidate.raw_ingredients_text)
                    st.caption(f"Rejection reason: {candidate.ingredients_validation_error}")

        if candidate.nutrition_facts is not None and candidate.nutrition_facts.has_any_values():
            nf = candidate.nutrition_facts
            missing_nf = nf.missing_fields()
            with st.expander("Dataset Nutrition Snapshot (per 100g)", expanded=False):
                if missing_nf:
                    st.caption(
                        "Incomplete Nutrition Facts — missing fields marked Unavailable; genuine zeros preserved."
                    )
                snap_rows = [
                    ("Calories", f"{_format_nutrient_str(nf.calories)} kcal" if nf.calories is not None else "Unavailable"),
                    ("Total Fat", f"{_format_nutrient_str(nf.total_fat_g)} g" if nf.total_fat_g is not None else "Unavailable"),
                    ("Saturated Fat", f"{_format_nutrient_str(nf.saturated_fat_g)} g" if nf.saturated_fat_g is not None else "Unavailable"),
                    ("Trans Fat", f"{_format_nutrient_str(nf.trans_fat_g)} g" if nf.trans_fat_g is not None else "Unavailable"),
                    ("Sodium", f"{_format_nutrient_str(nf.sodium_mg)} mg" if nf.sodium_mg is not None else "Unavailable"),
                    ("Total Carbs", f"{_format_nutrient_str(nf.total_carbohydrates_g)} g" if nf.total_carbohydrates_g is not None else "Unavailable"),
                    ("Dietary Fiber", f"{_format_nutrient_str(nf.fiber_g)} g" if nf.fiber_g is not None else "Unavailable"),
                    ("Total Sugars", f"{_format_nutrient_str(nf.total_sugar_g)} g" if nf.total_sugar_g is not None else "Unavailable"),
                    ("Added Sugars", f"{_format_nutrient_str(nf.added_sugar_g)} g" if nf.added_sugar_g is not None else "Unavailable"),
                    ("Protein", f"{_format_nutrient_str(nf.protein_g)} g" if nf.protein_g is not None else "Unavailable"),
                ]
                st.dataframe(
                    pd.DataFrame(snap_rows, columns=["Nutrient (per 100g)", "Dataset Value"]),
                    use_container_width=True,
                    hide_index=True,
                )

        st.button(
            "Confirm Selected Product",
            type="primary",
            use_container_width=True,
            key="dataset_confirm_product_btn",
            on_click=_confirm_dataset_product,
            args=(candidate,),
        )

    confirmed_record: ProductRecord | None = st.session_state.get("selected_dataset_product")
    is_confirmed = bool(
        st.session_state.get("dataset_product_confirmed")
        and confirmed_record is not None
        and confirmed_record.code == candidate.code
        and confirmed_record.product_name == candidate.product_name
    )

    if not is_confirmed:
        return

    st.divider()
    st.markdown("#### Stage 2: Extraction and Verification")
    st.markdown("##### A. Ingredients and Allergen Declaration")
    st.caption(f"**Confirmed Product:** {confirmed_record.display_title()}")
    decl_parts = []
    if confirmed_record.allergens:
        decl_parts.append(f"CONTAINS: {confirmed_record.allergens}")
    if confirmed_record.traces:
        decl_parts.append(f"MAY CONTAIN: {confirmed_record.traces}")
    if decl_parts:
        st.caption("**Allergen / Trace Tags:** " + " | ".join(decl_parts))
    else:
        st.caption("**Allergen / Trace Tags:** Unavailable in dataset (verify package)")

    if not confirmed_record.has_ingredients:
        st.error("Ingredient information unavailable or invalid in the selected dataset record.")
        st.info("Additive classification unavailable — valid ingredient information is required.")

    edited_ingredients = st.text_area(
        "Review and edit dataset product ingredients",
        key="dataset_ingredients_text",
        height=150,
        placeholder=(
            "No valid ingredients found in this dataset entry. Paste verified "
            "ingredients from the package label, select another variant above, or switch to Manual Text Input."
        ),
        label_visibility="collapsed",
    )

    edited_valid, edited_invalid_reason = validate_ingredient_text(edited_ingredients)
    if edited_ingredients.strip() and not edited_valid:
        st.warning(
            f"Ingredient text appears invalid ({edited_invalid_reason}). "
            "Additive classification unavailable — valid ingredient information is required."
        )

    act_col1, act_col2, act_col3 = st.columns([1.4, 1.0, 1.2])
    analyze_clicked = act_col1.button(
        "Analyze Ingredients",
        type="primary",
        use_container_width=True,
        key="dataset_analyze_btn",
        disabled=not edited_valid,
    )
    reset_clicked = act_col2.button(
        "Reset to Dataset Text",
        use_container_width=True,
        key="dataset_reset_btn",
    )
    act_col3.button(
        "Manual Ingredient Input",
        use_container_width=True,
        key="dataset_confirmed_manual_btn",
        on_click=_switch_input_mode_callback,
        args=(INPUT_MODE_MANUAL,),
    )

    if reset_clicked:
        st.session_state["dataset_ingredients_text"] = confirmed_record.ingredients_text
        st.session_state["last_prediction"] = None
        st.session_state["last_assessment"] = None
        st.session_state["last_recommendation"] = None
        st.session_state["last_analysis_id"] = None
        st.session_state["last_saved_signature"] = None
        st.rerun()

    if analyze_clicked:
        if not edited_ingredients.strip():
            st.session_state["last_prediction"] = None
            st.session_state["last_assessment"] = None
            st.session_state["last_recommendation"] = None
            st.session_state["last_saved_signature"] = None
            st.warning(
                "Ingredient text is unavailable or empty for this product record. "
                "Please enter verified ingredients from the package or switch to "
                "Upload Food Label Image (OCR)."
            )
        else:
            effective_name = (product_name or "").strip() or confirmed_record.display_title()
            run_prediction(
                ingredient_text=edited_ingredients,
                current_user=current_user,
                session_factory=session_factory,
                input_type="product_dataset",
                product_name=effective_name,
            )

    if not edited_valid:
        if st.button(
            "Check Safety & Recommendation (Without Additive Classification)",
            use_container_width=True,
            key="dataset_incomplete_recommend_btn",
        ):
            parsed_nf, _ = _parse_nutrition_editor_inputs(
                confirmed=bool(
                    st.session_state.get("confirmed_nutrition_facts")
                    and st.session_state["confirmed_nutrition_facts"].is_confirmed
                ),
                data_source="product_dataset",
            )
            _run_incomplete_safety_assessment_and_recommendation(
                ingredient_text=edited_ingredients,
                current_user=current_user,
                session_factory=session_factory,
                input_type="product_dataset",
                nutrition_facts=parsed_nf,
            )

    st.divider()
    effective_name = (product_name or "").strip() or confirmed_record.display_title()
    render_nutrition_facts_editor(
        current_user=current_user,
        session_factory=session_factory,
        input_type="product_dataset",
        product_name=effective_name,
    )


def render_analyzer_page(
    current_user: UserRecord,
    session_factory: sessionmaker[Session],
) -> None:
    """Render the clean 5-stage Food Analysis workspace (Stages 1–4 inline; Stage 5 in History)."""
    # Stage 1 — Compact active User Profile bar (without duplicating full Profile CRUD)
    profile = get_user_profile(session_factory, current_user.user_id)
    allergies = list_user_allergies(session_factory, current_user.user_id)
    restrictions = list_user_restrictions(session_factory, current_user.user_id)
    pref_val = profile.dietary_preference if profile and profile.dietary_preference else "Not set"
    goal_val = profile.nutritional_goal if profile and profile.nutritional_goal else "Not set"
    allergy_summary = (
        ", ".join(f"{a.allergen_name} ({a.severity})" for a in allergies[:4])
        + (f" +{len(allergies) - 4} more" if len(allergies) > 4 else "")
        if allergies
        else "None"
    )
    rest_summary = (
        ", ".join(r.restriction_name for r in restrictions[:4])
        + (f" +{len(restrictions) - 4} more" if len(restrictions) > 4 else "")
        if restrictions
        else "None"
    )
    p_info_col, p_btn_col = st.columns([4.2, 1.0])
    with p_info_col:
        st.caption(
            f"**Stage 1 — User Profile ({current_user.name}):** "
            f"Preference: {pref_val} | Goal: {goal_val} | "
            f"Allergies: {allergy_summary} | Restrictions: {rest_summary}"
        )
    with p_btn_col:
        st.button(
            "Edit Profile",
            use_container_width=True,
            key="analyzer_goto_profile",
            on_click=_navigate_to,
            args=(NAV_PROFILE,),
        )

    st.divider()
    st.markdown("#### Stage 2: Product Input & Verification")
    product_name = st.text_input(
        "Product Name (optional, saved to your history)",
        key="last_product_name",
        placeholder="e.g., Chocolate Sandwich Cookies",
    )

    st.radio(
        "Choose Input Method",
        options=[INPUT_MODE_SEARCH, INPUT_MODE_IMAGE, INPUT_MODE_MANUAL],
        key="input_mode",
        horizontal=True,
        on_change=_on_input_mode_change,
    )

    active_mode = st.session_state["input_mode"]
    active_code = _mode_to_code(active_mode)
    st.session_state["last_nutrition_source_mode"] = active_code

    if active_mode == INPUT_MODE_SEARCH:
        render_product_search_workflow(
            current_user=current_user,
            session_factory=session_factory,
            product_name=product_name,
        )
        current_ing = str(st.session_state.get("dataset_ingredients_text", ""))
    elif active_mode == INPUT_MODE_IMAGE:
        render_image_ocr_workflow(
            current_user=current_user,
            session_factory=session_factory,
            product_name=product_name,
        )
        current_ing = str(st.session_state.get("ocr_extracted_text", ""))
    else:
        render_manual_input_workflow(
            current_user=current_user,
            session_factory=session_factory,
            product_name=product_name,
        )
        current_ing = str(st.session_state.get("ingredient_input", ""))

    # Invalidate stale Stage 3/4 outputs if product selection or ingredient text changed since analysis.
    expected_fp = _compute_analysis_fingerprint(active_code, current_ing)
    saved_fp = st.session_state.get("last_analyzed_fingerprint")
    has_any_results = bool(
        st.session_state.get("last_prediction") is not None
        or st.session_state.get("last_assessment") is not None
        or st.session_state.get("last_recommendation") is not None
    )
    if has_any_results and saved_fp is not None and saved_fp != expected_fp:
        st.session_state["last_prediction"] = None
        st.session_state["last_assessment"] = None
        st.session_state["last_recommendation"] = None
        st.session_state["last_analyzed_fingerprint"] = None
        st.info(
            "Product selection or ingredient text changed — click **Analyze Ingredients** to generate updated results."
        )

    # Re-evaluate personalized assessment automatically if the logged-in user's profile changed.
    current_profile_fp = _compute_profile_fingerprint(session_factory, current_user.user_id)
    saved_profile_fp = st.session_state.get("last_profile_fingerprint")
    if (
        (st.session_state.get("last_prediction") is not None or st.session_state.get("last_assessment") is not None)
        and saved_profile_fp != current_profile_fp
    ):
        existing_pred = st.session_state.get("last_prediction")
        if existing_pred is not None:
            fresh_assess = _run_assessment_for_user(
                ingredient_text=existing_pred.input_text,
                prediction=existing_pred,
                current_user=current_user,
                session_factory=session_factory,
                input_type=active_code,
                nutrition_facts=st.session_state.get("confirmed_nutrition_facts"),
            )
            st.session_state["last_assessment"] = fresh_assess
            st.session_state["last_recommendation"] = recommend_consumption(
                assessment=fresh_assess,
                nutrition_facts=st.session_state.get("confirmed_nutrition_facts"),
                profile=profile,
            )
            st.session_state["last_profile_fingerprint"] = current_profile_fp
        elif current_ing.strip():
            _run_incomplete_safety_assessment_and_recommendation(
                ingredient_text=current_ing,
                current_user=current_user,
                session_factory=session_factory,
                input_type=active_code,
                nutrition_facts=st.session_state.get("confirmed_nutrition_facts"),
            )

    has_ai = st.session_state.get("last_prediction") is not None
    has_assess = st.session_state.get("last_assessment") is not None
    if has_ai or has_assess:
        st.divider()
        st.markdown("### Stage 3: AI and Personalized Assessment")
        if has_ai:
            render_results(st.session_state["last_prediction"])
        else:
            st.info(
                "Additive classification unavailable — valid ingredient information is required."
            )
        if has_assess:
            if has_ai:
                st.divider()
            render_personalized_assessment(
                st.session_state["last_assessment"],
                current_user=current_user,
            )
            if st.session_state.get("last_recommendation") is None:
                user_profile = get_user_profile(session_factory, current_user.user_id)
                st.session_state["last_recommendation"] = recommend_consumption(
                    assessment=st.session_state["last_assessment"],
                    nutrition_facts=st.session_state.get("confirmed_nutrition_facts"),
                    profile=user_profile,
                )


_PERSISTED_ANALYZER_WIDGET_KEYS: tuple[tuple[str, str, Any], ...] = (
    ("input_mode", "_persisted_input_mode", INPUT_MODE_IMAGE),
    ("ingredient_input", "_persisted_ingredient_input", ""),
    ("ocr_extracted_text", "_persisted_ocr_extracted_text", ""),
    ("dataset_ingredients_text", "_persisted_dataset_ingredients_text", ""),
    ("last_product_name", "_persisted_last_product_name", ""),
    ("product_search_query", "_persisted_product_search_query", ""),
    ("product_brand_query", "_persisted_product_brand_query", ""),
)


def _sync_analyzer_widget_mirrors() -> None:
    """Copy present analyzer widget values to non-widget keys so navigation preserves them."""
    for widget_key, mirror_key, _default in _PERSISTED_ANALYZER_WIDGET_KEYS:
        if widget_key in st.session_state:
            st.session_state[mirror_key] = st.session_state[widget_key]


def _init_session_state() -> None:
    """Initialize Streamlit session state keys safely and restore navigated widget values."""
    defaults: dict[str, Any] = {
        "active_nav": NAV_DASHBOARD,
        "_last_rendered_nav": NAV_DASHBOARD,
        "input_mode": INPUT_MODE_IMAGE,
        "ingredient_input": "",
        "ocr_file_hash": None,
        "ocr_result": None,
        "ocr_nutrition_extraction": None,
        "ocr_error": None,
        "ocr_extracted_text": "",
        "ocr_fallback_product_name": "",
        "ocr_fallback_brand_name": "",
        "ocr_fallback_error": None,
        "product_search_query": "",
        "product_brand_query": "",
        "product_search_results": None,
        "product_lookup_result": None,
        "product_search_error": None,
        "selected_dataset_product": None,
        "selected_dataset_key": None,
        "dataset_product_confirmed": False,
        "dataset_ingredients_text": "",
        "last_prediction": None,
        "last_assessment": None,
        "last_recommendation": None,
        "last_analysis_id": None,
        "last_saved_signature": None,
        "last_analyzed_fingerprint": None,
        "last_profile_fingerprint": None,
        "last_nutrition_source_mode": "image_ocr",
        "mode_nutrition_snapshots": {},
        "profile_feedback": None,
        "ocr_cached_image": None,
        "nutrition_extraction": None,
        "confirmed_nutrition_facts": None,
        "nut_value_basis": "Unknown",
        "nut_serving_size": "",
        "last_product_name": "",
    }
    for key in NUTRIENT_FIELD_ORDER:
        defaults[f"nut_field_{key}"] = ""
        defaults[f"nut_unit_{key}"] = DEFAULT_NUTRIENT_UNITS[key]

    for widget_key, mirror_key, default_val in _PERSISTED_ANALYZER_WIDGET_KEYS:
        if mirror_key not in st.session_state:
            st.session_state[mirror_key] = default_val
        if widget_key not in st.session_state:
            st.session_state[widget_key] = st.session_state[mirror_key]

    nut_gc = "nut_value_basis" not in st.session_state
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value
    if nut_gc:
        _restore_mode_nutrition_snapshot(
            str(st.session_state.get("last_nutrition_source_mode") or "image_ocr")
        )


def main() -> None:
    """Run the NutriScan Streamlit dashboard."""
    st.set_page_config(
        page_title="NutriScan | Food Additive Classifier",
        page_icon="🥗",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    st.markdown(PAGE_CSS, unsafe_allow_html=True)
    prev_rendered_nav = st.session_state.get("_last_rendered_nav", NAV_DASHBOARD)
    # Persist analyzer widget state before Streamlit garbage-collects unrendered widgets on page switch.
    if prev_rendered_nav == NAV_ANALYZER:
        _sync_analyzer_widget_mirrors()
        if "nut_value_basis" in st.session_state:
            _save_mode_nutrition_snapshot(
                str(st.session_state.get("last_nutrition_source_mode") or "image_ocr")
            )
    _init_session_state()

    session_factory = get_cached_session_factory()
    current_user = get_session_user(st.session_state, session_factory)

    render_sidebar(current_user)

    st.markdown(
        """
        <div class="nutriscan-hero">
            <span class="nutriscan-badge">Deep Learning Food Label Intelligence</span>
            <h1>NutriScan</h1>
            <p>
                Deep Learning-Based Intelligent Food Label Analysis and Personalized
                Nutritional Assessment System &mdash; Food Label OCR &amp; Multi-Label
                Additive Functional Category Classifier.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if current_user is None:
        st.session_state["_last_rendered_nav"] = NAV_DASHBOARD
        render_auth_pages(session_factory)
        return

    active_nav = st.session_state.get("active_nav", NAV_DASHBOARD)
    st.session_state["_last_rendered_nav"] = active_nav
    if active_nav == NAV_DASHBOARD:
        render_personal_dashboard(current_user, session_factory)
    elif active_nav == NAV_ANALYZER:
        if prev_rendered_nav != NAV_ANALYZER:
            for widget_key, mirror_key, _default in _PERSISTED_ANALYZER_WIDGET_KEYS:
                st.session_state[widget_key] = st.session_state[mirror_key]
            _restore_mode_nutrition_snapshot(
                str(st.session_state.get("last_nutrition_source_mode") or "image_ocr")
            )
        render_analyzer_page(current_user, session_factory)
        _sync_analyzer_widget_mirrors()
        _save_mode_nutrition_snapshot(
            str(st.session_state.get("last_nutrition_source_mode") or "image_ocr")
        )
    elif active_nav == NAV_HISTORY:
        render_analysis_history_page(current_user, session_factory)
    elif active_nav == NAV_PROFILE:
        render_profile_management(current_user, session_factory)
    else:
        render_personal_dashboard(current_user, session_factory)


if __name__ == "__main__":
    main()
