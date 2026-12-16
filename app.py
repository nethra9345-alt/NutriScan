"""Streamlit web application for NutriScan food additive classification."""

from __future__ import annotations

import altair as alt
import pandas as pd
import streamlit as st

from predictor import (
    ADDITIVE_CATEGORIES,
    DEFAULT_THRESHOLD,
    MAX_SEQUENCE_LENGTH,
    MODEL_REPO_ID,
    TOKENIZER_NAME,
    InferenceError,
    ModelArtifacts,
    ModelLoadError,
    PredictionResult,
    format_category_name,
    load_model_artifacts,
    predict_additives,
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

PAGE_CSS = """
<style>
    .block-container {
        padding-top: 1.75rem;
        padding-bottom: 2.5rem;
        max-width: 1200px;
    }
    .nutriscan-hero {
        background: linear-gradient(135deg, #0f3d3e 0%, #14534d 55%, #1b6b5c 100%);
        border-radius: 14px;
        padding: 1.5rem 1.75rem;
        color: #ffffff;
        margin-bottom: 1.25rem;
        border: 1px solid rgba(255, 255, 255, 0.12);
    }
    .nutriscan-badge {
        display: inline-block;
        background: rgba(255, 255, 255, 0.16);
        color: #e6fff8;
        font-size: 0.78rem;
        font-weight: 600;
        letter-spacing: 0.04em;
        text-transform: uppercase;
        padding: 0.25rem 0.65rem;
        border-radius: 999px;
        margin-bottom: 0.55rem;
    }
    .nutriscan-hero h1 {
        margin: 0;
        font-size: 2rem;
        font-weight: 700;
        color: #ffffff;
        line-height: 1.2;
    }
    .nutriscan-hero p {
        margin: 0.45rem 0 0 0;
        font-size: 0.98rem;
        color: #d8f3ec;
        line-height: 1.45;
    }
    .category-card {
        background: #f4fbf8;
        border: 1px solid #bfe6d8;
        border-left: 5px solid #167963;
        border-radius: 10px;
        padding: 0.85rem 1rem;
        margin-bottom: 0.75rem;
    }
    .category-card-title {
        font-size: 1rem;
        font-weight: 700;
        color: #0f3d3e;
        margin: 0;
    }
    .category-card-meta {
        font-size: 0.82rem;
        color: #3f635c;
        margin-top: 0.2rem;
    }
    .disclaimer-box {
        background: #f8fafc;
        border: 1px solid #cbd5e1;
        border-radius: 10px;
        padding: 0.85rem 1rem;
        font-size: 0.86rem;
        color: #334155;
        margin-top: 0.75rem;
    }
    @media (prefers-color-scheme: dark) {
        .category-card {
            background: rgba(22, 121, 99, 0.16);
            border-color: rgba(82, 196, 165, 0.35);
            border-left-color: #34d399;
        }
        .category-card-title {
            color: #ecfdf5;
        }
        .category-card-meta {
            color: #a7f3d0;
        }
        .disclaimer-box {
            background: rgba(30, 41, 59, 0.65);
            border-color: rgba(148, 163, 184, 0.3);
            color: #cbd5e1;
        }
    }
</style>
"""


@st.cache_resource(show_spinner="Loading NutriScan DistilBERT model from Hugging Face...")
def get_cached_model() -> ModelArtifacts:
    """Load and cache the Hugging Face model and tokenizer across Streamlit reruns."""
    return load_model_artifacts()


def build_scores_dataframe(result: PredictionResult) -> pd.DataFrame:
    """Build a sorted DataFrame of all 14 category scores for charts and tables."""
    rows = [
        {
            "Category": score.display_name,
            "Label Key": score.key,
            "Confidence": score.confidence,
            "Confidence (%)": round(score.confidence * 100, 2),
            "Status": "Predicted (>= 0.50)" if score.predicted else "Below Threshold (< 0.50)",
            "Predicted": score.predicted,
        }
        for score in result.scores
    ]
    df = pd.DataFrame(rows)
    return df.sort_values(by="Confidence", ascending=False).reset_index(drop=True)


def render_confidence_chart(df: pd.DataFrame, threshold: float) -> alt.LayerChart:
    """Create an interactive horizontal bar chart of confidence scores."""
    bars = (
        alt.Chart(df)
        .mark_bar(cornerRadiusTopRight=5, cornerRadiusBottomRight=5)
        .encode(
            x=alt.X(
                "Confidence:Q",
                scale=alt.Scale(domain=[0, 1]),
                axis=alt.Axis(format="%", title="Model Confidence Score"),
            ),
            y=alt.Y(
                "Category:N",
                sort=alt.SortField(field="Confidence", order="descending"),
                axis=alt.Axis(title=None, labelLimit=180),
            ),
            color=alt.Color(
                "Status:N",
                scale=alt.Scale(
                    domain=["Predicted (>= 0.50)", "Below Threshold (< 0.50)"],
                    range=["#167963", "#94a3b8"],
                ),
                legend=alt.Legend(orient="top", title=None),
            ),
            tooltip=[
                alt.Tooltip("Category:N", title="Category"),
                alt.Tooltip("Label Key:N", title="Model Label"),
                alt.Tooltip("Confidence (%):Q", title="Confidence (%)", format=".2f"),
                alt.Tooltip("Status:N", title="Classification"),
            ],
        )
    )

    threshold_rule = (
        alt.Chart(pd.DataFrame({"threshold": [threshold]}))
        .mark_rule(color="#dc2626", strokeDash=[5, 4], strokeWidth=2)
        .encode(x="threshold:Q")
    )

    return (bars + threshold_rule).properties(height=420)


def render_sidebar() -> None:
    """Render model configuration, evaluation metrics, and scope notes."""
    with st.sidebar:
        st.markdown("### NutriScan Model Profile")
        st.caption(
            "Multi-label DistilBERT classifier for food additive functional categories."
        )

        st.markdown(
            f"""
            - **Repository:** `{MODEL_REPO_ID}`
            - **Tokenizer:** `{TOKENIZER_NAME}`
            - **Max Sequence Length:** `{MAX_SEQUENCE_LENGTH}`
            - **Activation:** `Sigmoid`
            - **Prediction Threshold:** `{DEFAULT_THRESHOLD:.2f}`
            - **Categories:** `{len(ADDITIVE_CATEGORIES)}`
            """
        )

        st.divider()
        st.markdown("### Independent Test Performance")
        col_a, col_b = st.columns(2)
        col_a.metric("Macro F1", TEST_METRICS["Macro F1"])
        col_b.metric("Micro F1", TEST_METRICS["Micro F1"])
        col_a.metric("Precision", TEST_METRICS["Precision"])
        col_b.metric("Recall", TEST_METRICS["Recall"])

        st.divider()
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
    """Display predicted additive categories, confidence chart, and full table."""
    df = build_scores_dataframe(result)
    highest_score = float(df["Confidence"].max()) if not df.empty else 0.0

    st.subheader("Analysis Results")

    kpi1, kpi2, kpi3, kpi4 = st.columns(4)
    kpi1.metric(
        "Categories Detected",
        f"{len(result.predicted_categories)} / {len(ADDITIVE_CATEGORIES)}",
    )
    kpi2.metric("Highest Confidence", f"{highest_score * 100:.1f}%")
    kpi3.metric("Decision Threshold", f"{result.threshold:.2f}")
    kpi4.metric("Inference Device", result.device.upper())

    st.markdown("#### Predicted Additive Functional Categories")
    if result.predicted_categories:
        cols = st.columns(2)
        for index, item in enumerate(result.predicted_categories):
            with cols[index % 2]:
                st.markdown(
                    f"""
                    <div class="category-card">
                        <div class="category-card-title">
                            {item.display_name} &mdash; {item.confidence * 100:.1f}%
                        </div>
                        <div class="category-card-meta">
                            Label: <code>{item.key}</code> &bull; Score: {item.confidence:.4f}
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                st.progress(min(max(item.confidence, 0.0), 1.0))
    else:
        st.info(
            f"No additive functional category crossed the {result.threshold:.2f} "
            "confidence threshold for this ingredient list. Review the chart below "
            "to inspect confidence scores across all 14 categories."
        )

    st.markdown("#### Confidence Score Visualization (All 14 Categories)")
    st.caption(
        f"Dashed red line marks the {result.threshold:.2f} (50%) classification threshold."
    )
    chart = render_confidence_chart(df, result.threshold)
    st.altair_chart(chart, use_container_width=True)

    with st.expander("Detailed 14-Category Score Breakdown", expanded=False):
        display_df = df[["Category", "Label Key", "Confidence (%)", "Status"]].copy()
        display_df["Confidence (%)"] = display_df["Confidence (%)"].map(
            lambda value: f"{value:.2f}%"
        )
        st.dataframe(display_df, use_container_width=True, hide_index=True)

    st.caption(
        "Note: Functional category predictions describe technological food formulation "
        "roles and do not evaluate ingredient safety or health risk."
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

    render_sidebar()

    st.markdown(
        """
        <div class="nutriscan-hero">
            <span class="nutriscan-badge">Deep Learning Food Label Intelligence</span>
            <h1>NutriScan</h1>
            <p>
                Deep Learning-Based Intelligent Food Label Analysis and Personalized
                Nutritional Assessment System &mdash; Multi-Label Additive Functional
                Category Classifier.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if "ingredient_input" not in st.session_state:
        st.session_state["ingredient_input"] = ""
    if "last_prediction" not in st.session_state:
        st.session_state["last_prediction"] = None

    st.markdown("#### Ingredient List Input")
    st.caption(
        "Paste an ingredient list from a food label or load a sample input to test live inference."
    )

    sample_cols = st.columns(len(SAMPLE_INGREDIENTS))
    for idx, (sample_name, sample_text) in enumerate(SAMPLE_INGREDIENTS.items()):
        if sample_cols[idx].button(
            f"Sample: {sample_name}",
            use_container_width=True,
            key=f"sample_btn_{idx}",
        ):
            st.session_state["ingredient_input"] = sample_text
            st.session_state["last_prediction"] = None

    ingredient_text = st.text_area(
        label="Ingredient Text",
        key="ingredient_input",
        height=140,
        placeholder=(
            "Example: Water, sugar, citric acid, ascorbic acid, xanthan gum, "
            "potassium sorbate, natural flavouring..."
        ),
        label_visibility="collapsed",
    )

    action_col1, action_col2, _ = st.columns([1.4, 0.9, 3.7])
    analyze_clicked = action_col1.button(
        "Analyze Ingredients",
        type="primary",
        use_container_width=True,
    )
    clear_clicked = action_col2.button(
        "Clear",
        use_container_width=True,
    )

    if clear_clicked:
        st.session_state["ingredient_input"] = ""
        st.session_state["last_prediction"] = None
        st.rerun()

    if analyze_clicked:
        if not ingredient_text.strip():
            st.session_state["last_prediction"] = None
            st.warning(
                "Ingredient text is empty. Please enter or paste a food ingredient "
                "list before clicking Analyze Ingredients."
            )
        else:
            try:
                artifacts = get_cached_model()
                with st.spinner("Running DistilBERT multi-label inference..."):
                    result = predict_additives(ingredient_text, artifacts)
                st.session_state["last_prediction"] = result
            except ValueError as exc:
                st.session_state["last_prediction"] = None
                st.warning(str(exc))
            except ModelLoadError as exc:
                st.session_state["last_prediction"] = None
                st.error(
                    "Could not load the Hugging Face model. Verify internet "
                    f"connectivity and access to `{MODEL_REPO_ID}`.\n\nDetails: {exc}"
                )
            except InferenceError as exc:
                st.session_state["last_prediction"] = None
                st.error(f"An error occurred during model inference.\n\nDetails: {exc}")
            except Exception as exc:
                st.session_state["last_prediction"] = None
                st.error(f"Unexpected application error: {exc}")

    if st.session_state["last_prediction"] is not None:
        st.divider()
        render_results(st.session_state["last_prediction"])


if __name__ == "__main__":
    main()
