from __future__ import annotations

import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

from src.sentiment_pipeline import predict_sentiment


ARTIFACT_PATH = Path("artifacts/best_model.joblib")
INSIGHTS_PATH = Path("artifacts/insights.json")
METRICS_PATH = Path("artifacts/model_metrics.csv")
FIGURES_DIR = Path("artifacts/figures")


st.set_page_config(
    page_title="Restaurant Sentiment Analyzer",
    page_icon="🍽️",
    layout="wide",
)

st.title("Restaurant Review Sentiment Analyzer")
st.caption("Predict Positive, Negative, or Neutral sentiment and inspect business insights from review patterns.")


@st.cache_resource
def load_artifact():
    if not ARTIFACT_PATH.exists():
        return None
    return joblib.load(ARTIFACT_PATH)


artifact = load_artifact()

if artifact is None:
    st.warning("Train the project first by running `python train.py` so the app can load `artifacts/best_model.joblib`.")
    st.stop()

left, right = st.columns([1.1, 0.9])

with left:
    st.subheader("Try a Review")
    review_text = st.text_area(
        "Enter a restaurant review:",
        placeholder="Example: The food was fresh, the service was fast, and the staff were friendly.",
        height=180,
    )
    predict_button = st.button("Predict sentiment", type="primary")

    if predict_button:
        if not review_text.strip():
            st.warning("Please enter a review first.")
        else:
            prediction, confidence = predict_sentiment(artifact, review_text)
            if prediction == "positive":
                st.success("Predicted sentiment: Positive")
            elif prediction == "negative":
                st.error("Predicted sentiment: Negative")
            else:
                st.info("Predicted sentiment: Neutral")

            if confidence is not None:
                st.write(f"Estimated confidence: {confidence:.2%}")

with right:
    st.subheader("Model Snapshot")
    st.write(f"Selected model: **{artifact['model_name']}**")
    metrics = artifact.get("metrics", {})
    if metrics:
        st.metric("Accuracy", f"{metrics.get('accuracy', 0):.3f}")
        st.metric("Weighted F1", f"{metrics.get('f1_weighted', 0):.3f}")

    if METRICS_PATH.exists():
        st.caption("Model comparison table")
        metrics_df = pd.read_csv(METRICS_PATH)
        st.dataframe(metrics_df, use_container_width=True, hide_index=True)

st.divider()

insights_col, figures_col = st.columns(2)

with insights_col:
    st.subheader("Business Insights")
    if INSIGHTS_PATH.exists():
        insights = json.loads(INSIGHTS_PATH.read_text(encoding="utf-8"))
        counts = insights["sentiment_counts"]
        st.write(
            {
                "total_reviews": insights["total_reviews"],
                "negative_reviews": counts["negative"],
                "neutral_reviews": counts["neutral"],
                "positive_reviews": counts["positive"],
            }
        )

        st.markdown("**Common complaints**")
        for item in insights["common_complaints"]:
            st.write(f"- {item}")

        st.markdown("**Positive strengths**")
        for item in insights["popular_positive_aspects"]:
            st.write(f"- {item}")

        st.markdown("**Top positive terms**")
        st.write([term for term, _ in insights["top_positive_terms"][:10]])

        st.markdown("**Top negative terms**")
        st.write([term for term, _ in insights["top_negative_terms"][:10]])
    else:
        st.info("Run the training script to generate the insights report.")

with figures_col:
    st.subheader("Visualizations")
    for figure_name, caption in [
        ("sentiment_distribution.png", "Sentiment distribution"),
        ("positive_wordcloud.png", "Positive word cloud"),
        ("negative_wordcloud.png", "Negative word cloud"),
        ("confusion_matrix.png", "Confusion matrix"),
    ]:
        figure_path = FIGURES_DIR / figure_name
        if figure_path.exists():
            st.image(str(figure_path), caption=caption, use_container_width=True)

