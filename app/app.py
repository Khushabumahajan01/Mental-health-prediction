from __future__ import annotations

import os
from typing import Dict, List

import plotly.graph_objects as go
import requests
import streamlit as st


API_URL = os.getenv("MENTAL_HEALTH_API_URL", "http://localhost:8000/predict")

# ensure API_URL ends with /predict
if not API_URL.endswith("/predict"):
    API_URL = API_URL.rstrip("/") + "/predict"

# debug: show which API URL the frontend will call
st.write("API_URL =", API_URL)


st.set_page_config(
    page_title="Mental Health Prediction",
    page_icon="🧠",
    layout="wide",
)

st.title("🧠 Mental Health Prediction using NLP & Behavioral Data")
st.write(
    "Enter any journal entry, message, or reflection below to understand its mental health cues."
)


def call_api(text: str) -> Dict:
    response = requests.post(API_URL, json={"text": text}, timeout=30)
    response.raise_for_status()
    return response.json()


def render_sentiment_chart(sentiment: Dict[str, float]) -> None:
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=sentiment["compound"] * 100,
            title={"text": "Sentiment (Compound)"},
            gauge={"axis": {"range": [-100, 100]}},
        )
    )
    st.plotly_chart(fig, use_container_width=True)


def render_probabilities(probabilities: Dict[str, float]) -> None:
    labels = list(probabilities.keys())
    values = list(probabilities.values())
    fig = go.Figure(
        data=[
            go.Bar(
                x=labels,
                y=values,
                marker_color=["#4CAF50", "#FFC107", "#03A9F4", "#E91E63"],
            )
        ]
    )
    fig.update_layout(yaxis_title="Probability", xaxis_title="Class")
    st.plotly_chart(fig, use_container_width=True)


def render_explanations(explanations: List[Dict[str, float]]) -> None:
    st.subheader("Top Influential Words (SHAP)")
    if not explanations:
        st.info("SHAP explanations available only for TF-IDF based models.")
        return
    for item in explanations:
        st.write(f"• `{item['feature']}` → {item['importance']:.4f}")


with st.form("prediction_form"):
    user_text = st.text_area(
        "Describe your current feelings, thoughts, or experiences:",
        height=200,
    )
    submitted = st.form_submit_button("Analyze")

if submitted:
    if not user_text.strip():
        st.warning("Please enter some text.")
    else:
        with st.spinner("Analyzing..."):
            try:
                result = call_api(user_text)
            except requests.RequestException as exc:
                st.error(f"API error: {exc}")
            else:
                st.success(
                    f"Predicted state: **{result['prediction']}** "
                    f"(confidence {result['confidence']:.2%})"
                )
                col1, col2 = st.columns(2)
                with col1:
                    render_sentiment_chart(result["sentiment_score"])
                with col2:
                    render_probabilities(result["probabilities"])

                st.subheader("Emotion Keywords")
                if result["emotion_keywords"]:
                    st.write(", ".join(result["emotion_keywords"]))
                else:
                    st.write("No emotion keywords detected.")

                render_explanations(result.get("explanations", []))

