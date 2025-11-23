"""
Inference helpers for serving predictions.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, List

import numpy as np
from scipy.special import softmax

from src.preprocessing import BertEmbeddingExtractor, preprocess_text, get_sentiment_analyzer
from src.utils import MODEL_DIR, load_joblib, load_json


LOGGER = logging.getLogger(__name__)

EMOTION_KEYWORDS = {
    "stress": ["overwhelm", "deadline", "pressure", "burnout"],
    "anxiety": ["nervous", "panic", "worry", "fear"],
    "depression": ["hopeless", "sad", "empty", "tired"],
    "normal": ["calm", "ok", "fine", "relaxed"],
}


class MentalHealthPredictor:
    """Wraps preprocessing, model inference, and explainability."""

    def __init__(self, model_dir: Path = MODEL_DIR):
        metadata_path = model_dir / "metadata.json"
        if not metadata_path.exists():
            raise FileNotFoundError(
                f"Metadata file not found at {metadata_path}. Train the model first."
            )
        self.metadata = load_json(metadata_path)
        self.model = load_joblib(Path(self.metadata["model_path"]))
        self.label_encoder = load_joblib(Path(self.metadata["label_encoder_path"]))
        self.vectorizer = None
        if self.metadata.get("vectorizer_path"):
            vectorizer_path = Path(self.metadata["vectorizer_path"])
            if vectorizer_path.exists():
                self.vectorizer = load_joblib(vectorizer_path)
        shap_path = Path(self.metadata["shap_path"])
        self.shap_explainer = load_joblib(shap_path) if shap_path.exists() else None
        self.feature_type = self.metadata.get("feature_type", "tfidf")
        self.best_model_name = self.metadata.get("best_model_name", "logistic_regression")
        self.sentiment_analyzer = get_sentiment_analyzer()
        self.bert_extractor: BertEmbeddingExtractor | None = None

    def _ensure_bert_extractor(self) -> BertEmbeddingExtractor:
        if self.bert_extractor is None:
            self.bert_extractor = BertEmbeddingExtractor()
        return self.bert_extractor

    def _transform(self, text: str):
        cleaned = preprocess_text(text)
        if self.feature_type == "tfidf":
            if not self.vectorizer:
                raise ValueError("TF-IDF vectorizer not available.")
            return self.vectorizer.transform([cleaned])
        extractor = self._ensure_bert_extractor()
        return extractor.transform([cleaned])

    def _get_probabilities(self, features):
        if hasattr(self.model, "predict_proba"):
            probs = self.model.predict_proba(features)[0]
        elif hasattr(self.model, "decision_function"):
            logits = self.model.decision_function(features)
            probs = softmax(logits)
        else:
            # fallback uniform
            logits = self.model.predict(features)
            probs = np.ones(len(self.label_encoder.classes_)) / len(
                self.label_encoder.classes_
            )
        return probs

    def _extract_emotions(self, text: str) -> List[str]:
        text_lower = text.lower()
        found = []
        for emotion, keywords in EMOTION_KEYWORDS.items():
            for kw in keywords:
                if kw in text_lower:
                    found.append(f"{emotion}:{kw}")
        return found

    def _shap_top_features(
        self, features, class_idx: int, top_k: int = 5
    ) -> List[Dict[str, float]]:
        if not self.shap_explainer or self.feature_type != "tfidf":
            return []
        try:
            feat_array = features.toarray() if hasattr(features, "toarray") else features
            shap_values = self.shap_explainer.shap_values(feat_array)
            if isinstance(shap_values, list):
                shap_values = shap_values[class_idx]
            feature_names = self.vectorizer.get_feature_names_out()
            # Handle different SHAP output shapes
            if len(shap_values.shape) > 1:
                values = shap_values[0]  # First sample
            else:
                values = shap_values
            # Ensure values is 1D array
            values = np.array(values).flatten()
            top_indices = np.argsort(np.abs(values))[::-1][:top_k]
            return [
                {
                    "feature": str(feature_names[idx]),
                    "importance": float(values[idx].item() if hasattr(values[idx], "item") else values[idx]),
                }
                for idx in top_indices
                if idx < len(feature_names) and idx < len(values)
            ]
        except Exception as e:
            LOGGER.warning(f"SHAP feature extraction failed: {e}")
            return []

    def predict(self, text: str) -> Dict[str, object]:
        if not text.strip():
            raise ValueError("Input text cannot be empty.")
        features = self._transform(text)
        model_features = features
        if self.best_model_name == "random_forest" and hasattr(features, "toarray"):
            model_features = features.toarray()
        probs = self._get_probabilities(
            model_features.toarray()
            if hasattr(model_features, "toarray") and self.feature_type == "bert_embeddings"
            else model_features
        )
        pred_idx = int(np.argmax(probs))
        prediction = self.label_encoder.inverse_transform([pred_idx])[0]
        sentiment = self.sentiment_analyzer.polarity_scores(text)
        emotion_keywords = self._extract_emotions(text)
        shap_features = self._shap_top_features(features, pred_idx)
        response = {
            "prediction": prediction,
            "confidence": float(np.max(probs)),
            "probabilities": dict(
                zip(self.label_encoder.classes_, np.round(probs, 4).tolist())
            ),
            "sentiment_score": sentiment,
            "emotion_keywords": emotion_keywords,
            "explanations": shap_features,
        }
        return response


if __name__ == "__main__":
    predictor = MentalHealthPredictor()
    sample = "I feel anxious and cannot sleep."
    print(predictor.predict(sample))

