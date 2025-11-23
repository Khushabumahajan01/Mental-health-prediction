"""
Text preprocessing utilities for the Mental Health Prediction project.
"""

from __future__ import annotations

import logging
import re
import string
from dataclasses import dataclass
from typing import Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd
from nltk import download as nltk_download
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize
from nltk.sentiment import SentimentIntensityAnalyzer
from sklearn.feature_extraction.text import TfidfVectorizer
from typing import Any


LOGGER = logging.getLogger(__name__)
NLTK_PACKAGES = [
    "punkt",
    "punkt_tab",
    "stopwords",
    "wordnet",
    "omw-1.4",
    "vader_lexicon",
]


def download_nltk_dependencies() -> None:
    """Ensure required NLTK resources are present."""
    for package in NLTK_PACKAGES:
        try:
            nltk_download(package, quiet=True)
        except Exception as exc:  # pragma: no cover - best effort download
            LOGGER.warning("Failed to download %s due to %s", package, exc)


def normalize_text(text: str) -> str:
    """Lowercase text and strip extra whitespace."""
    if pd.isna(text):
        return ""
    text = text.lower()
    text = re.sub(r"http\S+|www\S+", " ", text)
    text = re.sub(r"@\w+|#\w+", " ", text)
    text = re.sub(rf"[{re.escape(string.punctuation)}]", " ", text)
    text = re.sub(r"\d+", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def tokenize(text: str) -> List[str]:
    """Tokenize text using NLTK."""
    tokens = word_tokenize(text)
    return [token for token in tokens if token.strip()]


def remove_stopwords(tokens: Iterable[str]) -> List[str]:
    """Remove English stopwords from tokens."""
    stop_words = set(stopwords.words("english"))
    return [token for token in tokens if token not in stop_words]


def lemmatize(tokens: Iterable[str]) -> List[str]:
    """Lemmatize tokens via WordNet."""
    lemmatizer = WordNetLemmatizer()
    return [lemmatizer.lemmatize(token) for token in tokens]


def preprocess_text(text: str) -> str:
    """Full preprocessing pipeline for a single string."""
    normalized = normalize_text(text)
    tokens = tokenize(normalized)
    tokens = remove_stopwords(tokens)
    tokens = lemmatize(tokens)
    return " ".join(tokens)


def build_tfidf_vectorizer(
    max_features: int = 5000,
    min_df: int = 1,
) -> TfidfVectorizer:
    """Create a configured TF-IDF vectorizer."""
    return TfidfVectorizer(
        max_features=max_features,
        ngram_range=(1, 2),
        min_df=min_df,
        sublinear_tf=True,
    )


def generate_tfidf_features(
    train_texts: Iterable[str],
    test_texts: Optional[Iterable[str]] = None,
    max_features: int = 5000,
) -> Tuple[TfidfVectorizer, np.ndarray, Optional[np.ndarray]]:
    """Fit TF-IDF on training data and transform train/test sets."""
    vectorizer = build_tfidf_vectorizer(max_features=max_features)
    X_train = vectorizer.fit_transform(train_texts)
    X_test = vectorizer.transform(test_texts) if test_texts is not None else None
    return vectorizer, X_train, X_test


@dataclass
class BertEmbeddingExtractor:
    """Utility to convert text to BERT embeddings."""

    model_name: str = "distilbert-base-uncased"
    device: Optional[str] = None

    def __post_init__(self) -> None:
        # Import heavy transformer and torch libraries lazily to avoid
        # requiring them when only TF-IDF based inference is used.
        try:
            from transformers import AutoModel, AutoTokenizer
            import torch
        except Exception as exc:  # pragma: no cover - optional deps
            raise RuntimeError(
                "Transformers and torch are required for BERT embeddings: "
                f"{exc}"
            )

        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self.model = AutoModel.from_pretrained(self.model_name)
        if self.device is None:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model.to(self.device)
        self.model.eval()

    def transform(
        self,
        texts: Iterable[str],
        batch_size: int = 16,
        max_length: int = 256,
    ) -> np.ndarray:
        """Generate CLS embeddings for a batch of texts."""
        all_embeddings: List[np.ndarray] = []
        texts_list = list(texts)
        for start_idx in range(0, len(texts_list), batch_size):
            batch_texts = texts_list[start_idx : start_idx + batch_size]
            encoded = self.tokenizer(
                batch_texts,
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            )
            encoded = {k: v.to(self.device) for k, v in encoded.items()}
            with torch.no_grad():
                outputs = self.model(**encoded)
                hidden_state = outputs.last_hidden_state[:, 0, :]
            all_embeddings.append(hidden_state.cpu().numpy())
        return np.vstack(all_embeddings)


def get_sentiment_analyzer() -> SentimentIntensityAnalyzer:
    """Instantiate a VADER sentiment analyzer."""
    download_nltk_dependencies()
    return SentimentIntensityAnalyzer()


__all__ = [
    "download_nltk_dependencies",
    "normalize_text",
    "tokenize",
    "remove_stopwords",
    "lemmatize",
    "preprocess_text",
    "generate_tfidf_features",
    "BertEmbeddingExtractor",
    "get_sentiment_analyzer",
]

