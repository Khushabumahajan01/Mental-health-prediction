"""
Training script for the Mental Health Prediction project.
"""

from __future__ import annotations

import argparse
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd
import shap
import torch
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.svm import LinearSVC
from torch.utils.data import Dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
)

from src.preprocessing import (
    BertEmbeddingExtractor,
    download_nltk_dependencies,
    preprocess_text,
    generate_tfidf_features,
)
from src.utils import (
    MODEL_DIR,
    PROCESSED_DATA_PATH,
    compute_metrics,
    load_dataset,
    save_joblib,
    save_json,
    plot_confusion_matrix,
)


LOGGER = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)


@dataclass
class DistilBertConfig:
    model_name: str = "distilbert-base-uncased"
    epochs: int = 1
    batch_size: int = 8
    learning_rate: float = 5e-5
    warmup_ratio: float = 0.1


class MentalHealthDataset(Dataset):
    """Torch dataset for transformer fine-tuning."""

    def __init__(self, texts, labels, tokenizer, max_length: int = 256):
        self.texts = list(texts)
        self.labels = list(labels)
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        encoding = self.tokenizer(
            self.texts[idx],
            truncation=True,
            padding="max_length",
            max_length=self.max_length,
            return_tensors="pt",
        )
        item = {k: v.squeeze(0) for k, v in encoding.items()}
        item["labels"] = torch.tensor(self.labels[idx], dtype=torch.long)
        return item


def train_distilbert(
    train_texts,
    train_labels,
    eval_texts,
    eval_labels,
    label_encoder: LabelEncoder,
    config: DistilBertConfig,
) -> Path:
    """Fine-tune DistilBERT and persist the model."""
    tokenizer = AutoTokenizer.from_pretrained(config.model_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        config.model_name, num_labels=len(label_encoder.classes_)
    )

    train_dataset = MentalHealthDataset(train_texts, train_labels, tokenizer)
    eval_dataset = MentalHealthDataset(eval_texts, eval_labels, tokenizer)

    training_args = TrainingArguments(
        output_dir=str(MODEL_DIR / "distilbert"),
        num_train_epochs=config.epochs,
        per_device_train_batch_size=config.batch_size,
        per_device_eval_batch_size=config.batch_size,
        learning_rate=config.learning_rate,
        warmup_ratio=config.warmup_ratio,
        evaluation_strategy="epoch",
        save_strategy="epoch",
        logging_steps=10,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        report_to="none",
    )

    def compute_trainer_metrics(eval_pred):
        logits, labels = eval_pred
        preds = np.argmax(logits, axis=-1)
        metrics = compute_metrics(labels, preds)
        return {
            "accuracy": metrics["accuracy"],
            "f1": metrics["f1"],
        }

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        tokenizer=tokenizer,
        compute_metrics=compute_trainer_metrics,
    )

    trainer.train()
    output_dir = MODEL_DIR / "distilbert"
    trainer.save_model(output_dir)
    tokenizer.save_pretrained(output_dir)
    LOGGER.info("Saved fine-tuned DistilBERT at %s", output_dir)
    return output_dir


def train_classic_models(
    X_train,
    y_train,
    X_test,
    y_test,
) -> Tuple[str, Dict[str, Dict]]:
    """Train baseline models and return the best one by F1."""
    class_counts = np.bincount(y_train)
    min_class_samples = int(class_counts[class_counts > 0].min())
    svm_cv = max(2, min(5, min_class_samples))

    models = {
        "logistic_regression": LogisticRegression(max_iter=2000),
        "random_forest": RandomForestClassifier(
            n_estimators=300, max_depth=None, class_weight="balanced", random_state=42
        ),
    }

    if min_class_samples >= 2:
        models["svm"] = CalibratedClassifierCV(
            estimator=LinearSVC(), method="sigmoid", cv=svm_cv
        )

    results = {}
    best_name = ""
    best_f1 = -np.inf
    for name, model in models.items():
        LOGGER.info("Training %s ...", name)
        X_train_input = (
            X_train.toarray() if name == "random_forest" and hasattr(X_train, "toarray") else X_train
        )
        X_test_input = (
            X_test.toarray() if name == "random_forest" and hasattr(X_test, "toarray") else X_test
        )
        model.fit(X_train_input, y_train)
        preds = model.predict(X_test_input)
        metrics = compute_metrics(y_test, preds)
        results[name] = {
            "model": model,
            "metrics": metrics,
            "feature_type": "tfidf",
        }
        if metrics["f1"] > best_f1:
            best_f1 = metrics["f1"]
            best_name = name
    return best_name, results


def main(skip_distilbert: bool = False) -> None:
    download_nltk_dependencies()
    data = load_dataset()
    data["clean_text"] = data["text"].astype(str).apply(preprocess_text)

    label_encoder = LabelEncoder()
    data["label_id"] = label_encoder.fit_transform(data["label"])

    PROCESSED_DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    data.to_csv(PROCESSED_DATA_PATH, index=False)
    LOGGER.info("Processed dataset saved to %s", PROCESSED_DATA_PATH)

    min_test_ratio = len(label_encoder.classes_) / max(len(data), 1)
    test_ratio = min(0.5, max(0.2, min_test_ratio))

    X_train, X_test, y_train, y_test = train_test_split(
        data["clean_text"],
        data["label_id"],
        test_size=test_ratio,
        random_state=42,
        stratify=data["label_id"],
    )

    vectorizer, X_train_tfidf, X_test_tfidf = generate_tfidf_features(
        X_train, X_test
    )

    best_name, model_results = train_classic_models(
        X_train_tfidf, y_train, X_test_tfidf, y_test
    )

    # BERT embeddings + logistic regression
    LOGGER.info("Generating BERT embeddings...")
    bert_extractor = BertEmbeddingExtractor()
    X_train_bert = bert_extractor.transform(X_train.tolist())
    X_test_bert = bert_extractor.transform(X_test.tolist())
    bert_log_reg = LogisticRegression(max_iter=2000)
    bert_log_reg.fit(X_train_bert, y_train)
    bert_preds = bert_log_reg.predict(X_test_bert)
    bert_metrics = compute_metrics(y_test, bert_preds)
    model_results["bert_logistic"] = {
        "model": bert_log_reg,
        "metrics": bert_metrics,
        "feature_type": "bert_embeddings",
    }
    if bert_metrics["f1"] > model_results[best_name]["metrics"]["f1"]:
        best_name = "bert_logistic"

    distilbert_path = None
    if not skip_distilbert:
        LOGGER.info("Fine-tuning DistilBERT classifier...")
        distilbert_path = train_distilbert(
            X_train.tolist(),
            y_train.to_numpy(),
            X_test.tolist(),
            y_test.to_numpy(),
            label_encoder,
            DistilBertConfig(),
        )

    best_model = model_results[best_name]["model"]
    best_metrics = model_results[best_name]["metrics"]
    save_joblib(vectorizer, MODEL_DIR / "tfidf_vectorizer.joblib")
    save_joblib(label_encoder, MODEL_DIR / "label_encoder.joblib")
    save_joblib(best_model, MODEL_DIR / "best_model.joblib")

    # SHAP explainer
    best_feature_type = model_results[best_name]["feature_type"]
    LOGGER.info("Preparing SHAP explainer for the best model.")
    if best_feature_type == "tfidf":
        background = X_train_tfidf[:500]
        test_features = X_test_tfidf
    else:
        background = X_train_bert[:500]
        test_features = X_test_bert

    bg_array = background.toarray() if hasattr(background, "toarray") else background
    if best_name == "random_forest":
        explainer = shap.TreeExplainer(best_model, bg_array)
    else:
        explainer = shap.LinearExplainer(best_model, bg_array)
    save_joblib(explainer, MODEL_DIR / "shap_explainer.joblib")

    test_feat_for_pred = test_features
    if best_name == "random_forest" and hasattr(test_feat_for_pred, "toarray"):
        test_feat_for_pred = test_feat_for_pred.toarray()
    y_pred_best = best_model.predict(test_feat_for_pred)
    cm = confusion_matrix(y_test, y_pred_best)
    plot_path = MODEL_DIR / "confusion_matrix.png"
    plot_confusion_matrix(cm, tuple(label_encoder.classes_), plot_path)

    metrics_payload = {
        "best_model": best_name,
        "metrics": best_metrics,
        "all_models": {
            name: value["metrics"] for name, value in model_results.items()
        },
    }
    save_json(metrics_payload, MODEL_DIR / "metrics.json")

    metadata = {
        "best_model_name": best_name,
        "feature_type": best_feature_type,
        "vectorizer_path": str(MODEL_DIR / "tfidf_vectorizer.joblib"),
        "label_encoder_path": str(MODEL_DIR / "label_encoder.joblib"),
        "model_path": str(MODEL_DIR / "best_model.joblib"),
        "shap_path": str(MODEL_DIR / "shap_explainer.joblib"),
        "distilbert_path": str(distilbert_path) if distilbert_path else "",
    }
    save_json(metadata, MODEL_DIR / "metadata.json")
    LOGGER.info("Training pipeline completed. Best model: %s", best_name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train mental health classifiers.")
    parser.add_argument(
        "--skip-distilbert",
        action="store_true",
        help="Skip fine-tuning the DistilBERT classifier to save time.",
    )
    args = parser.parse_args()
    main(skip_distilbert=args.skip_distilbert)

