"""
General utilities for data loading, persistence, and evaluation.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, Tuple

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)


LOGGER = logging.getLogger(__name__)
PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DATA_PATH = PROJECT_ROOT / "data" / "raw" / "mental_health_dataset.csv"
PROCESSED_DATA_PATH = PROJECT_ROOT / "data" / "processed" / "processed_dataset.csv"
MODEL_DIR = PROJECT_ROOT / "models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)


def load_dataset(path: Path = RAW_DATA_PATH) -> pd.DataFrame:
    """Load dataset, fallback to a synthetic sample for first-time usage."""
    if path.exists():
        df = pd.read_csv(path)
        LOGGER.info("Loaded dataset from %s", path)
    else:
        LOGGER.warning("Dataset not found at %s. Creating sample data.", path)
        sample = {
            "text": [
                "I feel great and happy today!",
                "Work has been overwhelming and stressful lately.",
                "My anxiety keeps me up at night.",
                "I am falling into depression and nothing helps.",
                "Calm and relaxed after meditation.",
                "Panic attacks are ruining my life.",
                "Just normal day with chores done.",
            ],
            "label": [
                "normal",
                "stress",
                "anxiety",
                "depression",
                "normal",
                "anxiety",
                "normal",
            ],
        }
        df = pd.DataFrame(sample)
        path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(path, index=False)
    df = df.dropna(subset=["text", "label"]).reset_index(drop=True)
    return df


def save_joblib(obj: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(obj, path)
    LOGGER.info("Saved object to %s", path)


def load_joblib(path: Path) -> Any:
    return joblib.load(path)


def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> Dict[str, Any]:
    """Compute evaluation metrics."""
    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, average="weighted")),
        "recall": float(recall_score(y_true, y_pred, average="weighted")),
        "f1": float(f1_score(y_true, y_pred, average="weighted")),
        "classification_report": classification_report(
            y_true, y_pred, output_dict=False
        ),
    }
    metrics["confusion_matrix"] = confusion_matrix(y_true, y_pred).tolist()
    return metrics


def plot_confusion_matrix(
    cm: np.ndarray,
    labels: Tuple[str, ...],
    output_path: Path,
) -> None:
    """Persist confusion matrix plot."""
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=labels, yticklabels=labels)
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path)
    plt.close()


def save_json(content: Dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(content, f, indent=2)


def load_json(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


__all__ = [
    "RAW_DATA_PATH",
    "PROCESSED_DATA_PATH",
    "MODEL_DIR",
    "load_dataset",
    "save_joblib",
    "load_joblib",
    "compute_metrics",
    "plot_confusion_matrix",
    "save_json",
    "load_json",
]

