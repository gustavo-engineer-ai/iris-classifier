import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
)

DEFAULT_MODEL_PATH = Path("models/iris_baseline.joblib")
DEFAULT_METRICS = Path("reports/baseline_metrics.json")


def train_baseline(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    strategy: str = "most_frequent",
    random_state: int = 42,
) -> DummyClassifier:
    model = DummyClassifier(random_state=random_state, strategy=strategy)
    model.fit(X_train, y_train)
    return model


def evaluate_model(
    model: DummyClassifier, X_test: pd.DataFrame, y_test: pd.Series
) -> dict:
    y_pred = model.predict(X_test)

    metrics = {
        "model_type": "DummyClassifier",
        "strategy": model.strategy,
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision_macro": float(
            precision_score(y_test, y_pred, average="macro", zero_division=0)
        ),
        "recall_macro": float(
            recall_score(y_test, y_pred, average="macro", zero_division=0)
        ),
        "f1_macro": float(f1_score(y_test, y_pred, average="macro", zero_division=0)),
        "classification_report": classification_report(
            y_test, y_pred, output_dict=True, zero_division=0
        ),
    }
    return metrics


def save_baseline_artifacts(
    model: DummyClassifier,
    metrics: dict,
    model_path: Path = DEFAULT_MODEL_PATH,
    metrics_path: Path = DEFAULT_METRICS,
) -> tuple[Path, Path]:
    model_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)

    joblib.dump(model, model_path)

    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

        return model_path, metrics_path
