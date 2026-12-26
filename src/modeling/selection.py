import pandas as pd
from sklearn.pipeline import Pipeline

from src.modeling.training import (
    build_logreg_pipeline,
    build_rf_pipeline,
    cross_validate_model,
)


def build_candidate_pipelines(random_state: int = 42) -> dict[str, Pipeline]:
    return {
        "logistic_regression": build_logreg_pipeline(random_state=random_state),
        "random_forest": build_rf_pipeline(random_state=random_state),
    }


def select_best_model(
    candidates: dict[str, Pipeline],
    X_train: pd.DataFrame,
    y_train: pd.Series,
    cv_splits: int = 5,
    random_state: int = 42,
) -> tuple[str, Pipeline, dict[str, dict[str, float | int]]]:
    comparison: dict[str, dict[str, float | int]] = {}
    best_name = ""
    best_pipeline: Pipeline | None = None
    best_score = -1.0

    for name, pipeline in candidates.items():
        cv_metrics = cross_validate_model(
            pipeline=pipeline,
            X_train=X_train,
            y_train=y_train,
            cv_splits=cv_splits,
            random_state=random_state,
        )
        comparison[name] = cv_metrics

        if cv_metrics["cv_f1_macro_mean"] > best_score:
            best_score = cv_metrics["cv_f1_macro_mean"]
            best_name = name
            best_pipeline = pipeline

    assert best_pipeline is not None
    return best_name, best_pipeline, comparison
