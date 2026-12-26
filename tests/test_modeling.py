from pathlib import Path

import pandas as pd
import pytest

from src.modeling.prediction import load_trained_model, predict_iris
from src.modeling.preparation import FEATURES_COLUMNS, TARGET_COLUMNS, prepare_dataset
from src.modeling.training import (
    build_logreg_pipeline,
    cross_validate_model,
    evaluate_classifier,
    save_training_artifacts,
)


@pytest.fixture
def sample_iris_df() -> pd.DataFrame:
    rows = []
    for _ in range(10):
        rows.append(
            {
                "sepal_length": 5.0,
                "sepal_width": 3.4,
                "petal_length": 1.5,
                "petal_width": 0.2,
                "species": "setosa",
            }
        )
        rows.append(
            {
                "sepal_length": 6.0,
                "sepal_width": 2.8,
                "petal_length": 4.5,
                "petal_width": 1.3,
                "species": "versicolor",
            }
        )
        rows.append(
            {
                "sepal_length": 6.7,
                "sepal_width": 3.1,
                "petal_length": 5.6,
                "petal_width": 2.1,
                "species": "virginica",
            }
        )
    return pd.DataFrame(rows)


def test_prepare_dataset_stratified_split(
    sample_iris_df: pd.DataFrame, tmp_path: Path
) -> None:
    csv_path = tmp_path / "iris_sample.csv"
    sample_iris_df.to_csv(csv_path, index=False)

    X_train, X_test, y_train, y_test = prepare_dataset(
        csv_path, test_size=0.2, random_state=42
    )

    assert len(X_train) == 24
    assert len(X_test) == 6
    assert list(X_train.columns) == FEATURES_COLUMNS
    assert y_train.name == TARGET_COLUMNS
    assert y_test.value_counts().to_dict() == {
        "setosa": 2,
        "versicolor": 2,
        "virginica": 2,
    }


def test_training_and_artifacts_pipeline(
    sample_iris_df: pd.DataFrame, tmp_path: Path
) -> None:
    X = sample_iris_df[FEATURES_COLUMNS]
    y = sample_iris_df[TARGET_COLUMNS]

    pipeline = build_logreg_pipeline(max_iter=200, random_state=42)
    cv_metrics = cross_validate_model(pipeline, X, y, cv_splits=3, random_state=42)
    assert cv_metrics["cv_f1_macro_mean"] >= 0.9

    pipeline.fit(X, y)
    metrics = evaluate_classifier(pipeline, X, y)
    assert metrics["accuracy"] >= 0.9

    model_path, metrics_path = save_training_artifacts(
        model=pipeline,
        metrics=metrics,
        model_path=tmp_path / "model.joblib",
        metrics_path=tmp_path / "metrics.json",
    )
    assert model_path.exists()
    assert metrics_path.exists()


def test_prediction_contracts_and_errors(
    sample_iris_df: pd.DataFrame, tmp_path: Path
) -> None:
    X = sample_iris_df[FEATURES_COLUMNS]
    y = sample_iris_df[TARGET_COLUMNS]

    pipeline = build_logreg_pipeline()
    pipeline.fit(X, y)

    shuffled_input = {
        "petal_width": 0.2,
        "sepal_length": 5.0,
        "petal_length": 1.5,
        "sepal_width": 3.4,
    }
    result = predict_iris(pipeline, shuffled_input)
    assert result["predicted_species"] == "setosa"
    assert pytest.approx(sum(result["probabilities"].values()), abs=1e-3) == 1.0

    with pytest.raises(ValueError):
        predict_iris(pipeline, {"sepal_length": 5.0, "sepal_width": 3.4})

    with pytest.raises(FileNotFoundError):
        load_trained_model(tmp_path / "inexistente.joblib")
