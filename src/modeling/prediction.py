from pathlib import Path

import joblib
import pandas as pd
from sklearn.pipeline import Pipeline

from src.modeling.preparation import FEATURES_COLUMNS
from src.modeling.training import DEFAULT_MODEL_PATH

DEFAULT_CONFIDENCE_THRESHOLD = 0.60


def load_trained_model(model_path: Path = DEFAULT_MODEL_PATH) -> Pipeline:
    if not model_path.exists():
        raise FileNotFoundError(f"Modelo treinado não encontrado em: {model_path}")
    return joblib.load(model_path)


def predict_iris(
    model: Pipeline,
    features: dict[str, float] | pd.DataFrame,
    confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
) -> dict:
    if isinstance(features, dict):
        df = pd.DataFrame([features])
    else:
        df = features.copy()

    missing_cols = [col for col in FEATURES_COLUMNS if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Colunas obrigatórias ausentes: {missing_cols}")

    df = df[FEATURES_COLUMNS]

    predicted_species = str(model.predict(df)[0])
    probabilities = model.predict_proba(df)[0]
    classes = [str(c) for c in model.classes_]

    probs_dict = {
        label: round(float(prob), 4) for label, prob in zip(classes, probabilities)
    }
    confidence = max(probs_dict.values())

    return {
        "predicted_species": predicted_species,
        "confidence": confidence,
        "low_confidence": confidence < confidence_threshold,
        "probabilities": probs_dict,
    }
