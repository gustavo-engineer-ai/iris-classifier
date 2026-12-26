from src.modeling.preparation import DEFAULT_DATA_PATH, prepare_dataset
from src.modeling.training import (
    build_logreg_pipeline,
    cross_validate_model,
    evaluate_classifier,
    save_training_artifacts,
)
from src.utils.logger import get_logger

logger = get_logger(__name__)


def main() -> None:
    X_train, X_test, y_train, y_test = prepare_dataset(DEFAULT_DATA_PATH)

    pipeline = build_logreg_pipeline()
    cv_metrics = cross_validate_model(pipeline, X_train, y_train)

    pipeline.fit(X_train, y_train)
    metrics = evaluate_classifier(pipeline, X_test, y_test)
    metrics["cross_validation"] = cv_metrics

    model_path, metrics_path = save_training_artifacts(pipeline, metrics)

    logger.info(
        "CV F1-Macro: %.4f (+/- %.4f)",
        cv_metrics["cv_f1_macro_mean"],
        cv_metrics["cv_f1_macro_std"],
    )
    logger.info(
        "Test Accuracy: %.4f | Test F1-Macro: %.4f",
        metrics["accuracy"],
        metrics["f1_macro"],
    )
    logger.info("Modelo salvo em: %s", model_path)
    logger.info("Métricas salvas em: %s", metrics_path)


if __name__ == "__main__":
    main()
