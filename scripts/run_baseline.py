from src.modeling.baseline import (
    evaluate_model,
    save_baseline_artifacts,
    train_baseline,
)
from src.modeling.preparation import prepare_dataset
from src.utils.logger import get_logger

logger = get_logger(__name__)


def main():
    X_train, X_test, y_train, y_test = prepare_dataset()
    model = train_baseline(X_train, y_train)
    metrics = evaluate_model(model, X_test, y_test)
    model_path, metrics_path = save_baseline_artifacts(model, metrics)

    logger.info(
        "Baseline completed! Accuracy: %.4f | F1-macro: %.4f",
        metrics["accuracy"],
        metrics["f1_macro"],
    )
    logger.info("Model saved to: %s", model_path)
    logger.info("Metrics saved to: %s", metrics_path)


if __name__ == "__main__":
    main()
