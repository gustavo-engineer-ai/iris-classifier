from src.modeling.prediction import load_trained_model, predict_iris
from src.utils.logger import get_logger

logger = get_logger(__name__)


def main() -> None:
    model = load_trained_model()

    sample_flower = {
        "sepal_length": 5.1,
        "sepal_width": 3.5,
        "petal_length": 1.4,
        "petal_width": 0.2,
    }

    result = predict_iris(model, sample_flower)
    logger.info("Flor analisada: %s", sample_flower)
    logger.info("Espécie prevista: %s", result["predicted_species"])
    logger.info(
        "Confiança: %.4f | Baixa confiança: %s",
        result["confidence"],
        result["low_confidence"],
    )
    logger.info("Probabilidades: %s", result["probabilities"])
    if result["low_confidence"]:
        logger.warning(
            "Predição abaixo do limiar de confiança — encaminhar para revisão."
        )


if __name__ == "__main__":
    main()
