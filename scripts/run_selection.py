import json
from pathlib import Path

from src.modeling.preparation import DEFAULT_DATA_PATH, prepare_dataset
from src.modeling.selection import build_candidate_pipelines, select_best_model
from src.utils.logger import get_logger

logger = get_logger(__name__)
DEFAULT_COMPARISON_PATH = Path("reports/model_comparison.json")


def main() -> None:
    X_train, _, y_train, _ = prepare_dataset(DEFAULT_DATA_PATH)

    candidates = build_candidate_pipelines(random_state=42)
    best_name, _, comparison = select_best_model(
        candidates=candidates,
        X_train=X_train,
        y_train=y_train,
    )

    report = {
        "best_model": best_name,
        "candidates": comparison,
    }

    DEFAULT_COMPARISON_PATH.parent.mkdir(parents=True, exist_ok=True)
    with DEFAULT_COMPARISON_PATH.open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=2)

    for name, scores in comparison.items():
        logger.info(
            "[%s] CV F1-Macro: %.4f (+/- %.4f)",
            name,
            scores["cv_f1_macro_mean"],
            scores["cv_f1_macro_std"],
        )
    logger.info("Modelo campeão na validação cruzada: %s", best_name)
    logger.info("Relatório salvo em: %s", DEFAULT_COMPARISON_PATH)


if __name__ == "__main__":
    main()
