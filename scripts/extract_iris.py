from pathlib import Path

from src.data.extraction import extraction_iris, save_extracted_dataset
from src.utils.logger import get_logger

logger = get_logger(__name__)
OUTPUT_PATH = Path("data/raw/iris_extracted.csv")


def main():
    df = extraction_iris()
    saved_path = save_extracted_dataset(df, OUTPUT_PATH)
    logger.info(
        "Iris extraction completed! Rows: %d | Saved to: %s", len(df), saved_path
    )


if __name__ == "__main__":
    main()
