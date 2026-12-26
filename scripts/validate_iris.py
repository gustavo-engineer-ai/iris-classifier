from src.data.database import engine
from src.data.validation import load_iris_from_db, validate_iris_dataframe
from src.utils.logger import get_logger

logger = get_logger(__name__)


def main():
    df = load_iris_from_db(engine)
    validate_iris_dataframe(df)
    logger.info(
        "Iris validation passed successfully! Total validated rows: %d", len(df)
    )


if __name__ == "__main__":
    main()
