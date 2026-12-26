from src.data.database import engine
from src.data.ingestion import ingest_iris_data
from src.utils.logger import get_logger

logger = get_logger(__name__)


def main():
    inserted_rows = ingest_iris_data(engine)
    logger.info("Iris ingestion completed. Inserted rows: %d", inserted_rows)


if __name__ == "__main__":
    main()
