from sqlalchemy import text

from src.data.database import engine
from src.utils.logger import get_logger

logger = get_logger(__name__)


def main():
    with engine.connect() as connection:
        result = connection.execute(text("SELECT 1"))
        value = result.scalar_one()

    logger.info("Database connection successful: %s", value)


if __name__ == "__main__":
    main()
