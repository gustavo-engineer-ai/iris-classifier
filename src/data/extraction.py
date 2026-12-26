from pathlib import Path

import pandas as pd
from sqlalchemy import text
from sqlalchemy.engine import Engine

from src.data.database import engine

MODEL_COLUMNS = [
    "sepal_length",
    "sepal_width",
    "petal_length",
    "petal_width",
    "species",
]


def extraction_iris(db_engine: Engine = engine) -> pd.DataFrame:
    query = text(
        """
        SELECT
            sepal_length,
            sepal_width,
            petal_length,
            petal_width,
            species
        FROM public.iris_sample
        ORDER BY source_sample_id
        """
    )
    with db_engine.connect() as connection:
        df = pd.read_sql_query(query, connection)
        return df[MODEL_COLUMNS]


def save_extracted_dataset(df: pd.DataFrame, output_path: Path) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    return output_path
