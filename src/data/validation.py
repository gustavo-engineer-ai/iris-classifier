import pandas as pd
from sqlalchemy import text
from sqlalchemy.engine import Engine

EXPECTED_COLUMNS = {
    "sample_id",
    "source_dataset",
    "source_sample_id",
    "sepal_length",
    "sepal_width",
    "petal_length",
    "petal_width",
    "species",
}

FEATURE_COLUMNS = [
    "sepal_length",
    "sepal_width",
    "petal_length",
    "petal_width",
]

ALLOWED_SPECIES = {"setosa", "versicolor", "virginica"}


def load_iris_from_db(engine: Engine) -> pd.DataFrame:
    query = text(
        """
        SELECT
            sample_id,
            source_dataset,
            source_sample_id,
            sepal_length,
            sepal_width,
            petal_length,
            petal_width,
            species
        FROM iris_sample
        ORDER BY sample_id
        """
    )
    with engine.connect() as connection:
        return pd.read_sql_query(query, connection)


def validate_iris_dataframe(df: pd.DataFrame) -> None:
    if df.empty:
        raise ValueError("Validation failed: iris_sample table is empty.")

    missing_columns = EXPECTED_COLUMNS - set(df.columns)
    if missing_columns:
        raise ValueError(
            f"Validation failed: missing columns {sorted(missing_columns)}"
        )

    if df.isnull().any().any():
        raise ValueError("Validation failed: dataset contains null values.")

    for col in FEATURE_COLUMNS:
        if (df[col] <= 0).any():
            raise ValueError(
                f"Validation failed: column '{col}' contains non-positive values."
            )

    invalid_species = set(df["species"].unique()) - ALLOWED_SPECIES
    if invalid_species:
        raise ValueError(
            f"Validation failed: unexpected species {sorted(invalid_species)}"
        )

    if df.duplicated(subset=["source_dataset", "source_sample_id"]).any():
        raise ValueError(
            "Validation failed: duplicate (source_dataset, source_sample_id) found."
        )
