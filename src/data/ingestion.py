from sklearn.datasets import load_iris
from sqlalchemy import text
from sqlalchemy.engine import Engine

SOURCE_DATASET = "iris_sklearn"


def load_iris_records() -> list[dict]:
    iris = load_iris(as_frame=True)
    df = iris.frame.copy()

    df = df.rename(
        columns={
            "sepal length (cm)": "sepal_length",
            "sepal width (cm)": "sepal_width",
            "petal length (cm)": "petal_length",
            "petal width (cm)": "petal_width",
        }
    )

    df["species"] = df["target"].map(lambda idx: iris.target_names[idx])
    df["source_dataset"] = SOURCE_DATASET
    df["source_sample_id"] = df.index.astype(int)

    columns = [
        "source_dataset",
        "source_sample_id",
        "sepal_length",
        "sepal_width",
        "petal_length",
        "petal_width",
        "species",
    ]
    return df[columns].to_dict(orient="records")


def ingest_iris_data(engine: Engine) -> int:
    records = load_iris_records()

    insert_sql = text(
        """
        INSERT INTO iris_sample (
            source_dataset,
            source_sample_id,
            sepal_length,
            sepal_width,
            petal_length,
            petal_width,
            species
        )
        VALUES (
            :source_dataset,
            :source_sample_id,
            :sepal_length,
            :sepal_width,
            :petal_length,
            :petal_width,
            :species
        )
        ON CONFLICT (source_dataset, source_sample_id) DO NOTHING
        """
    )

    with engine.begin() as connection:
        result = connection.execute(insert_sql, records)
        return result.rowcount
