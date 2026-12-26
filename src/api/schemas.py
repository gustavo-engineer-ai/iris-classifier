from pydantic import BaseModel, Field


class IrisFeaturesRequest(BaseModel):
    sepal_length: float = Field(
        ..., gt=0, le=20.0, description="Comprimento da sépala em cm"
    )
    sepal_width: float = Field(
        ..., gt=0, le=20.0, description="Largura da sépala em cm"
    )
    petal_length: float = Field(
        ..., gt=0, le=20.0, description="Comprimento da pétala em cm"
    )
    petal_width: float = Field(
        ..., gt=0, le=20.0, description="Largura da pétala em cm"
    )


class IrisPredictionResponse(BaseModel):
    predicted_species: str
    confidence: float
    low_confidence: bool
    probabilities: dict[str, float]
