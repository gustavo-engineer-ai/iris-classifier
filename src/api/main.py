from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException

from src.api.schemas import IrisFeaturesRequest, IrisPredictionResponse
from src.modeling.prediction import DEFAULT_MODEL_PATH, load_trained_model, predict_iris
from src.utils.logger import get_logger

logger = get_logger(__name__)
ml_models: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Carregando modelo treinado em memória: %s", DEFAULT_MODEL_PATH)
    ml_models["iris"] = load_trained_model(DEFAULT_MODEL_PATH)
    logger.info("Modelo carregado e pronto para inferência.")
    yield
    ml_models.clear()
    logger.info("Recursos de modelo liberados.")


app = FastAPI(
    title="Iris Classifier API",
    description="API REST para classificação de espécies de flores Iris em produção.",
    version="2.0.0",
    lifespan=lifespan,
)


@app.get("/health")
def health_check() -> dict[str, str | bool]:
    return {
        "status": "ok",
        "model_loaded": "iris" in ml_models,
    }


@app.post("/predict", response_model=IrisPredictionResponse)
def predict(features: IrisFeaturesRequest) -> IrisPredictionResponse:
    if "iris" not in ml_models:
        logger.error("Tentativa de predição sem modelo carregado.")
        raise HTTPException(
            status_code=503, detail="Modelo não está carregado no servidor."
        )

    result = predict_iris(ml_models["iris"], features.model_dump())
    logger.info(
        "Predição realizada: %s | Confiança: %.4f | Baixa confiança: %s",
        result["predicted_species"],
        result["confidence"],
        result["low_confidence"],
    )
    return IrisPredictionResponse(**result)
