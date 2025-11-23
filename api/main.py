from __future__ import annotations

import logging
import traceback

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from src.predict import MentalHealthPredictor

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class PredictRequest(BaseModel):
    text: str


app = FastAPI(
    title="Mental Health Prediction API",
    description="Predict mental health states using NLP + behavioral signals.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize predictor at module load
try:
    predictor = MentalHealthPredictor()
    logger.info("Predictor initialized successfully")
except Exception as e:
    logger.error(f"Failed to initialize predictor: {e}")
    logger.error(traceback.format_exc())
    predictor = None


@app.get("/health")
async def health():
    return {"status": "ok", "predictor_loaded": predictor is not None}


@app.post("/predict")
async def predict(request: PredictRequest):
    if predictor is None:
        raise HTTPException(
            status_code=503, detail="Predictor not initialized. Please check server logs."
        )
    try:
        result = predictor.predict(request.text)
        return result
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.error(f"Prediction error: {exc}")
        logger.error(traceback.format_exc())
        raise HTTPException(
            status_code=500, detail=f"Internal server error: {str(exc)}"
        ) from exc

