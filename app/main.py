import logging
from pathlib import Path
from typing import Dict, List

import joblib
import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, model_validator


LOGGER = logging.getLogger("epl-model-api")
logging.basicConfig(level=logging.INFO)

ROOT_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT_DIR / "model.joblib"


def _load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model file not found at {MODEL_PATH}")
    LOGGER.info("Loading model from %s", MODEL_PATH)
    return joblib.load(MODEL_PATH)


model = _load_model()

FEATURE_NAMES: List[str] = model.get_booster().feature_names  # type: ignore[attr-defined]
CLASSES: List[int] = model.classes_.tolist()  # type: ignore[attr-defined]


class PredictionRequest(BaseModel):
    features: Dict[str, float] = Field(
        ...,
        description="Mapping of feature name to numeric value. "
        "All model features must be supplied.",
    )

    @model_validator(mode="after")
    def validate_features(self):
        missing = [name for name in FEATURE_NAMES if name not in self.features]
        extra = [name for name in self.features if name not in FEATURE_NAMES]
        if missing:
            raise ValueError(f"Missing features: {missing}")
        if extra:
            raise ValueError(f"Unexpected features: {extra}")
        return self


class PredictionResponse(BaseModel):
    prediction: int
    class_probabilities: Dict[int, float]


app = FastAPI(
    title="EPL Match Outcome API",
    description="FastAPI service for EPL model predictions.",
    version="1.0.0",
)


@app.get("/health")
async def health():
    return {"status": "ok"}


@app.post("/predict", response_model=PredictionResponse)
async def predict(request: PredictionRequest):
    try:
        features_ordered = np.array([[request.features[name] for name in FEATURE_NAMES]])
        prediction = model.predict(features_ordered)[0]
        probabilities = model.predict_proba(features_ordered)[0]
        probs_dict = {int(cls): float(prob) for cls, prob in zip(CLASSES, probabilities)}
        return PredictionResponse(
            prediction=int(prediction),
            class_probabilities=probs_dict,
        )
    except Exception as exc:
        LOGGER.exception("Prediction failed")
        raise HTTPException(status_code=500, detail=str(exc)) from exc


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app.main:app", host="0.0.0.0", port=8000, reload=True)

