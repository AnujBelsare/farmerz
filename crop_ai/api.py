"""FastAPI application for the crop recommendation system."""

import logging
from contextlib import asynccontextmanager
from typing import List

from fastapi import FastAPI, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, field_validator

from crop_ai.inference import InferenceEngine

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Lifespan — eager artifact loading on startup
# ---------------------------------------------------------------------------

_engine = InferenceEngine()


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load model artifacts once at startup so the first request isn't slow."""
    try:
        _engine._load_artifacts()
        logger.info("Model artifacts loaded successfully at startup.")
    except FileNotFoundError as exc:
        logger.warning("Artifacts not found at startup (will retry on first request): %s", exc)
    yield


# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------

app = FastAPI(
    title="Crop Recommendation API",
    description=(
        "Given soil and climate parameters, returns ranked crop recommendations "
        "powered by an XGBoost classifier trained on Indian agricultural data."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Pydantic models
# ---------------------------------------------------------------------------

class PredictRequest(BaseModel):
    nitrogen: float = Field(..., ge=0, le=140, description="Nitrogen content in soil (kg/ha)")
    phosphorus: float = Field(..., ge=0, le=145, description="Phosphorus content in soil (kg/ha)")
    potassium: float = Field(..., ge=0, le=205, description="Potassium content in soil (kg/ha)")
    temperature: float = Field(..., ge=0, le=50, description="Temperature in °C")
    humidity: float = Field(..., ge=0, le=100, description="Relative humidity (%)")
    rainfall: float = Field(..., ge=0, le=3000, description="Annual rainfall (mm)")
    ph: float = Field(..., ge=0, le=14, description="Soil pH")

    model_config = {
        "json_schema_extra": {
            "example": {
                "nitrogen": 90,
                "phosphorus": 42,
                "potassium": 43,
                "temperature": 20.87,
                "humidity": 82.0,
                "rainfall": 202.93,
                "ph": 6.5,
            }
        }
    }


class CropRecommendation(BaseModel):
    rank: int = Field(..., description="Rank by confidence (1 = best)")
    crop: str = Field(..., description="Recommended crop name")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Model confidence score")
    confidence_pct: str = Field(..., description="Confidence as a percentage string")


class PredictResponse(BaseModel):
    recommendations: List[CropRecommendation]
    top_crop: str = Field(..., description="Single best crop recommendation")


class AllCropsResponse(BaseModel):
    crops: List[CropRecommendation]
    input_summary: dict


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    version: str

    model_config = {"protected_namespaces": ()}


class ErrorResponse(BaseModel):
    detail: str
    code: str


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.get(
    "/health",
    response_model=HealthResponse,
    summary="Health check",
    tags=["System"],
)
async def health() -> HealthResponse:
    """Returns API health status and whether the model is loaded."""
    return HealthResponse(
        status="ok",
        model_loaded=_engine._model is not None,
        version=app.version,
    )


@app.post(
    "/predict",
    response_model=PredictResponse,
    summary="Top-3 crop recommendations",
    tags=["Prediction"],
    responses={
        422: {"description": "Validation error — invalid input values"},
        503: {"description": "Model artifacts not loaded"},
        500: {"description": "Internal server error"},
    },
)
async def predict(request: PredictRequest) -> PredictResponse:
    """
    Given soil and climate parameters, returns the **top 3** crop recommendations
    with confidence scores.

    - All numeric fields are validated against realistic agronomic ranges.
    - Confidence scores sum to 1.0 across all possible crops.
    """
    input_dict = request.model_dump()
    try:
        results = _engine.predict(input_dict)
    except FileNotFoundError as exc:
        logger.error("Model artifacts missing: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model artifacts not found. Run training first.",
        )
    except Exception as exc:
        logger.error("Prediction failed: %s", exc, exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Prediction failed due to an internal error.",
        )

    recommendations = [
        CropRecommendation(
            rank=i + 1,
            crop=r["crop"],
            confidence=round(r["confidence"], 4),
            confidence_pct=f"{r['confidence'] * 100:.1f}%",
        )
        for i, r in enumerate(results)
    ]
    return PredictResponse(
        recommendations=recommendations,
        top_crop=recommendations[0].crop,
    )


@app.post(
    "/predict/all",
    response_model=AllCropsResponse,
    summary="All crops ranked by confidence",
    tags=["Prediction"],
    responses={
        422: {"description": "Validation error — invalid input values"},
        503: {"description": "Model artifacts not loaded"},
        500: {"description": "Internal server error"},
    },
)
async def predict_all(request: PredictRequest) -> AllCropsResponse:
    """
    Returns **all crops** ranked by confidence score, not just the top 3.
    Useful for displaying a full probability distribution in your app.
    """
    import numpy as np

    input_dict = request.model_dump()
    try:
        if _engine._model is None:
            _engine._load_artifacts()

        feature_values = [[float(input_dict.get(k, 0.0)) for k in _engine._feature_cols]]
        X = _engine._scaler.transform(feature_values)
        proba = _engine._model.predict_proba(X)[0]
        classes = _engine._encoder.classes_

        sorted_indices = np.argsort(proba)[::-1]
        all_crops = [
            CropRecommendation(
                rank=i + 1,
                crop=str(classes[idx]),
                confidence=round(float(proba[idx]), 4),
                confidence_pct=f"{float(proba[idx]) * 100:.1f}%",
            )
            for i, idx in enumerate(sorted_indices)
        ]
    except FileNotFoundError as exc:
        logger.error("Model artifacts missing: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model artifacts not found. Run training first.",
        )
    except Exception as exc:
        logger.error("predict/all failed: %s", exc, exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Prediction failed due to an internal error.",
        )

    return AllCropsResponse(
        crops=all_crops,
        input_summary={k: round(v, 3) for k, v in input_dict.items()},
    )
