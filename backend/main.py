"""District Service — FastAPI application for district lookup, soil data, weather, and prediction proxy.

Sub-task 6.1 — Lifespan startup (Requirements: 1.5, 3.1, 7.7)
Sub-task 6.2 — GET /health (Requirement: 7.6)
Sub-task 6.3 — GET /states (Requirement: 1.1)
Sub-task 6.4 — GET /districts (Requirements: 1.2, 1.3, 1.4)
Sub-task 6.5 — GET /district-data/{district_code} (Requirements: 2.1–2.8)
Sub-task 6.6 — POST /predict (Requirements: 8.1, 8.2, 8.3)
Sub-task 6.7 — CORS middleware (Requirement: 7.1)
"""

import logging
import sys
from contextlib import asynccontextmanager
from typing import Optional

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

# Load environment variables from backend/.env (if present)
load_dotenv("backend/.env")

from backend.schemas.models import (
    DistrictDataResponse,
    DistrictsResponse,
    PredictRequest,
    StatesResponse,
)
from backend.services import model_service, soil_service, weather_service
from backend.services.model_service import CropAIUnavailableError
from backend.services.weather_service import WeatherFetchError

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Sub-task 6.1 — Lifespan startup
# Requirements: 1.5, 3.1, 7.7
# ---------------------------------------------------------------------------


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load lookup datasets once at startup; exit with code 1 if either fails."""
    # Load soil dataset
    try:
        df = soil_service._load_data()
        soil_service._df = df
        logger.info("Soil lookup dataset loaded successfully (%d rows).", len(df))
    except RuntimeError as exc:
        logger.error("Failed to load soil lookup dataset: %s", exc)
        sys.exit(1)

    # Load IMD rainfall dataset
    try:
        imd_df = weather_service._load_imd_data()
        weather_service._imd_df = imd_df
        logger.info("IMD rainfall dataset loaded successfully (%d rows).", len(imd_df))
    except RuntimeError as exc:
        logger.error("Failed to load IMD rainfall dataset: %s", exc)
        sys.exit(1)

    yield


# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------

app = FastAPI(
    title="District Service API",
    description=(
        "Serves district lookup, soil data, weather, and prediction proxy endpoints "
        "for the KhetAI district-based crop recommendation feature."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

# Sub-task 6.7 — CORS middleware (Requirement: 7.1)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Sub-task 6.2 — GET /health
# Requirement: 7.6
# ---------------------------------------------------------------------------


@app.get(
    "/health",
    summary="Health check",
    tags=["System"],
)
async def health() -> dict:
    """Return ``{"status": "ok"}`` when the service is running and both datasets are loaded."""
    return {"status": "ok"}


# ---------------------------------------------------------------------------
# Sub-task 6.3 — GET /states
# Requirement: 1.1
# ---------------------------------------------------------------------------


@app.get(
    "/states",
    response_model=StatesResponse,
    summary="List all states",
    tags=["Lookup"],
)
async def get_states() -> StatesResponse:
    """Return a deduplicated, alphabetically sorted list of all state names."""
    states = soil_service.get_all_states()
    return StatesResponse(states=states)


# ---------------------------------------------------------------------------
# Sub-task 6.4 — GET /districts
# Requirements: 1.2, 1.3, 1.4
# ---------------------------------------------------------------------------


@app.get(
    "/districts",
    response_model=DistrictsResponse,
    summary="List districts for a state",
    tags=["Lookup"],
    responses={
        422: {"description": "Validation error — state query parameter is missing"},
    },
)
async def get_districts(
    state: str = Query(..., description="State name to filter districts by"),
) -> DistrictsResponse:
    """Return districts belonging to *state*, sorted alphabetically by district name.

    An empty list is returned (HTTP 200) when *state* does not match any entry
    in the Soil_Lookup dataset.  FastAPI automatically returns HTTP 422 when
    the required ``state`` query parameter is absent.
    """
    districts = soil_service.get_districts_by_state(state)
    return DistrictsResponse(districts=districts)


# ---------------------------------------------------------------------------
# Sub-task 6.5 — GET /district-data/{district_code}
# Requirements: 2.1–2.8
# ---------------------------------------------------------------------------


@app.get(
    "/district-data/{district_code}",
    response_model=DistrictDataResponse,
    summary="Get soil and optional weather data for a district",
    tags=["District Data"],
    responses={
        404: {"description": "District not found"},
    },
)
async def get_district_data(
    district_code: int,
    lat: Optional[float] = None,
    lon: Optional[float] = None,
) -> DistrictDataResponse:
    """Return soil fields for *district_code*, optionally enriched with live weather.

    - Always includes: ``nitrogen``, ``phosphorus``, ``potassium``, ``ph``,
      ``data_confidence``, ``total_soil_samples``.
    - When ``lat`` and ``lon`` are provided, also includes ``temperature``,
      ``humidity``, ``rainfall``, ``rainfall_source`` (or ``weather_error`` on failure).
    - Returns HTTP 404 when *district_code* is not in the Soil_Lookup dataset.
    """
    soil = soil_service.get_soil_by_district(district_code)
    if soil is None:
        raise HTTPException(status_code=404, detail="District not found")

    # Base response fields (always present)
    response_kwargs: dict = {
        "nitrogen": soil["nitrogen"],
        "phosphorus": soil["phosphorus"],
        "potassium": soil["potassium"],
        "ph": soil["ph"],
        "data_confidence": soil["data_confidence"],
        "total_soil_samples": soil["total_soil_samples"],
    }

    # Optional weather enrichment
    if lat is not None and lon is not None:
        try:
            weather = weather_service.fetch_weather(lat, lon)
            raw_rainfall = weather["rainfall"]
            rainfall, rainfall_source = weather_service.apply_rainfall_fallback(
                raw_rainfall, district_code
            )
            response_kwargs["temperature"] = weather["temperature"]
            response_kwargs["humidity"] = weather["humidity"]
            response_kwargs["rainfall"] = rainfall
            response_kwargs["rainfall_source"] = rainfall_source
        except WeatherFetchError as exc:
            response_kwargs["weather_error"] = str(exc)

    return DistrictDataResponse(**response_kwargs)


# ---------------------------------------------------------------------------
# Sub-task 6.6 — POST /predict
# Requirements: 8.1, 8.2, 8.3
# ---------------------------------------------------------------------------


@app.post(
    "/predict",
    summary="Crop prediction proxy",
    tags=["Prediction"],
    responses={
        503: {"description": "Crop AI service unavailable"},
    },
)
async def predict(request: PredictRequest) -> JSONResponse:
    """Forward the 7-field prediction request to the Crop_AI_Service and return its response.

    Returns HTTP 503 when the upstream Crop_AI_Service is unreachable or
    returns a non-2xx status code.
    """
    try:
        result = model_service.proxy_predict(request.model_dump())
    except CropAIUnavailableError:
        raise HTTPException(status_code=503, detail="Crop AI service unavailable")
    return JSONResponse(content=result)
