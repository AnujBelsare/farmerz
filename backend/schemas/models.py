"""Pydantic v2 schemas for the District Service API.

Covers:
  - Sub-task 2.1: DistrictItem, StatesResponse, DistrictsResponse
  - Sub-task 2.2: DistrictDataResponse
  - Sub-task 2.3: PredictRequest, PredictResponse (proxy)
"""

from typing import Optional

from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# Sub-task 2.1 — State / District lookup schemas
# Requirements: 1.1, 1.2
# ---------------------------------------------------------------------------


class DistrictItem(BaseModel):
    """A single district entry returned by GET /districts."""

    district_code: int = Field(..., description="Unique integer identifier for the district")
    district_name: str = Field(..., description="Human-readable district name")
    state_name: str = Field(..., description="State that the district belongs to")


class StatesResponse(BaseModel):
    """Response body for GET /states — deduplicated, alphabetically sorted state list."""

    states: list[str] = Field(..., description="Sorted list of unique state names")


class DistrictsResponse(BaseModel):
    """Response body for GET /districts — districts belonging to a given state."""

    districts: list[DistrictItem] = Field(
        ..., description="Districts sorted alphabetically by district_name"
    )


# ---------------------------------------------------------------------------
# Sub-task 2.2 — District data (soil + optional weather) schema
# Requirements: 2.1, 2.2, 2.3, 2.4, 2.5, 2.7, 2.8
# ---------------------------------------------------------------------------


class DistrictDataResponse(BaseModel):
    """Response body for GET /district-data/{district_code}.

    Required fields are always present (soil values + confidence metadata).
    Optional fields are included only when weather data was requested and
    successfully fetched; ``weather_error`` is set instead when the weather
    call fails.
    """

    # --- Required soil fields (always present) ---
    nitrogen: float = Field(..., description="Average nitrogen content in soil (kg/ha)")
    phosphorus: float = Field(..., description="Average phosphorus content in soil (kg/ha)")
    potassium: float = Field(..., description="Average potassium content in soil (kg/ha)")
    ph: float = Field(..., description="Average soil pH")

    # --- Confidence metadata (always present) ---
    data_confidence: str = Field(
        ...,
        description=(
            "Reliability label derived from total_soil_samples: "
            "'low' (<100), 'medium' (100–999), 'high' (1000–9999), 'very_high' (≥10000)"
        ),
    )
    total_soil_samples: int = Field(
        ..., description="Number of soil samples used to compute the district averages"
    )

    # --- Optional weather fields (present when lat/lon were supplied and fetch succeeded) ---
    temperature: Optional[float] = Field(None, description="Current temperature in °C")
    humidity: Optional[float] = Field(None, description="Current relative humidity (%)")
    rainfall: Optional[float] = Field(None, description="Rainfall in mm (live or IMD fallback)")
    rainfall_source: Optional[str] = Field(
        None,
        description="Origin of the rainfall value: 'live' or 'imd_fallback'",
    )

    # --- Error field (present when weather fetch failed) ---
    weather_error: Optional[str] = Field(
        None,
        description="Descriptive error message when the Live_Weather API call failed or timed out",
    )


# ---------------------------------------------------------------------------
# Sub-task 2.3 — Prediction proxy schemas
# Requirements: 8.1
# ---------------------------------------------------------------------------


class PredictRequest(BaseModel):
    """Request body for POST /predict — mirrors crop_ai/api.py PredictRequest exactly.

    Field ranges are kept identical to the upstream Crop_AI_Service so that
    validation behaviour is consistent regardless of which service the client
    calls directly.
    """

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


class PredictResponse(BaseModel):
    """Response body for POST /predict — passes the upstream Crop_AI_Service response through unchanged.

    ``extra = "allow"`` means any fields returned by the upstream service are
    forwarded to the caller without being stripped, so the proxy remains
    transparent even if the upstream response schema evolves.
    """

    model_config = {"extra": "allow"}
