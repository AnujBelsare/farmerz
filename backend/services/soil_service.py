"""Soil data service for the District Service API.

Loads ``district_soil_lookup.csv`` at module import time and exposes three
public helpers used by the FastAPI route handlers in ``backend/main.py``.

Requirements: 1.1, 1.2, 1.4, 1.5, 2.1, 2.7
"""

import os

import pandas as pd

from backend.schemas.models import DistrictItem

# ---------------------------------------------------------------------------
# Module-level state
# ---------------------------------------------------------------------------

_df: pd.DataFrame | None = None


def _load_data() -> pd.DataFrame:
    """Read the CSV from the path given by the ``SOIL_LOOKUP_PATH`` env var.

    Returns the loaded DataFrame.  Raises ``RuntimeError`` if the file cannot
    be found so that callers (and the FastAPI lifespan hook) get a clear
    message rather than a raw ``FileNotFoundError``.
    """
    path = os.getenv("SOIL_LOOKUP_PATH", "district_soil_lookup.csv")
    try:
        df = pd.read_csv(path)
    except FileNotFoundError:
        raise RuntimeError(
            f"Soil lookup file not found at '{path}'. "
            "Set the SOIL_LOOKUP_PATH environment variable to the correct path."
        )
    return df


# Load once at module import time.  Tests can monkeypatch ``_df`` directly to
# avoid touching the filesystem.
_df = _load_data()


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def get_all_states() -> list[str]:
    """Return a deduplicated, alphabetically sorted list of state names.

    Requirements: 1.1
    """
    assert _df is not None, "Soil data not loaded"
    return sorted(_df["state_name"].dropna().unique().tolist())


def get_districts_by_state(state: str) -> list[DistrictItem]:
    """Return districts belonging to *state*, sorted by ``district_name``.

    Returns an empty list when *state* is not found in the dataset.

    Requirements: 1.2, 1.4
    """
    assert _df is not None, "Soil data not loaded"
    subset = _df[_df["state_name"] == state].sort_values("district_name")
    return [
        DistrictItem(
            district_code=int(row["district_code"]),
            district_name=str(row["district_name"]),
            state_name=str(row["state_name"]),
        )
        for _, row in subset.iterrows()
    ]


def get_soil_by_district(district_code: int) -> dict | None:
    """Return soil fields for *district_code*, or ``None`` if not found.

    The returned dict contains the keys: ``nitrogen``, ``phosphorus``,
    ``potassium``, ``ph``, ``data_confidence``, ``total_soil_samples``.

    Requirements: 2.1, 2.7
    """
    assert _df is not None, "Soil data not loaded"
    rows = _df[_df["district_code"] == district_code]
    if rows.empty:
        return None
    row = rows.iloc[0]
    return {
        "nitrogen": float(row["nitrogen"]),
        "phosphorus": float(row["phosphorus"]),
        "potassium": float(row["potassium"]),
        "ph": float(row["ph"]),
        "data_confidence": str(row["data_confidence"]),
        "total_soil_samples": int(row["total_soil_samples"]),
    }
