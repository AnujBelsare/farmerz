"""Weather data service for the District Service API.

Fetches live weather from OpenWeatherMap and applies an IMD historical
rainfall fallback when live rainfall is zero or negligible.

Sub-task 4.1 — fetch_weather using httpx (Requirements: 2.2, 2.8)
Sub-task 4.2 — IMD rainfall fallback logic (Requirements: 2.3, 2.4, 3.1, 3.2, 3.3)
"""

import os

import httpx
import pandas as pd

# ---------------------------------------------------------------------------
# Typed exception
# ---------------------------------------------------------------------------


class WeatherFetchError(Exception):
    """Raised when the OpenWeatherMap API call fails for any reason."""


# ---------------------------------------------------------------------------
# Module-level state — tests can monkeypatch _imd_df directly
# ---------------------------------------------------------------------------

_imd_df: pd.DataFrame | None = None


def _load_imd_data() -> pd.DataFrame:
    """Read the IMD rainfall CSV from the path given by ``IMD_LOOKUP_PATH``.

    Returns the loaded DataFrame.  Raises ``RuntimeError`` if the file cannot
    be found so that callers (and the FastAPI lifespan hook) get a clear
    message rather than a raw ``FileNotFoundError``.

    Requirements: 3.1
    """
    path = os.getenv("IMD_LOOKUP_PATH", "imd_rainfall_lookup.csv")
    try:
        df = pd.read_csv(path)
    except FileNotFoundError:
        raise RuntimeError(
            f"IMD rainfall lookup file not found at '{path}'. "
            "Set the IMD_LOOKUP_PATH environment variable to the correct path."
        )
    return df


# Load once at module import time.  Tests can monkeypatch ``_imd_df`` directly
# to avoid touching the filesystem.
_imd_df = _load_imd_data()


# ---------------------------------------------------------------------------
# Sub-task 4.1 — Live weather fetch
# ---------------------------------------------------------------------------


def fetch_weather(lat: float, lon: float) -> dict:
    """Fetch current weather from OpenWeatherMap for the given coordinates.

    Returns a dict with keys:
      - ``temperature`` (float): current temperature in °C
      - ``humidity`` (float): current relative humidity (%)
      - ``rainfall`` (float): rainfall in mm from ``rain.1h`` or ``rain.3h``,
        defaulting to ``0.0`` when the ``rain`` key is absent

    Raises:
        WeatherFetchError: on HTTP error, timeout, or any request-level failure.

    Requirements: 2.2, 2.8
    """
    key = os.getenv("OPENWEATHER_KEY", "")
    url = (
        f"https://api.openweathermap.org/data/2.5/weather"
        f"?lat={lat}&lon={lon}&appid={key}&units=metric"
    )
    try:
        response = httpx.get(url, timeout=5)
        response.raise_for_status()
    except httpx.HTTPStatusError as exc:
        raise WeatherFetchError(
            f"OpenWeatherMap returned HTTP {exc.response.status_code}"
        ) from exc
    except httpx.TimeoutException as exc:
        raise WeatherFetchError(
            "OpenWeatherMap request timed out after 5 seconds"
        ) from exc
    except httpx.RequestError as exc:
        raise WeatherFetchError(
            f"OpenWeatherMap request failed: {exc}"
        ) from exc

    data = response.json()
    main = data.get("main", {})
    rain = data.get("rain", {})

    # Prefer 1-hour accumulation; fall back to 3-hour; default to 0.0
    rainfall = rain.get("1h", rain.get("3h", 0.0))

    return {
        "temperature": float(main.get("temp", 0.0)),
        "humidity": float(main.get("humidity", 0.0)),
        "rainfall": float(rainfall),
    }


# ---------------------------------------------------------------------------
# Sub-task 4.2 — IMD rainfall fallback helpers
# ---------------------------------------------------------------------------


def get_imd_rainfall(district_code: int) -> float | None:
    """Return the annual_rainfall_mm for *district_code*, or ``None`` if not found.

    Requirements: 3.1, 3.2
    """
    assert _imd_df is not None, "IMD data not loaded"
    rows = _imd_df[_imd_df["district_code"] == district_code]
    if rows.empty:
        return None
    return float(rows.iloc[0]["annual_rainfall_mm"])


def apply_rainfall_fallback(
    raw_rainfall: float, district_code: int
) -> tuple[float, str]:
    """Apply IMD fallback logic and return ``(rainfall_value, rainfall_source)``.

    Rules (Requirement 3.3 — treat values < 0.1 mm as zero):
      - ``raw_rainfall < 0.1`` and IMD entry exists  → ``(imd_value, "imd_fallback")``
      - ``raw_rainfall < 0.1`` and no IMD entry       → ``(0.0, "live")``
      - ``raw_rainfall >= 0.1``                       → ``(raw_rainfall, "live")``

    Requirements: 2.3, 2.4, 3.2, 3.3
    """
    if raw_rainfall < 0.1:
        imd_value = get_imd_rainfall(district_code)
        if imd_value is not None:
            return (imd_value, "imd_fallback")
        return (0.0, "live")
    return (raw_rainfall, "live")
