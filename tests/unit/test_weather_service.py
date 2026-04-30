"""Unit tests for backend/services/weather_service.py.

All tests monkeypatch ``backend.services.weather_service._imd_df`` directly
so that no real CSV file is required during the test run.  ``httpx.get`` is
mocked where needed to avoid real network calls.

Requirements: 2.3, 2.4, 3.2, 3.3
"""

import json
from unittest.mock import MagicMock, patch

import httpx
import pandas as pd
import pytest

import backend.services.weather_service as weather_service
from backend.services.weather_service import (
    WeatherFetchError,
    apply_rainfall_fallback,
    fetch_weather,
    get_imd_rainfall,
)

# ---------------------------------------------------------------------------
# Shared fixture — small in-memory IMD DataFrame
# ---------------------------------------------------------------------------

IMD_DATA = {
    "district_code": [101, 102, 201, 202, 745],
    "annual_rainfall_mm": [850.5, 1200.0, 650.0, 980.0, 1100.0],
}


@pytest.fixture(autouse=True)
def mock_imd_df(monkeypatch):
    """Replace the module-level _imd_df with our sample DataFrame for every test."""
    df = pd.DataFrame(IMD_DATA)
    monkeypatch.setattr(weather_service, "_imd_df", df)
    return df


# ---------------------------------------------------------------------------
# Tests for apply_rainfall_fallback()
# ---------------------------------------------------------------------------


class TestApplyRainfallFallback:
    def test_imd_fallback_triggered_when_rainfall_zero_and_entry_exists(self):
        """When rainfall is 0.0 and an IMD entry exists, return IMD value with 'imd_fallback'."""
        value, source = apply_rainfall_fallback(0.0, 101)
        assert value == pytest.approx(850.5)
        assert source == "imd_fallback"

    def test_imd_fallback_triggered_when_rainfall_below_threshold(self):
        """Rainfall < 0.1 should trigger IMD fallback (Requirement 3.3)."""
        value, source = apply_rainfall_fallback(0.05, 102)
        assert value == pytest.approx(1200.0)
        assert source == "imd_fallback"

    def test_no_fallback_when_rainfall_above_threshold(self):
        """When rainfall >= 0.1, return raw rainfall with source 'live'."""
        value, source = apply_rainfall_fallback(5.0, 101)
        assert value == pytest.approx(5.0)
        assert source == "live"

    def test_no_fallback_when_rainfall_exactly_at_threshold(self):
        """Rainfall exactly 0.1 should NOT trigger fallback (boundary check)."""
        value, source = apply_rainfall_fallback(0.1, 101)
        assert value == pytest.approx(0.1)
        assert source == "live"

    def test_live_source_when_no_imd_entry_and_rainfall_zero(self):
        """When rainfall is 0.0 and no IMD entry exists, return (0.0, 'live')."""
        value, source = apply_rainfall_fallback(0.0, 9999)
        assert value == pytest.approx(0.0)
        assert source == "live"

    def test_live_source_when_no_imd_entry_and_rainfall_below_threshold(self):
        """When rainfall < 0.1 and no IMD entry exists, return (0.0, 'live')."""
        value, source = apply_rainfall_fallback(0.05, 9999)
        assert value == pytest.approx(0.0)
        assert source == "live"

    def test_large_rainfall_returns_live(self):
        """Large rainfall values should always return 'live' source."""
        value, source = apply_rainfall_fallback(250.0, 101)
        assert value == pytest.approx(250.0)
        assert source == "live"


# ---------------------------------------------------------------------------
# Tests for get_imd_rainfall()
# ---------------------------------------------------------------------------


class TestGetImdRainfall:
    def test_known_district_returns_correct_value(self):
        """A known district_code must return its annual_rainfall_mm."""
        result = get_imd_rainfall(101)
        assert result == pytest.approx(850.5)

    def test_unknown_district_returns_none(self):
        """An unknown district_code must return None."""
        result = get_imd_rainfall(9999)
        assert result is None

    def test_district_745_returns_correct_value(self):
        """District 745 should return 1100.0."""
        result = get_imd_rainfall(745)
        assert result == pytest.approx(1100.0)


# ---------------------------------------------------------------------------
# Tests for fetch_weather()
# ---------------------------------------------------------------------------


def _make_mock_response(json_data: dict, status_code: int = 200) -> MagicMock:
    """Build a mock httpx.Response-like object."""
    mock_resp = MagicMock()
    mock_resp.status_code = status_code
    mock_resp.json.return_value = json_data
    mock_resp.raise_for_status = MagicMock()  # no-op for 200
    return mock_resp


class TestFetchWeather:
    def test_returns_correct_dict_structure_on_success(self):
        """fetch_weather must return a dict with temperature, humidity, rainfall."""
        payload = {
            "main": {"temp": 28.5, "humidity": 72.0},
            "rain": {"1h": 3.2},
        }
        with patch("httpx.get", return_value=_make_mock_response(payload)):
            result = fetch_weather(12.97, 77.59)

        assert set(result.keys()) == {"temperature", "humidity", "rainfall"}
        assert result["temperature"] == pytest.approx(28.5)
        assert result["humidity"] == pytest.approx(72.0)
        assert result["rainfall"] == pytest.approx(3.2)

    def test_rainfall_defaults_to_zero_when_rain_key_absent(self):
        """When the 'rain' key is missing from the response, rainfall must default to 0.0."""
        payload = {
            "main": {"temp": 22.0, "humidity": 60.0},
            # no 'rain' key
        }
        with patch("httpx.get", return_value=_make_mock_response(payload)):
            result = fetch_weather(12.97, 77.59)

        assert result["rainfall"] == pytest.approx(0.0)

    def test_rainfall_uses_3h_when_1h_absent(self):
        """When 'rain.1h' is absent but 'rain.3h' is present, use 3h value."""
        payload = {
            "main": {"temp": 25.0, "humidity": 80.0},
            "rain": {"3h": 7.5},
        }
        with patch("httpx.get", return_value=_make_mock_response(payload)):
            result = fetch_weather(12.97, 77.59)

        assert result["rainfall"] == pytest.approx(7.5)

    def test_weather_fetch_error_raised_on_http_status_error(self):
        """WeatherFetchError must be raised when httpx raises HTTPStatusError."""
        mock_request = MagicMock()
        mock_response = MagicMock()
        mock_response.status_code = 401

        http_error = httpx.HTTPStatusError(
            "401 Unauthorized", request=mock_request, response=mock_response
        )
        with patch("httpx.get", side_effect=http_error):
            with pytest.raises(WeatherFetchError):
                fetch_weather(12.97, 77.59)

    def test_weather_fetch_error_raised_on_timeout(self):
        """WeatherFetchError must be raised when httpx raises TimeoutException."""
        timeout_error = httpx.TimeoutException("timed out")
        with patch("httpx.get", side_effect=timeout_error):
            with pytest.raises(WeatherFetchError):
                fetch_weather(12.97, 77.59)

    def test_weather_fetch_error_raised_on_request_error(self):
        """WeatherFetchError must be raised when httpx raises a generic RequestError."""
        request_error = httpx.ConnectError("connection refused")
        with patch("httpx.get", side_effect=request_error):
            with pytest.raises(WeatherFetchError):
                fetch_weather(12.97, 77.59)

    def test_return_types_are_correct(self):
        """temperature, humidity, and rainfall must all be floats."""
        payload = {
            "main": {"temp": 30, "humidity": 65},
            "rain": {"1h": 2},
        }
        with patch("httpx.get", return_value=_make_mock_response(payload)):
            result = fetch_weather(12.97, 77.59)

        assert isinstance(result["temperature"], float)
        assert isinstance(result["humidity"], float)
        assert isinstance(result["rainfall"], float)


# ---------------------------------------------------------------------------
# Tests for _load_imd_data() RuntimeError path
# ---------------------------------------------------------------------------


class TestLoadImdDataError:
    def test_runtime_error_raised_when_file_not_found(self):
        """_load_imd_data() must raise RuntimeError when the CSV file is missing."""
        with patch("pandas.read_csv", side_effect=FileNotFoundError("no such file")):
            with pytest.raises(RuntimeError) as exc_info:
                weather_service._load_imd_data()
        assert "not found" in str(exc_info.value).lower()

    def test_runtime_error_message_contains_path(self, monkeypatch):
        """RuntimeError message must mention the configured path."""
        monkeypatch.setenv("IMD_LOOKUP_PATH", "/custom/path/imd.csv")
        with patch("pandas.read_csv", side_effect=FileNotFoundError("no such file")):
            with pytest.raises(RuntimeError) as exc_info:
                weather_service._load_imd_data()
        assert "/custom/path/imd.csv" in str(exc_info.value)
