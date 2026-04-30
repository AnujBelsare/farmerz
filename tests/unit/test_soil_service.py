"""Unit tests for backend/services/soil_service.py.

All tests monkeypatch ``backend.services.soil_service._df`` directly so that
no real CSV file is required during the test run.

Requirements: 1.1, 1.2, 1.4, 2.1
"""

import importlib
from unittest.mock import patch

import pandas as pd
import pytest

import backend.services.soil_service as soil_service
from backend.schemas.models import DistrictItem

# ---------------------------------------------------------------------------
# Shared fixture — a small in-memory DataFrame that mimics the real CSV
# ---------------------------------------------------------------------------

SAMPLE_DATA = {
    "district_code": [101, 102, 201, 202, 203],
    "district_name": ["Zeta District", "Alpha District", "Mango District", "Apple District", "Berry District"],
    "state_name": ["State A", "State A", "State B", "State B", "State B"],
    "nitrogen": [30.0, 45.0, 20.0, 55.0, 10.0],
    "phosphorus": [15.0, 60.0, 80.0, 40.0, 25.0],
    "potassium": [100.0, 90.0, 70.0, 110.0, 50.0],
    "ph": [6.5, 7.0, 6.8, 7.2, 5.9],
    "total_soil_samples": [500, 12000, 50, 3000, 150],
    "data_confidence": ["medium", "very_high", "low", "high", "medium"],
}


@pytest.fixture(autouse=True)
def mock_df(monkeypatch):
    """Replace the module-level _df with our sample DataFrame for every test."""
    df = pd.DataFrame(SAMPLE_DATA)
    monkeypatch.setattr(soil_service, "_df", df)
    return df


# ---------------------------------------------------------------------------
# Tests for get_all_states()
# ---------------------------------------------------------------------------


class TestGetAllStates:
    def test_returns_sorted_list(self):
        """get_all_states() must return state names in alphabetical order."""
        states = soil_service.get_all_states()
        assert states == sorted(states)

    def test_returns_deduplicated_list(self):
        """get_all_states() must not contain duplicate state names."""
        states = soil_service.get_all_states()
        assert len(states) == len(set(states))

    def test_returns_all_states(self):
        """get_all_states() must include every unique state in the dataset."""
        states = soil_service.get_all_states()
        assert set(states) == {"State A", "State B"}

    def test_sorted_order_is_correct(self):
        """'State A' must come before 'State B' alphabetically."""
        states = soil_service.get_all_states()
        assert states == ["State A", "State B"]


# ---------------------------------------------------------------------------
# Tests for get_districts_by_state()
# ---------------------------------------------------------------------------


class TestGetDistrictsByState:
    def test_valid_state_returns_correct_districts(self):
        """Districts for a known state must all belong to that state."""
        districts = soil_service.get_districts_by_state("State B")
        assert len(districts) == 3
        assert all(isinstance(d, DistrictItem) for d in districts)
        assert all(d.state_name == "State B" for d in districts)

    def test_valid_state_districts_sorted_by_name(self):
        """Districts must be sorted alphabetically by district_name."""
        districts = soil_service.get_districts_by_state("State B")
        names = [d.district_name for d in districts]
        assert names == sorted(names)

    def test_valid_state_correct_district_names(self):
        """Returned district names must match the expected values."""
        districts = soil_service.get_districts_by_state("State B")
        names = [d.district_name for d in districts]
        assert names == ["Apple District", "Berry District", "Mango District"]

    def test_valid_state_district_codes_are_correct(self):
        """Returned district_code values must match the dataset."""
        districts = soil_service.get_districts_by_state("State A")
        codes = {d.district_code for d in districts}
        assert codes == {101, 102}

    def test_unknown_state_returns_empty_list(self):
        """An unrecognised state name must return an empty list (not an error)."""
        districts = soil_service.get_districts_by_state("Nonexistent State")
        assert districts == []

    def test_empty_string_state_returns_empty_list(self):
        """An empty string state must return an empty list."""
        districts = soil_service.get_districts_by_state("")
        assert districts == []


# ---------------------------------------------------------------------------
# Tests for get_soil_by_district()
# ---------------------------------------------------------------------------


class TestGetSoilByDistrict:
    def test_valid_district_code_returns_dict(self):
        """A known district_code must return a dict with the expected keys."""
        result = soil_service.get_soil_by_district(101)
        assert result is not None
        assert set(result.keys()) == {
            "nitrogen", "phosphorus", "potassium", "ph",
            "data_confidence", "total_soil_samples",
        }

    def test_valid_district_code_returns_correct_values(self):
        """Returned values must match the dataset row for district_code 101."""
        result = soil_service.get_soil_by_district(101)
        assert result is not None
        assert result["nitrogen"] == pytest.approx(30.0)
        assert result["phosphorus"] == pytest.approx(15.0)
        assert result["potassium"] == pytest.approx(100.0)
        assert result["ph"] == pytest.approx(6.5)
        assert result["data_confidence"] == "medium"
        assert result["total_soil_samples"] == 500

    def test_valid_district_code_very_high_confidence(self):
        """District 102 has 12000 samples and should have 'very_high' confidence."""
        result = soil_service.get_soil_by_district(102)
        assert result is not None
        assert result["data_confidence"] == "very_high"
        assert result["total_soil_samples"] == 12000

    def test_unknown_district_code_returns_none(self):
        """An unrecognised district_code must return None."""
        result = soil_service.get_soil_by_district(9999)
        assert result is None

    def test_return_types_are_correct(self):
        """Numeric fields must be float; total_soil_samples must be int."""
        result = soil_service.get_soil_by_district(201)
        assert result is not None
        assert isinstance(result["nitrogen"], float)
        assert isinstance(result["phosphorus"], float)
        assert isinstance(result["potassium"], float)
        assert isinstance(result["ph"], float)
        assert isinstance(result["total_soil_samples"], int)
        assert isinstance(result["data_confidence"], str)


# ---------------------------------------------------------------------------
# Tests for RuntimeError when CSV file is not found
# ---------------------------------------------------------------------------


class TestLoadDataError:
    def test_runtime_error_raised_when_file_not_found(self):
        """_load_data() must raise RuntimeError when the CSV file is missing."""
        with patch("pandas.read_csv", side_effect=FileNotFoundError("no such file")):
            with pytest.raises(RuntimeError) as exc_info:
                soil_service._load_data()
        assert "not found" in str(exc_info.value).lower()

    def test_runtime_error_message_contains_path(self, monkeypatch):
        """RuntimeError message must mention the configured path."""
        monkeypatch.setenv("SOIL_LOOKUP_PATH", "/custom/path/soil.csv")
        with patch("pandas.read_csv", side_effect=FileNotFoundError("no such file")):
            with pytest.raises(RuntimeError) as exc_info:
                soil_service._load_data()
        assert "/custom/path/soil.csv" in str(exc_info.value)
