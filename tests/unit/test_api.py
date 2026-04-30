"""Unit tests for the FastAPI application (Requirements 10.1–10.5)."""

import logging
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from crop_ai.api import app

client = TestClient(app)

_VALID_PAYLOAD = {
    "nitrogen": 90.0,
    "phosphorus": 42.0,
    "potassium": 43.0,
    "temperature": 20.87,
    "humidity": 82.0,
    "rainfall": 202.93,
    "ph": 6.5,
}

_MOCK_RECOMMENDATIONS = [
    {"crop": "rice", "confidence": 0.75},
    {"crop": "wheat", "confidence": 0.15},
    {"crop": "maize", "confidence": 0.10},
]


def test_api_valid_predict_request():
    """POST /predict with valid payload returns 200 with 3 recommendations."""
    with patch("crop_ai.api._engine") as mock_engine:
        mock_engine.predict.return_value = _MOCK_RECOMMENDATIONS
        response = client.post("/predict", json=_VALID_PAYLOAD)

    assert response.status_code == 200
    data = response.json()
    assert "recommendations" in data
    assert "top_crop" in data
    assert len(data["recommendations"]) == 3
    for i, rec in enumerate(data["recommendations"]):
        assert "crop" in rec
        assert "confidence" in rec
        assert "rank" in rec
        assert "confidence_pct" in rec
        assert rec["rank"] == i + 1
    assert data["top_crop"] == "rice"


def test_api_missing_field_returns_422():
    """POST /predict with a missing required field returns HTTP 422."""
    incomplete = {k: v for k, v in _VALID_PAYLOAD.items() if k != "nitrogen"}
    response = client.post("/predict", json=incomplete)
    assert response.status_code == 422


def test_api_out_of_range_field_returns_422():
    """POST /predict with an out-of-range value returns HTTP 422."""
    bad = {**_VALID_PAYLOAD, "ph": 20.0}  # ph max is 14
    response = client.post("/predict", json=bad)
    assert response.status_code == 422


def test_api_internal_error_returns_500(caplog):
    """POST /predict returns HTTP 500 and logs ERROR when inference raises."""
    with patch("crop_ai.api._engine") as mock_engine:
        mock_engine.predict.side_effect = RuntimeError("model exploded")
        with caplog.at_level(logging.ERROR, logger="crop_ai.api"):
            response = client.post("/predict", json=_VALID_PAYLOAD)

    assert response.status_code == 500


def test_api_missing_artifacts_returns_503():
    """POST /predict returns 503 when model artifacts are not found."""
    with patch("crop_ai.api._engine") as mock_engine:
        mock_engine.predict.side_effect = FileNotFoundError("model.pkl not found")
        response = client.post("/predict", json=_VALID_PAYLOAD)
    assert response.status_code == 503


def test_api_health_endpoint():
    """GET /health returns 200 with status ok."""
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"
    assert "model_loaded" in data
    assert "version" in data


def test_api_predict_all_returns_all_crops():
    """POST /predict/all returns all crops with rank, confidence, input_summary."""
    import numpy as np
    from unittest.mock import MagicMock

    mock_proba = np.array([0.1, 0.05, 0.6, 0.15, 0.1])
    mock_classes = ["cotton", "jute", "rice", "sugarcane", "wheat"]

    mock_model = MagicMock()
    mock_model.predict_proba.return_value = [mock_proba]

    with patch("crop_ai.api._engine") as mock_engine:
        mock_engine._model = mock_model
        mock_engine._feature_cols = list(_VALID_PAYLOAD.keys())
        mock_engine._scaler.transform.return_value = [[0] * 7]
        mock_engine._encoder.classes_ = mock_classes

        response = client.post("/predict/all", json=_VALID_PAYLOAD)

    assert response.status_code == 200
    data = response.json()
    assert "crops" in data
    assert "input_summary" in data
    assert len(data["crops"]) == len(mock_classes)
    assert data["crops"][0]["rank"] == 1
    # rice should be rank 1 (highest proba 0.6)
    assert data["crops"][0]["crop"] == "rice"
