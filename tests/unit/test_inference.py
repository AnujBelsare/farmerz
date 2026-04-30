"""Unit tests for InferenceEngine (Requirements 7.1–7.7)."""

import pickle
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from sklearn.preprocessing import LabelEncoder, StandardScaler
from xgboost import XGBClassifier

from crop_ai import config as Config
from crop_ai.inference import InferenceEngine

_CROPS = ["rice", "wheat", "maize", "cotton", "sugarcane"]
_FEATURE_KEYS = Config.INFERENCE_INPUT_KEYS


def _build_artifacts(tmp_dir: Path) -> None:
    rng = np.random.default_rng(0)
    n = 50
    X = rng.uniform(0, 100, size=(n, len(_FEATURE_KEYS)))
    y = np.array([_CROPS[i % len(_CROPS)] for i in range(n)])

    encoder = LabelEncoder().fit(y)
    y_enc = encoder.transform(y)
    scaler = StandardScaler().fit(X)
    X_scaled = scaler.transform(X)
    model = XGBClassifier(random_state=42, eval_metric="mlogloss")
    model.fit(X_scaled, y_enc)

    for name, obj in [("model", model), ("scaler", scaler), ("encoder", encoder)]:
        with open(tmp_dir / f"{name}.pkl", "wb") as f:
            pickle.dump(obj, f)


@pytest.fixture
def artifact_dir(tmp_path):
    _build_artifacts(tmp_path)
    return tmp_path


@pytest.fixture
def valid_input():
    return {k: 50.0 for k in _FEATURE_KEYS}


def test_inference_missing_key_raises(valid_input, artifact_dir, monkeypatch):
    """KeyError raised when a required input key is missing."""
    monkeypatch.setattr("crop_ai.inference.Config.MODELS_DIR", artifact_dir)
    engine = InferenceEngine()
    bad_input = {k: v for k, v in valid_input.items() if k != "nitrogen"}
    with pytest.raises(KeyError):
        engine.predict(bad_input)


def test_inference_missing_artifact_raises(valid_input, tmp_path, monkeypatch):
    """FileNotFoundError raised when artifact files are absent."""
    monkeypatch.setattr("crop_ai.inference.Config.MODELS_DIR", tmp_path)
    engine = InferenceEngine()
    with pytest.raises(FileNotFoundError):
        engine.predict(valid_input)


def test_inference_lazy_load(valid_input, artifact_dir, monkeypatch):
    """Artifacts loaded only on first predict call."""
    monkeypatch.setattr("crop_ai.inference.Config.MODELS_DIR", artifact_dir)
    engine = InferenceEngine()

    assert engine._model is None, "Model should not be loaded before first predict"
    engine.predict(valid_input)
    assert engine._model is not None, "Model should be loaded after first predict"

    # Second call should reuse already-loaded artifacts (no reload)
    original_model = engine._model
    engine.predict(valid_input)
    assert engine._model is original_model, "Model should not be reloaded on second predict"


def test_inference_returns_top3(valid_input, artifact_dir, monkeypatch):
    """predict returns exactly 3 recommendations."""
    monkeypatch.setattr("crop_ai.inference.Config.MODELS_DIR", artifact_dir)
    engine = InferenceEngine()
    results = engine.predict(valid_input)
    assert len(results) == 3
    for item in results:
        assert "crop" in item
        assert "confidence" in item
