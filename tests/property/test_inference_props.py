"""Property-based tests for InferenceEngine."""

import pickle
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings, HealthCheck
from hypothesis import strategies as st
from sklearn.preprocessing import LabelEncoder, StandardScaler
from xgboost import XGBClassifier

from crop_ai.inference import InferenceEngine
from crop_ai import config as Config

# ---------------------------------------------------------------------------
# Shared fixture: train a tiny model and write artifacts to a temp dir
# ---------------------------------------------------------------------------

_CROPS = ["rice", "wheat", "maize", "cotton", "sugarcane"]
_FEATURE_KEYS = Config.INFERENCE_INPUT_KEYS  # 7 features


def _build_artifacts(tmp_dir: Path) -> None:
    """Train a minimal XGBoost model and save artifacts to tmp_dir."""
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


@pytest.fixture(scope="module")
def artifact_dir(tmp_path_factory):
    d = tmp_path_factory.mktemp("artifacts")
    _build_artifacts(d)
    return d


# ---------------------------------------------------------------------------
# Strategy: valid input_dict
# ---------------------------------------------------------------------------

_valid_input = st.fixed_dictionaries({
    key: st.floats(min_value=0.0, max_value=200.0, allow_nan=False, allow_infinity=False)
    for key in _FEATURE_KEYS
})


# ---------------------------------------------------------------------------
# Property 9: Predict Output Validity
# Validates: Requirements 7.1, 7.4
# Feature: crop-recommendation-system, Property 9: Predict Output Validity
# ---------------------------------------------------------------------------

@given(input_dict=_valid_input)
@settings(max_examples=100, suppress_health_check=[HealthCheck.too_slow, HealthCheck.function_scoped_fixture])
def test_predict_output_validity(input_dict: dict, artifact_dir: Path, monkeypatch) -> None:
    """For any valid input_dict:
    - output is a list of exactly 3 items
    - each item has 'crop' (str) and 'confidence' (float in [0.0, 1.0])
    - full probability distribution sums to 1.0
    """
    monkeypatch.setattr("crop_ai.inference.Config.MODELS_DIR", artifact_dir)

    engine = InferenceEngine()
    results = engine.predict(input_dict)

    assert isinstance(results, list), "predict must return a list"
    assert len(results) == 3, f"Expected 3 results, got {len(results)}"

    for item in results:
        assert "crop" in item, f"Missing 'crop' key in {item}"
        assert "confidence" in item, f"Missing 'confidence' key in {item}"
        assert isinstance(item["crop"], str), f"'crop' must be str, got {type(item['crop'])}"
        assert isinstance(item["confidence"], float), (
            f"'confidence' must be float, got {type(item['confidence'])}"
        )
        assert 0.0 <= item["confidence"] <= 1.0, (
            f"confidence {item['confidence']} not in [0, 1]"
        )

    # Full probability distribution sums to 1.0 (within floating point tolerance)
    # We need to reload the model to get all class probabilities
    engine2 = InferenceEngine()
    engine2._load_artifacts()
    feature_values = [[float(input_dict[k]) for k in _FEATURE_KEYS]]
    X = engine2._scaler.transform(feature_values)
    proba = engine2._model.predict_proba(X)[0]
    assert abs(proba.sum() - 1.0) < 1e-5, f"Probabilities sum to {proba.sum()}, not 1.0"


# ---------------------------------------------------------------------------
# Property 10: Deterministic Inference
# Validates: Requirements 7.7
# Feature: crop-recommendation-system, Property 10: Deterministic Inference
# ---------------------------------------------------------------------------

@given(input_dict=_valid_input)
@settings(max_examples=100, suppress_health_check=[HealthCheck.too_slow, HealthCheck.function_scoped_fixture])
def test_deterministic_inference(input_dict: dict, artifact_dir: Path, monkeypatch) -> None:
    """For any valid input_dict, calling predict twice with the same input
    returns identical results.
    """
    monkeypatch.setattr("crop_ai.inference.Config.MODELS_DIR", artifact_dir)

    engine = InferenceEngine()
    result1 = engine.predict(input_dict)
    result2 = engine.predict(input_dict)

    assert result1 == result2, (
        f"predict is not deterministic: first={result1}, second={result2}"
    )
