"""Property-based tests for Trainer."""

import numpy as np
import pandas as pd
from hypothesis import given, settings, HealthCheck
from hypothesis import strategies as st

from crop_ai.train import Trainer
from crop_ai import config as Config

# ---------------------------------------------------------------------------
# Strategy: generate a minimal Final_Dataset-like DataFrame using numpy for speed
# ---------------------------------------------------------------------------

_crops = ["rice", "wheat", "maize", "cotton", "sugarcane"]
_feature_cols = [
    "nitrogen", "phosphorus", "potassium", "temperature", "humidity",
    "rainfall", "ph", "irrigation_ratio", "yield_rice", "yield_wheat",
    "npk_sum", "n_to_p", "p_to_k",
]


@st.composite
def _dataset_df(draw):
    """Generate a DataFrame with 10-30 rows using numpy random for speed."""
    n = draw(st.integers(min_value=10, max_value=30))
    seed = draw(st.integers(min_value=0, max_value=2**31 - 1))
    rng = np.random.default_rng(seed)

    data = {col: rng.uniform(0.0, 100.0, size=n) for col in _feature_cols}
    # Ensure at least 2 distinct crop labels so train/test split is valid
    crop_indices = rng.integers(0, len(_crops), size=n)
    crop_indices[0] = 0
    crop_indices[1] = 1
    data["crop"] = [_crops[i] for i in crop_indices]
    return pd.DataFrame(data)


# ---------------------------------------------------------------------------
# Property 7: Deterministic Train/Test Split
# Validates: Requirements 6.1
# Feature: crop-recommendation-system, Property 7: Deterministic Train/Test Split
# ---------------------------------------------------------------------------

@given(df=_dataset_df())
@settings(max_examples=100, suppress_health_check=[HealthCheck.too_slow])
def test_deterministic_train_test_split(df: pd.DataFrame) -> None:
    """For any valid Final_Dataset DataFrame, calling _split twice with the same
    seed produces identical row indices.
    """
    trainer = Trainer()
    X_train1, X_test1, y_train1, y_test1 = trainer._split(df)
    X_train2, X_test2, y_train2, y_test2 = trainer._split(df)

    assert list(X_train1.index) == list(X_train2.index), (
        "Train indices differ between two calls with the same seed"
    )
    assert list(X_test1.index) == list(X_test2.index), (
        "Test indices differ between two calls with the same seed"
    )


# ---------------------------------------------------------------------------
# Property 8: Scaler Fitted on Training Data Only
# Validates: Requirements 6.2
# Feature: crop-recommendation-system, Property 8: Scaler Fitted on Training Data Only
# ---------------------------------------------------------------------------

@given(df=_dataset_df())
@settings(max_examples=100, suppress_health_check=[HealthCheck.too_slow])
def test_scaler_fitted_on_training_data_only(df: pd.DataFrame) -> None:
    """For any train/test split, scaler.mean_ and scaler.scale_ match statistics
    of the training set exclusively. When a feature has zero variance, sklearn
    sets scale_ to 1.0 — we account for that edge case.
    """
    trainer = Trainer()
    X_train, X_test, _, _ = trainer._split(df)
    scaler = trainer._fit_scaler(X_train)

    expected_mean = X_train.mean(axis=0).values
    expected_std = X_train.std(axis=0, ddof=0).values  # population std (sklearn default)

    assert scaler.mean_.shape == expected_mean.shape
    assert np.allclose(scaler.mean_, expected_mean, rtol=1e-5), (
        f"Scaler mean {scaler.mean_} != training mean {expected_mean}"
    )

    # sklearn replaces zero std with 1.0 to avoid division by zero
    adjusted_std = np.where(expected_std == 0, 1.0, expected_std)
    assert np.allclose(scaler.scale_, adjusted_std, rtol=1e-5), (
        f"Scaler scale {scaler.scale_} != adjusted training std {adjusted_std}"
    )
