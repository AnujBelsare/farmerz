"""Unit tests for FeatureEngineer (Requirements 4.1–4.6)."""

import pandas as pd
import pytest

from crop_ai.feature_engineering import FeatureEngineer


@pytest.fixture
def engineer():
    return FeatureEngineer()


@pytest.fixture
def base_df():
    return pd.DataFrame({
        "nitrogen":   [10.0, 20.0],
        "phosphorus": [5.0,  0.0],
        "potassium":  [0.0,  8.0],
        "rainfall":   [100.0, 2000.0],
    })


def test_feature_engineer_missing_column_raises(engineer):
    """KeyError raised when a required column is absent."""
    df = pd.DataFrame({"nitrogen": [10.0], "phosphorus": [5.0]})  # missing potassium, rainfall
    with pytest.raises(KeyError):
        engineer.engineer(df)


def test_npk_sum_correct(engineer, base_df):
    result = engineer._compute_npk_features(base_df)
    assert result["npk_sum"].iloc[0] == pytest.approx(15.0)
    assert result["npk_sum"].iloc[1] == pytest.approx(28.0)


def test_n_to_p_nan_on_zero_phosphorus(engineer, base_df):
    result = engineer._compute_npk_features(base_df)
    import math
    assert math.isnan(result["n_to_p"].iloc[1])


def test_p_to_k_nan_on_zero_potassium(engineer, base_df):
    result = engineer._compute_npk_features(base_df)
    import math
    assert math.isnan(result["p_to_k"].iloc[0])


def test_zone_arid(engineer):
    df = pd.DataFrame({"nitrogen": [1.0], "phosphorus": [1.0], "potassium": [1.0], "rainfall": [100.0]})
    result = engineer._assign_zone(df)
    assert result["zone"].iloc[0] == "arid"


def test_zone_humid(engineer):
    df = pd.DataFrame({"nitrogen": [1.0], "phosphorus": [1.0], "potassium": [1.0], "rainfall": [2000.0]})
    result = engineer._assign_zone(df)
    assert result["zone"].iloc[0] == "humid"


def test_engineer_does_not_mutate_input(engineer, base_df):
    original_cols = list(base_df.columns)
    engineer.engineer(base_df)
    assert list(base_df.columns) == original_cols
