"""Unit tests for DataCleaner."""

import numpy as np
import pandas as pd
import pytest

from crop_ai.data_cleaning import DataCleaner


@pytest.fixture
def cleaner():
    return DataCleaner()


# ---------------------------------------------------------------------------
# _normalize_columns
# ---------------------------------------------------------------------------

def test_normalize_columns_lowercases(cleaner):
    df = pd.DataFrame({"Temperature": [1], "Humidity": [2]})
    result = cleaner._normalize_columns(df)
    assert list(result.columns) == ["temperature", "humidity"]


def test_normalize_columns_strips_whitespace(cleaner):
    df = pd.DataFrame({" ph ": [6.5], "  rainfall  ": [200]})
    result = cleaner._normalize_columns(df)
    assert "ph" in result.columns
    assert "rainfall" in result.columns


def test_normalize_columns_renames_npk(cleaner):
    df = pd.DataFrame({"N": [10], "P": [20], "K": [30]})
    result = cleaner._normalize_columns(df)
    assert "nitrogen" in result.columns
    assert "phosphorus" in result.columns
    assert "potassium" in result.columns
    assert "n" not in result.columns
    assert "p" not in result.columns
    assert "k" not in result.columns


def test_normalize_columns_mixed_case_and_npk(cleaner):
    df = pd.DataFrame({"N": [1], "P": [2], "K": [3], "CROP": ["rice"]})
    result = cleaner._normalize_columns(df)
    assert set(result.columns) == {"nitrogen", "phosphorus", "potassium", "crop"}


# ---------------------------------------------------------------------------
# _impute
# ---------------------------------------------------------------------------

def test_impute_numerical_with_median(cleaner):
    df = pd.DataFrame({"val": [1.0, 2.0, np.nan, 4.0]})
    result = cleaner._impute(df)
    # median of [1, 2, 4] = 2.0
    assert result["val"].isna().sum() == 0
    assert result["val"].iloc[2] == pytest.approx(2.0)


def test_impute_categorical_with_mode(cleaner):
    df = pd.DataFrame({"label": ["a", "b", "a", None]})
    result = cleaner._impute(df)
    assert result["label"].isna().sum() == 0
    assert result["label"].iloc[3] == "a"


def test_impute_no_nans_unchanged(cleaner):
    df = pd.DataFrame({"x": [1.0, 2.0, 3.0]})
    result = cleaner._impute(df)
    pd.testing.assert_frame_equal(result, df)


def test_impute_logs_info(cleaner, caplog):
    import logging
    df = pd.DataFrame({"score": [1.0, np.nan, 3.0]})
    with caplog.at_level(logging.INFO):
        cleaner._impute(df)
    assert any("score" in msg for msg in caplog.messages)


# ---------------------------------------------------------------------------
# clean
# ---------------------------------------------------------------------------

def test_clean_empty_df_raises(cleaner):
    with pytest.raises(ValueError, match="empty"):
        cleaner.clean(pd.DataFrame())


def test_clean_combines_normalize_and_impute(cleaner):
    df = pd.DataFrame({"N": [10.0, np.nan], "P": [5.0, 3.0], "K": [2.0, 1.0]})
    result = cleaner.clean(df)
    assert "nitrogen" in result.columns
    assert "phosphorus" in result.columns
    assert "potassium" in result.columns
    assert result["nitrogen"].isna().sum() == 0


def test_clean_does_not_mutate_input(cleaner):
    df = pd.DataFrame({"N": [1.0, np.nan], "P": [2.0, 2.0], "K": [3.0, 3.0]})
    original_cols = list(df.columns)
    cleaner.clean(df)
    assert list(df.columns) == original_cols


def test_clean_logs_error_before_raising(cleaner, caplog):
    import logging
    with caplog.at_level(logging.ERROR):
        with pytest.raises(ValueError):
            cleaner.clean(pd.DataFrame())
    assert any("empty" in msg.lower() for msg in caplog.messages)
