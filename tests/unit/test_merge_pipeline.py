"""Unit tests for MergePipeline (Requirements 5.1–5.6)."""

import logging
from pathlib import Path

import pandas as pd
import pytest

from crop_ai import config as Config
from crop_ai.merge_pipeline import MergePipeline


def _full_df(n: int = 2) -> pd.DataFrame:
    """Build a minimal DataFrame containing all REQUIRED_COLUMNS."""
    row = {
        "nitrogen": 10.0, "phosphorus": 5.0, "potassium": 3.0,
        "temperature": 25.0, "humidity": 60.0, "rainfall": 500.0,
        "ph": 6.5, "district": "TestDist", "state": "TestState",
        "irrigation_ratio": 0.5, "yield_rice": 2.0, "yield_wheat": 1.5,
        "npk_sum": 18.0, "n_to_p": 2.0, "p_to_k": 1.67,
        "zone": "semi_arid", "crop": "rice",
    }
    return pd.DataFrame([row] * n)


@pytest.fixture
def pipeline():
    return MergePipeline()


def test_validate_columns_returns_missing(pipeline):
    df = pd.DataFrame({"nitrogen": [1.0]})
    missing = pipeline._validate_columns(df)
    assert "phosphorus" in missing
    assert "nitrogen" not in missing


def test_validate_columns_empty_when_all_present(pipeline):
    df = _full_df()
    assert pipeline._validate_columns(df) == []


def test_merge_missing_column_logs_warning(pipeline, caplog):
    """WARNING logged and ValueError raised when required column absent."""
    incomplete = pd.DataFrame({"nitrogen": [10.0], "crop": ["rice"]})
    with caplog.at_level(logging.WARNING, logger="crop_ai.merge_pipeline"):
        with pytest.raises(ValueError, match="missing required columns"):
            pipeline.merge({"smart_crop": incomplete})
    assert any("missing" in r.message.lower() for r in caplog.records)


def test_merge_saves_csv(pipeline, tmp_path, monkeypatch):
    """CSV written to PROCESSED_DATA_DIR after successful merge."""
    monkeypatch.setattr("crop_ai.merge_pipeline.Config.PROCESSED_DATA_DIR", tmp_path)
    df = _full_df()
    pipeline.save(df)
    saved = tmp_path / "Final_Dataset.csv"
    assert saved.exists()
    loaded = pd.read_csv(saved)
    assert loaded.shape == df.shape


def test_merge_returns_dataframe(pipeline):
    df = _full_df()
    result = pipeline.merge({"smart_crop": df})
    assert isinstance(result, pd.DataFrame)
    assert len(result) == len(df)
