"""Unit tests for Trainer (Requirements 6.1–6.8, 8.1–8.3)."""

import logging
import pickle
from pathlib import Path
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest

from crop_ai.train import Trainer, TrainingResult


_CROPS = ["rice", "wheat", "maize", "cotton", "sugarcane"]


def _make_df(n: int = 30) -> pd.DataFrame:
    """Synthetic dataset large enough for a train/test split."""
    import numpy as np
    rng = np.random.default_rng(42)
    rows = []
    for i in range(n):
        rows.append({
            "nitrogen": rng.uniform(0, 100),
            "phosphorus": rng.uniform(0, 100),
            "potassium": rng.uniform(0, 100),
            "temperature": rng.uniform(15, 40),
            "humidity": rng.uniform(20, 90),
            "rainfall": rng.uniform(50, 2000),
            "ph": rng.uniform(4, 9),
            "irrigation_ratio": rng.uniform(0, 1),
            "yield_rice": rng.uniform(0, 5),
            "yield_wheat": rng.uniform(0, 5),
            "npk_sum": rng.uniform(0, 300),
            "n_to_p": rng.uniform(0, 10),
            "p_to_k": rng.uniform(0, 10),
            "crop": _CROPS[i % len(_CROPS)],
        })
    return pd.DataFrame(rows)


@pytest.fixture
def trainer():
    return Trainer()


@pytest.fixture
def df():
    return _make_df()


def test_trainer_persists_artifacts(trainer, df, tmp_path, monkeypatch):
    """model.pkl, scaler.pkl, encoder.pkl exist after training."""
    monkeypatch.setattr("crop_ai.train.Config.MODELS_DIR", tmp_path)
    result = trainer.train(df)
    assert (tmp_path / "model.pkl").exists()
    assert (tmp_path / "scaler.pkl").exists()
    assert (tmp_path / "encoder.pkl").exists()


def test_trainer_returns_training_result(trainer, df, tmp_path, monkeypatch):
    monkeypatch.setattr("crop_ai.train.Config.MODELS_DIR", tmp_path)
    result = trainer.train(df)
    assert isinstance(result, TrainingResult)
    assert 0.0 <= result.accuracy <= 1.0
    assert result.elapsed_seconds >= 0


def test_trainer_low_accuracy_warning(trainer, df, tmp_path, monkeypatch, caplog):
    """WARNING logged when accuracy < 0.70."""
    monkeypatch.setattr("crop_ai.train.Config.MODELS_DIR", tmp_path)

    # Patch accuracy_score to return a low value so the warning branch is hit
    monkeypatch.setattr("crop_ai.train.accuracy_score", lambda *a, **kw: 0.50)

    with caplog.at_level(logging.WARNING, logger="crop_ai.train"):
        trainer.train(df)

    assert any("0.50" in r.message or "below" in r.message for r in caplog.records)


def test_trainer_matplotlib_unavailable(trainer, df, tmp_path, monkeypatch, caplog):
    """WARNING logged and no exception raised when matplotlib is missing."""
    monkeypatch.setattr("crop_ai.train.Config.MODELS_DIR", tmp_path)

    with patch("builtins.__import__", side_effect=lambda name, *args, **kwargs: (
        (_ for _ in ()).throw(ImportError("No module named 'matplotlib'"))
        if name == "matplotlib.pyplot"
        else __import__(name, *args, **kwargs)
    )):
        with caplog.at_level(logging.WARNING, logger="crop_ai.train"):
            # _plot_feature_importance should not raise
            model_mock = MagicMock()
            model_mock.feature_importances_ = [0.1] * 13
            trainer._plot_feature_importance(model_mock, ["col"] * 13)

    assert any("matplotlib" in r.message.lower() for r in caplog.records)
