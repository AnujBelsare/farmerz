"""End-to-end integration test for the full pipeline (Requirements 9.1, 9.2)."""

import pickle
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

import main as cli_module
from crop_ai import config as Config

_CROPS = ["rice", "wheat", "maize", "cotton", "sugarcane"]
_FEATURE_KEYS = Config.INFERENCE_INPUT_KEYS


def _synthetic_dataset(n: int = 50) -> pd.DataFrame:
    """Build a synthetic Final_Dataset with all required columns."""
    rng = np.random.default_rng(42)
    rows = []
    for i in range(n):
        rows.append({
            "nitrogen":        rng.uniform(0, 100),
            "phosphorus":      rng.uniform(0, 100),
            "potassium":       rng.uniform(0, 100),
            "temperature":     rng.uniform(15, 40),
            "humidity":        rng.uniform(20, 90),
            "rainfall":        rng.uniform(50, 2000),
            "ph":              rng.uniform(4, 9),
            "district":        "TestDist",
            "state":           "TestState",
            "irrigation_ratio": rng.uniform(0, 1),
            "yield_rice":      rng.uniform(0, 5),
            "yield_wheat":     rng.uniform(0, 5),
            "npk_sum":         rng.uniform(0, 300),
            "n_to_p":          rng.uniform(0, 10),
            "p_to_k":          rng.uniform(0, 10),
            "zone":            "semi_arid",
            "crop":            _CROPS[i % len(_CROPS)],
        })
    return pd.DataFrame(rows)


def test_pipeline_e2e(tmp_path):
    """With mocked Kaggle downloads and synthetic data:
    1. Run full --train flow and assert artifacts are created.
    2. Run --predict and assert valid top-3 output.
    """
    models_dir = tmp_path / "models"
    processed_dir = tmp_path / "processed"
    models_dir.mkdir()
    processed_dir.mkdir()

    synthetic_df = _synthetic_dataset()

    def _run_main_capture(argv):
        import io
        from contextlib import redirect_stdout
        buf = io.StringIO()
        exit_code = 0
        try:
            with redirect_stdout(buf):
                cli_module.main(argv)
        except SystemExit as e:
            exit_code = e.code if isinstance(e.code, int) else 1
        return exit_code, buf.getvalue()

    # ---- Phase 1: --train ----
    with (
        patch("main.DataDownloader") as MockDownloader,
        patch("main.DataLoader") as MockLoader,
        patch("main.DataCleaner") as MockCleaner,
        patch("main.FeatureEngineer") as MockEngineer,
        patch("main.MergePipeline") as MockPipeline,
        patch("crop_ai.train.Config.MODELS_DIR", models_dir),
        patch("crop_ai.train.Config.PROCESSED_DATA_DIR", processed_dir),
    ):
        MockDownloader.return_value.download_all.return_value = {"ds": tmp_path / "raw"}
        MockLoader.return_value.load_all.return_value = {"ds": synthetic_df}
        MockCleaner.return_value.clean.return_value = synthetic_df
        MockEngineer.return_value.engineer.return_value = synthetic_df
        MockPipeline.return_value.merge.return_value = synthetic_df
        MockPipeline.return_value.save.return_value = processed_dir / "Final_Dataset.csv"

        exit_code, output = _run_main_capture(["--train"])

    assert exit_code == 0, f"--train exited with code {exit_code}"
    assert (models_dir / "model.pkl").exists(), "model.pkl not created"
    assert (models_dir / "scaler.pkl").exists(), "scaler.pkl not created"
    assert (models_dir / "encoder.pkl").exists(), "encoder.pkl not created"

    # ---- Phase 2: --predict ----
    with patch("crop_ai.inference.Config.MODELS_DIR", models_dir):
        exit_code, output = _run_main_capture([
            "--predict",
            "nitrogen=50", "phosphorus=30", "potassium=20",
            "temperature=25", "humidity=60", "rainfall=500", "ph=6.5",
        ])

    assert exit_code == 0, f"--predict exited with code {exit_code}"
    assert "Top 3 crop recommendations" in output
    # At least one known crop should appear
    assert any(crop in output for crop in _CROPS), f"No known crop in output: {output}"
