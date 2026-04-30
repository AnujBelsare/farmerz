"""Integration tests for the CLI entry point (Requirements 9.1–9.3)."""

import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest

import main as cli_module


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _run_main(argv: list[str]) -> tuple[int, str]:
    """Run main() with given argv, capture stdout, return (exit_code, stdout)."""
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


# ---------------------------------------------------------------------------
# test_cli_train_runs_pipeline
# ---------------------------------------------------------------------------

def test_cli_train_runs_pipeline():
    """--train invokes all pipeline modules in order."""
    mock_df = pd.DataFrame({
        "nitrogen": [10.0], "phosphorus": [5.0], "potassium": [3.0],
        "temperature": [25.0], "humidity": [60.0], "rainfall": [500.0],
        "ph": [6.5], "district": ["D"], "state": ["S"],
        "irrigation_ratio": [0.5], "yield_rice": [2.0], "yield_wheat": [1.5],
        "npk_sum": [18.0], "n_to_p": [2.0], "p_to_k": [1.67],
        "zone": ["semi_arid"], "crop": ["rice"],
    })

    mock_result = MagicMock()
    mock_result.accuracy = 0.85

    with (
        patch("main.DataDownloader") as MockDownloader,
        patch("main.DataLoader") as MockLoader,
        patch("main.DataCleaner") as MockCleaner,
        patch("main.FeatureEngineer") as MockEngineer,
        patch("main.MergePipeline") as MockPipeline,
        patch("main.Trainer") as MockTrainer,
    ):
        MockDownloader.return_value.download_all.return_value = {"ds": Path("/tmp/ds")}
        MockLoader.return_value.load_all.return_value = {"ds": mock_df}
        MockCleaner.return_value.clean.return_value = mock_df
        MockEngineer.return_value.engineer.return_value = mock_df
        MockPipeline.return_value.merge.return_value = mock_df
        MockPipeline.return_value.save.return_value = Path("/tmp/out.csv")
        MockTrainer.return_value.train.return_value = mock_result

        exit_code, output = _run_main(["--train"])

    assert exit_code == 0
    MockDownloader.return_value.download_all.assert_called_once()
    MockLoader.return_value.load_all.assert_called_once()
    MockCleaner.return_value.clean.assert_called()
    MockEngineer.return_value.engineer.assert_called()
    MockPipeline.return_value.merge.assert_called_once()
    MockPipeline.return_value.save.assert_called_once()
    MockTrainer.return_value.train.assert_called_once()
    assert "0.8500" in output


# ---------------------------------------------------------------------------
# test_cli_predict_prints_output
# ---------------------------------------------------------------------------

def test_cli_predict_prints_output():
    """--predict prints crop names and confidence scores."""
    mock_recommendations = [
        {"crop": "rice", "confidence": 0.75},
        {"crop": "wheat", "confidence": 0.15},
        {"crop": "maize", "confidence": 0.10},
    ]

    with patch("main.InferenceEngine") as MockEngine:
        MockEngine.return_value.predict.return_value = mock_recommendations
        exit_code, output = _run_main([
            "--predict",
            "nitrogen=50", "phosphorus=30", "potassium=20",
            "temperature=25", "humidity=60", "rainfall=500", "ph=6.5",
        ])

    assert exit_code == 0
    assert "rice" in output
    assert "wheat" in output
    assert "maize" in output
    assert "0.7500" in output


# ---------------------------------------------------------------------------
# test_cli_unrecognized_arg_exits
# ---------------------------------------------------------------------------

def test_cli_unrecognized_arg_exits():
    """Non-zero exit code on unrecognized argument."""
    exit_code, _ = _run_main(["--unknown-flag"])
    assert exit_code != 0
