"""Unit tests for DataLoader (Requirements 2.1, 2.2, 2.3)."""

import textwrap
from pathlib import Path

import pandas as pd
import pytest

from crop_ai.data_loader import DataLoader


@pytest.fixture
def loader():
    return DataLoader()


@pytest.fixture
def csv_file(tmp_path):
    """Create a simple valid CSV file."""
    content = textwrap.dedent("""\
        nitrogen,phosphorus,potassium
        10,20,30
        40,50,60
    """)
    p = tmp_path / "test.csv"
    p.write_text(content)
    return p


def test_load_csv_returns_dataframe(loader, csv_file):
    df = loader.load_csv(csv_file)
    assert isinstance(df, pd.DataFrame)


def test_load_csv_correct_shape(loader, csv_file):
    df = loader.load_csv(csv_file)
    assert df.shape == (2, 3)


def test_load_csv_correct_columns(loader, csv_file):
    df = loader.load_csv(csv_file)
    assert list(df.columns) == ["nitrogen", "phosphorus", "potassium"]


def test_load_csv_missing_file_raises(loader, tmp_path):
    missing = tmp_path / "nonexistent.csv"
    with pytest.raises(FileNotFoundError):
        loader.load_csv(missing)


def test_load_csv_invalid_csv_raises(loader, tmp_path, monkeypatch):
    # Simulate pd.read_csv raising a ParserError (subclass of ValueError)
    import crop_ai.data_loader as dl_module
    import pandas as pd

    bad_file = tmp_path / "bad.csv"
    bad_file.write_text("a,b\n1,2\n")

    def _raise(*args, **kwargs):
        raise pd.errors.ParserError("bad csv")

    monkeypatch.setattr(dl_module.pd, "read_csv", _raise)
    with pytest.raises(ValueError):
        loader.load_csv(bad_file)


def test_load_all_returns_dict(loader, tmp_path):
    content = "a,b\n1,2\n"
    p1 = tmp_path / "one.csv"
    p2 = tmp_path / "two.csv"
    p1.write_text(content)
    p2.write_text(content)

    result = loader.load_all({"one": p1, "two": p2})
    assert set(result.keys()) == {"one", "two"}
    assert all(isinstance(v, pd.DataFrame) for v in result.values())


def test_load_all_propagates_error(loader, tmp_path):
    missing = tmp_path / "missing.csv"
    with pytest.raises(FileNotFoundError):
        loader.load_all({"missing": missing})


def test_load_csv_logs_shape(loader, csv_file, caplog):
    import logging
    with caplog.at_level(logging.INFO, logger="crop_ai.data_loader"):
        loader.load_csv(csv_file)
    assert any("2 rows" in record.message and "3 columns" in record.message
               for record in caplog.records)
