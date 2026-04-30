"""Unit tests for DataDownloader (Requirements 1.1–1.4)."""

import logging
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from crop_ai.data_download import DataDownloader
from crop_ai import config as Config


FAKE_PATHS = {slug: Path(f"/tmp/kaggle/{slug.split('/')[1]}") for slug in Config.KAGGLE_DATASETS}


def _make_download_side_effect(mapping: dict[str, Path]):
    """Return a side_effect function that maps slug -> str path."""
    def _side_effect(slug):
        return str(mapping[slug])
    return _side_effect


# ---------------------------------------------------------------------------
# Req 1.2 — downloaded files saved under raw dir (kagglehub returns a path)
# ---------------------------------------------------------------------------
def test_download_saves_to_raw_dir():
    """_download_one returns the path provided by kagglehub."""
    downloader = DataDownloader()
    slug = Config.KAGGLE_DATASETS[0]
    expected = Path("/tmp/kaggle/smart-crop-recommendation")

    with patch("crop_ai.data_download.kagglehub.dataset_download", return_value=str(expected)):
        result = downloader._download_one(slug)

    assert result == expected


# ---------------------------------------------------------------------------
# Req 1.3 — failure logs ERROR and re-raises
# ---------------------------------------------------------------------------
def test_download_failure_raises_and_logs(caplog):
    """_download_one logs at ERROR level and re-raises on kagglehub failure."""
    downloader = DataDownloader()
    slug = Config.KAGGLE_DATASETS[0]

    with patch(
        "crop_ai.data_download.kagglehub.dataset_download",
        side_effect=RuntimeError("network error"),
    ):
        with caplog.at_level(logging.ERROR, logger="crop_ai.data_download"):
            with pytest.raises(RuntimeError, match="network error"):
                downloader._download_one(slug)

    assert any("ERROR" in r.levelname and slug in r.message for r in caplog.records)


# ---------------------------------------------------------------------------
# Req 1.4 — success logs INFO summary
# ---------------------------------------------------------------------------
def test_download_logs_summary(caplog):
    """download_all logs an INFO summary listing each slug and its path."""
    downloader = DataDownloader()

    with patch(
        "crop_ai.data_download.kagglehub.dataset_download",
        side_effect=_make_download_side_effect(FAKE_PATHS),
    ):
        with caplog.at_level(logging.INFO, logger="crop_ai.data_download"):
            results = downloader.download_all()

    # Every slug should appear in the log output
    log_text = " ".join(r.message for r in caplog.records)
    for slug in Config.KAGGLE_DATASETS:
        assert slug in log_text

    # Return value maps every slug to a Path
    assert set(results.keys()) == set(Config.KAGGLE_DATASETS)
    for path in results.values():
        assert isinstance(path, Path)


# ---------------------------------------------------------------------------
# Req 1.1 — all five datasets are attempted
# ---------------------------------------------------------------------------
def test_download_all_attempts_all_datasets():
    """download_all calls _download_one for every slug in Config.KAGGLE_DATASETS."""
    downloader = DataDownloader()
    called_slugs: list[str] = []

    def _fake_download(slug):
        called_slugs.append(slug)
        return str(FAKE_PATHS[slug])

    with patch("crop_ai.data_download.kagglehub.dataset_download", side_effect=_fake_download):
        downloader.download_all()

    assert called_slugs == Config.KAGGLE_DATASETS


# ---------------------------------------------------------------------------
# Req 1.3 — download_all halts pipeline on first failure
# ---------------------------------------------------------------------------
def test_download_all_halts_on_failure():
    """download_all propagates the exception raised by _download_one."""
    downloader = DataDownloader()

    with patch(
        "crop_ai.data_download.kagglehub.dataset_download",
        side_effect=ConnectionError("auth failed"),
    ):
        with pytest.raises(ConnectionError, match="auth failed"):
            downloader.download_all()
