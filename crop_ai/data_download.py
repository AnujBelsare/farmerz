"""Data download module for the crop recommendation system."""

import logging
from pathlib import Path

import kagglehub

from crop_ai import config as Config

logger = logging.getLogger(__name__)


class DataDownloader:
    def download_all(self) -> dict[str, Path]:
        """Download all configured Kaggle datasets.

        Returns:
            Mapping of dataset slug -> local directory path.
            Failed downloads are skipped with a warning.
        """
        logger.info("Starting download of %d datasets", len(Config.KAGGLE_DATASETS))
        results: dict[str, Path] = {}
        for slug in Config.KAGGLE_DATASETS:
            try:
                path = self._download_one(slug)
                results[slug] = path
            except Exception:
                logger.warning("Skipping dataset '%s' due to download failure — continuing.", slug)

        logger.info(
            "Downloaded %d/%d datasets:\n%s",
            len(results),
            len(Config.KAGGLE_DATASETS),
            "\n".join(f"  {slug} -> {path}" for slug, path in results.items()),
        )
        return results

    def _download_one(self, dataset_slug: str) -> Path:
        """Download a single dataset via kagglehub.

        Returns:
            Local path where dataset files were saved.
        Raises:
            Exception: On failure.
        """
        logger.info("Downloading dataset: %s", dataset_slug)
        try:
            raw_path = kagglehub.dataset_download(dataset_slug)
            local_path = Path(raw_path)
            logger.info("Dataset '%s' saved to %s", dataset_slug, local_path)
            return local_path
        except Exception as exc:
            logger.error(
                "Failed to download dataset '%s': %s",
                dataset_slug,
                exc,
                exc_info=True,
            )
            raise
