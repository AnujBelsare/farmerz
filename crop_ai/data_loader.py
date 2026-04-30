"""Data loading module for the crop recommendation system."""

import logging
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)


class DataLoader:
    def load_csv(self, path: Path) -> pd.DataFrame:
        """Load a single CSV file (or first CSV in a directory) into a DataFrame.

        Raises:
            FileNotFoundError: If path does not exist or no CSV found.
            ValueError: If file cannot be parsed as CSV.
        """
        path = Path(path)
        if not path.exists():
            logger.error("File not found: %s", path)
            raise FileNotFoundError(f"File not found: {path}")

        # kagglehub returns a directory — find the first CSV inside it
        if path.is_dir():
            csv_files = sorted(path.rglob("*.csv"))
            if not csv_files:
                raise FileNotFoundError(f"No CSV files found in directory: {path}")
            path = csv_files[0]
            logger.info("Resolved directory to CSV: %s", path)

        try:
            df = pd.read_csv(path)
        except Exception as exc:
            logger.error("Failed to parse CSV at %s: %s", path, exc, exc_info=True)
            raise ValueError(f"Cannot parse CSV file: {path}") from exc

        logger.info("Loaded %s — shape: %d rows × %d columns", path, df.shape[0], df.shape[1])
        return df

    def load_all(self, paths: dict[str, Path]) -> dict[str, pd.DataFrame]:
        """Load multiple CSVs, returning a name -> DataFrame mapping."""
        return {name: self.load_csv(path) for name, path in paths.items()}
