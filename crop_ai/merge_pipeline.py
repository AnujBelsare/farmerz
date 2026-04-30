"""Merge pipeline module for the crop recommendation system."""

import logging
from pathlib import Path

import pandas as pd

from crop_ai import config as Config

logger = logging.getLogger(__name__)


class MergePipeline:
    """Merge multiple agricultural DataFrames into a single Final_Dataset."""

    def _validate_columns(self, df: pd.DataFrame) -> list[str]:
        """Return list of required columns missing from df."""
        return [col for col in Config.REQUIRED_COLUMNS if col not in df.columns]

    def merge(self, dataframes: dict[str, pd.DataFrame]) -> pd.DataFrame:
        """Join ICRISAT + weather data on district/state, combine with smart-crop dataset.

        Args:
            dataframes: Mapping of dataset name -> DataFrame. Expected keys:
                        'smart_crop', 'icrisat', 'weather' (others are ignored).

        Returns:
            Merged DataFrame.

        Raises:
            ValueError: If required columns are missing after merge (logs WARNING first).
        """
        smart = dataframes.get("smart_crop", pd.DataFrame())
        icrisat = dataframes.get("icrisat", pd.DataFrame())
        weather = dataframes.get("weather", pd.DataFrame())

        # Join ICRISAT + weather on district/state if both have those columns
        if (
            not icrisat.empty
            and not weather.empty
            and "district" in icrisat.columns
            and "district" in weather.columns
        ):
            join_cols = [c for c in ["district", "state"] if c in icrisat.columns and c in weather.columns]
            merged = pd.merge(icrisat, weather, on=join_cols, how="outer")
        elif not icrisat.empty:
            merged = icrisat
        elif not weather.empty:
            merged = weather
        else:
            merged = pd.DataFrame()

        # Combine with smart-crop dataset
        if not smart.empty and not merged.empty:
            final = pd.concat([smart, merged], axis=0, ignore_index=True)
        elif not smart.empty:
            final = smart.reset_index(drop=True)
        else:
            final = merged.reset_index(drop=True)

        missing = self._validate_columns(final)
        if missing:
            logger.warning("Final_Dataset is missing required columns: %s", missing)
            raise ValueError(f"Final_Dataset missing required columns: {missing}")

        logger.info("Merge complete — shape: %d rows × %d columns", final.shape[0], final.shape[1])
        return final

    def save(self, df: pd.DataFrame) -> Path:
        """Write Final_Dataset CSV to Config.PROCESSED_DATA_DIR.

        Returns:
            Path to the saved CSV file.
        """
        out_dir = Path(Config.PROCESSED_DATA_DIR)
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / "Final_Dataset.csv"
        df.to_csv(out_path, index=False)
        logger.info("Final_Dataset saved to %s", out_path)
        return out_path
