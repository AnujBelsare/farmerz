"""Feature engineering module for the crop recommendation system."""

import logging

import pandas as pd

from crop_ai import config as Config

logger = logging.getLogger(__name__)

# Zone label ordered from driest to wettest
_ZONE_LABELS = ["arid", "semi_arid", "sub_humid", "humid"]


class FeatureEngineer:
    """Compute derived NPK features and assign rainfall-based zone labels."""

    def engineer(self, df: pd.DataFrame) -> pd.DataFrame:
        """Apply all feature engineering steps.

        Args:
            df: Cleaned DataFrame with normalized column names.

        Returns:
            DataFrame with additional derived columns, or original df if
            required columns are missing (non-crop datasets are passed through).
        """
        required = ["nitrogen", "phosphorus", "potassium", "rainfall"]
        missing = [c for c in required if c not in df.columns]
        if missing:
            logger.info("Skipping feature engineering — missing columns: %s", missing)
            return df

        df = self._compute_npk_features(df)
        df = self._assign_zone(df)
        return df

    def _compute_npk_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add npk_sum, n_to_p, and p_to_k derived columns.

        - npk_sum = nitrogen + phosphorus + potassium
        - n_to_p  = nitrogen / phosphorus  (NaN when phosphorus == 0)
        - p_to_k  = phosphorus / potassium (NaN when potassium == 0)
        """
        df = df.copy()
        df["npk_sum"] = df["nitrogen"] + df["phosphorus"] + df["potassium"]
        df["n_to_p"] = df["nitrogen"].where(df["phosphorus"] != 0) / df["phosphorus"].replace(0, float("nan"))
        df["p_to_k"] = df["phosphorus"].where(df["potassium"] != 0) / df["potassium"].replace(0, float("nan"))
        return df

    def _assign_zone(self, df: pd.DataFrame) -> pd.DataFrame:
        """Map rainfall values to zone labels using Config.ZONE_THRESHOLDS.

        Thresholds (mm):
            rainfall < 250          -> "arid"
            250 <= rainfall < 750   -> "semi_arid"
            750 <= rainfall < 1500  -> "sub_humid"
            rainfall >= 1500        -> "humid"
        """
        df = df.copy()
        thresholds = Config.ZONE_THRESHOLDS  # {"arid": 250, "semi_arid": 750, "sub_humid": 1500}

        def _label(rainfall: float) -> str:
            if rainfall < thresholds["arid"]:
                return "arid"
            elif rainfall < thresholds["semi_arid"]:
                return "semi_arid"
            elif rainfall < thresholds["sub_humid"]:
                return "sub_humid"
            else:
                return "humid"

        df["zone"] = df["rainfall"].apply(_label)

        zone_dist = df["zone"].value_counts().to_dict()
        logger.info("Zone distribution: %s", zone_dist)
        return df
