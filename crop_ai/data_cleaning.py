"""Data cleaning module for the crop recommendation system."""

import logging

import pandas as pd

logger = logging.getLogger(__name__)

# Columns to rename after lowercasing
_NPK_RENAME = {"n": "nitrogen", "p": "phosphorus", "k": "potassium"}


class DataCleaner:
    """Standardize column names and impute missing values in a DataFrame."""

    def clean(self, df: pd.DataFrame) -> pd.DataFrame:
        """Standardize column names, rename NPK columns, impute missing values.

        Args:
            df: Raw input DataFrame.

        Returns:
            Cleaned DataFrame with normalized columns and no missing values.

        Raises:
            ValueError: If the resulting DataFrame is empty.
        """
        df = self._normalize_columns(df)
        df = self._impute(df)

        if df.empty:
            logger.error("DataFrame is empty after cleaning.")
            raise ValueError("DataFrame is empty after cleaning.")

        return df

    def _normalize_columns(self, df: pd.DataFrame) -> pd.DataFrame:
        """Lowercase and strip column names; rename N/P/K to nitrogen/phosphorus/potassium.

        Args:
            df: Input DataFrame.

        Returns:
            DataFrame with normalized column names.
        """
        df = df.copy()
        df.columns = [col.lower().strip() for col in df.columns]
        df.rename(columns=_NPK_RENAME, inplace=True)
        return df

    def _impute(self, df: pd.DataFrame) -> pd.DataFrame:
        """Impute numerical columns with median, categorical columns with mode.

        Logs the count of imputed values per column at INFO level.

        Args:
            df: Input DataFrame (column names already normalized).

        Returns:
            DataFrame with missing values filled.
        """
        df = df.copy()

        for col in df.columns:
            missing_count = int(df[col].isna().sum())
            if missing_count == 0:
                continue

            if pd.api.types.is_numeric_dtype(df[col]):
                fill_value = df[col].median()
                df[col] = df[col].fillna(fill_value)
                logger.info(
                    "Imputed %d missing value(s) in numerical column '%s' with median %.4f",
                    missing_count,
                    col,
                    fill_value,
                )
            else:
                mode_series = df[col].mode()
                if mode_series.empty:
                    continue
                fill_value = mode_series.iloc[0]
                df[col] = df[col].fillna(fill_value)
                logger.info(
                    "Imputed %d missing value(s) in categorical column '%s' with mode '%s'",
                    missing_count,
                    col,
                    fill_value,
                )

        return df
