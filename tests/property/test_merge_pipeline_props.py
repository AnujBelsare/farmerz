"""Property-based tests for MergePipeline."""

import pandas as pd
from hypothesis import given, settings, assume
from hypothesis import strategies as st

from crop_ai import config as Config
from crop_ai.merge_pipeline import MergePipeline

# ---------------------------------------------------------------------------
# Strategy: build a smart_crop DataFrame that already contains all required columns
# ---------------------------------------------------------------------------

_float_val = st.floats(min_value=0.0, max_value=1e4, allow_nan=False, allow_infinity=False)
_str_val = st.text(alphabet="abcdefghijklmnopqrstuvwxyz", min_size=1, max_size=8)


def _required_row_strategy():
    """Strategy that generates a single row dict with all REQUIRED_COLUMNS."""
    numeric_cols = [
        "nitrogen", "phosphorus", "potassium", "temperature",
        "humidity", "rainfall", "ph", "irrigation_ratio",
        "yield_rice", "yield_wheat", "npk_sum", "n_to_p", "p_to_k",
    ]
    str_cols = ["district", "state", "zone", "crop"]

    fixed = {col: _float_val for col in numeric_cols}
    fixed.update({col: _str_val for col in str_cols})
    return st.fixed_dictionaries(fixed)


_required_df = st.lists(
    _required_row_strategy(),
    min_size=1,
    max_size=20,
).map(pd.DataFrame)


# ---------------------------------------------------------------------------
# Property 6: Final_Dataset Contains All Required Columns
# Validates: Requirements 5.3
# Feature: crop-recommendation-system, Property 6: Final_Dataset Contains All Required Columns
# ---------------------------------------------------------------------------

@given(df=_required_df)
@settings(max_examples=100)
def test_final_dataset_contains_all_required_columns(df: pd.DataFrame) -> None:
    """For any valid smart_crop DataFrame containing all required columns,
    the merged result always contains all Config.REQUIRED_COLUMNS.
    """
    pipeline = MergePipeline()
    result = pipeline.merge({"smart_crop": df})

    for col in Config.REQUIRED_COLUMNS:
        assert col in result.columns, (
            f"Required column '{col}' missing from merged result. "
            f"Got columns: {list(result.columns)}"
        )
