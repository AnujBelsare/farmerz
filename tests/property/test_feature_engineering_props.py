"""Property-based tests for FeatureEngineer."""

import math

import pandas as pd
from hypothesis import given, settings
from hypothesis import strategies as st

from crop_ai.feature_engineering import FeatureEngineer
from crop_ai import config as Config

# ---------------------------------------------------------------------------
# Strategies
# ---------------------------------------------------------------------------

_non_neg_float = st.floats(min_value=0.0, max_value=1e6, allow_nan=False, allow_infinity=False)

_npk_row = st.fixed_dictionaries({
    "nitrogen":   _non_neg_float,
    "phosphorus": _non_neg_float,
    "potassium":  _non_neg_float,
    "rainfall":   _non_neg_float,
})

_npk_df = st.lists(_npk_row, min_size=1, max_size=50).map(pd.DataFrame)


# ---------------------------------------------------------------------------
# Property 4: NPK Derived Features Correctness
# Validates: Requirements 4.1, 4.2, 4.3
# Feature: crop-recommendation-system, Property 4: NPK Derived Features Correctness
# ---------------------------------------------------------------------------

@given(df=_npk_df)
@settings(max_examples=100)
def test_npk_derived_features_correctness(df: pd.DataFrame) -> None:
    """For any DataFrame with non-negative float NPK columns:
    - npk_sum equals nitrogen + phosphorus + potassium for every row
    - n_to_p equals nitrogen / phosphorus when phosphorus != 0, else NaN
    - p_to_k equals phosphorus / potassium when potassium != 0, else NaN
    """
    engineer = FeatureEngineer()
    result = engineer._compute_npk_features(df)

    for i, row in result.iterrows():
        n, p, k = row["nitrogen"], row["phosphorus"], row["potassium"]

        # npk_sum
        assert math.isclose(row["npk_sum"], n + p + k, rel_tol=1e-9), (
            f"Row {i}: npk_sum {row['npk_sum']} != {n + p + k}"
        )

        # n_to_p
        if p == 0:
            assert math.isnan(row["n_to_p"]), f"Row {i}: n_to_p should be NaN when phosphorus=0"
        else:
            assert math.isclose(row["n_to_p"], n / p, rel_tol=1e-9), (
                f"Row {i}: n_to_p {row['n_to_p']} != {n / p}"
            )

        # p_to_k
        if k == 0:
            assert math.isnan(row["p_to_k"]), f"Row {i}: p_to_k should be NaN when potassium=0"
        else:
            assert math.isclose(row["p_to_k"], p / k, rel_tol=1e-9), (
                f"Row {i}: p_to_k {row['p_to_k']} != {p / k}"
            )


# ---------------------------------------------------------------------------
# Property 5: Zone Assignment Correctness
# Validates: Requirements 4.4
# Feature: crop-recommendation-system, Property 5: Zone Assignment Correctness
# ---------------------------------------------------------------------------

_rainfall_df = st.lists(
    st.fixed_dictionaries({
        "nitrogen":   _non_neg_float,
        "phosphorus": _non_neg_float,
        "potassium":  _non_neg_float,
        "rainfall":   _non_neg_float,
    }),
    min_size=1,
    max_size=50,
).map(pd.DataFrame)


def _expected_zone(rainfall: float) -> str:
    t = Config.ZONE_THRESHOLDS
    if rainfall < t["arid"]:
        return "arid"
    elif rainfall < t["semi_arid"]:
        return "semi_arid"
    elif rainfall < t["sub_humid"]:
        return "sub_humid"
    else:
        return "humid"


@given(df=_rainfall_df)
@settings(max_examples=100)
def test_zone_assignment_correctness(df: pd.DataFrame) -> None:
    """For any DataFrame with non-negative float rainfall column:
    every row's zone matches the threshold rules exactly.
    """
    engineer = FeatureEngineer()
    result = engineer._assign_zone(df)

    for i, row in result.iterrows():
        expected = _expected_zone(row["rainfall"])
        assert row["zone"] == expected, (
            f"Row {i}: rainfall={row['rainfall']}, expected zone '{expected}', got '{row['zone']}'"
        )
