"""Property-based tests for DataCleaner."""

import numpy as np
import pandas as pd
from hypothesis import given, settings
from hypothesis import strategies as st

from crop_ai.data_cleaning import DataCleaner

# ---------------------------------------------------------------------------
# Strategies
# ---------------------------------------------------------------------------

_col_name = st.text(
    alphabet=st.characters(whitelist_categories=("Ll", "Lu"), whitelist_characters="_"),
    min_size=1,
    max_size=10,
)

_mixed_case_col = st.text(
    alphabet="abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ_",
    min_size=1,
    max_size=10,
)

_npk_cols = st.lists(
    st.sampled_from(["N", "P", "K"]),
    min_size=0,
    max_size=3,
    unique=True,
)


def _make_df_with_columns(col_names: list[str]) -> pd.DataFrame:
    """Build a minimal DataFrame with the given column names."""
    return pd.DataFrame({col: [1] for col in col_names})


# ---------------------------------------------------------------------------
# Property 2: Column Normalization
# Validates: Requirements 3.1, 3.2
# Feature: crop-recommendation-system, Property 2: Column Normalization
# ---------------------------------------------------------------------------

@given(
    extra_cols=st.lists(_mixed_case_col, min_size=0, max_size=6, unique=True),
    npk=_npk_cols,
)
@settings(max_examples=100)
def test_column_normalization(extra_cols: list[str], npk: list[str]) -> None:
    """For any DataFrame with arbitrary mixed-case column names including N, P, K:
    - all column names are lowercase and stripped
    - N -> nitrogen, P -> phosphorus, K -> potassium
    """
    # Avoid collisions between extra_cols and NPK
    npk_set = set(npk)
    safe_extras = [c for c in extra_cols if c.upper() not in npk_set]
    all_cols = safe_extras + npk

    if not all_cols:
        all_cols = ["SomeCol"]

    df = _make_df_with_columns(all_cols)
    cleaner = DataCleaner()
    result = cleaner._normalize_columns(df)

    for col in result.columns:
        assert col == col.lower().strip(), f"Column '{col}' is not lowercase/stripped"

    rename_map = {"n": "nitrogen", "p": "phosphorus", "k": "potassium"}
    for original in npk:
        expected = rename_map[original.lower()]
        assert expected in result.columns, (
            f"Expected '{expected}' after renaming '{original}', got columns: {list(result.columns)}"
        )
        assert original not in result.columns, (
            f"Original column '{original}' should have been renamed"
        )


# ---------------------------------------------------------------------------
# Property 3: Missing Value Imputation Completeness
# Validates: Requirements 3.3, 3.4
# Feature: crop-recommendation-system, Property 3: Missing Value Imputation Completeness
# ---------------------------------------------------------------------------

_row_count = st.integers(min_value=3, max_value=20)

_float_or_none = st.one_of(
    st.none(),
    st.floats(min_value=-1e6, max_value=1e6, allow_nan=False, allow_infinity=False),
)
_cat_or_none = st.one_of(st.none(), st.sampled_from(["a", "b", "c", "d"]))


@given(n=_row_count, seed=st.integers(min_value=0, max_value=2**31))
@settings(max_examples=100)
def test_imputation_completeness(n: int, seed: int) -> None:
    """For any DataFrame with NaN values in numerical and categorical columns:
    - no NaNs remain after imputation (when a non-null value exists for median/mode)
    - imputed numerical values equal the pre-clean median
    - imputed categorical values equal the pre-clean mode
    """
    import random
    rng = random.Random(seed)

    # Build lists of length n; ensure at least one non-null numeric and one non-null categorical
    num_vals = [rng.choice([None, float(rng.randint(-1000, 1000))]) for _ in range(n)]
    cat_vals = [rng.choice([None, rng.choice(["a", "b", "c", "d"])]) for _ in range(n)]

    # Guarantee at least one non-null so median/mode is computable
    num_vals[0] = 1.0
    cat_vals[0] = "a"

    df = pd.DataFrame({"num_col": pd.array(num_vals, dtype="Float64"), "cat_col": cat_vals})

    # Compute expected fill values before imputation
    num_series = df["num_col"].astype(float)
    expected_num_fill = num_series.median()

    cat_series = df["cat_col"].astype(object)
    mode_series = cat_series.mode()
    expected_cat_fill = mode_series.iloc[0] if not mode_series.empty else None

    cleaner = DataCleaner()
    result = cleaner._impute(df.copy())

    # No NaNs should remain in numeric column
    assert result["num_col"].isna().sum() == 0, "Numeric column still has NaNs after imputation"

    # Imputed numeric values should equal the pre-imputation median
    original_nan_mask = num_series.isna()
    if original_nan_mask.any() and not np.isnan(expected_num_fill):
        imputed_vals = result["num_col"][original_nan_mask].astype(float)
        assert np.allclose(imputed_vals.values, expected_num_fill), (
            f"Imputed numeric values {imputed_vals.tolist()} != median {expected_num_fill}"
        )

    # No NaNs should remain in categorical column (if mode exists)
    if expected_cat_fill is not None:
        assert result["cat_col"].isna().sum() == 0, (
            "Categorical column still has NaNs after imputation"
        )
        original_cat_nan_mask = cat_series.isna()
        if original_cat_nan_mask.any():
            imputed_cat_vals = result["cat_col"][original_cat_nan_mask]
            assert (imputed_cat_vals == expected_cat_fill).all(), (
                f"Imputed categorical values {imputed_cat_vals.tolist()} != mode {expected_cat_fill}"
            )
