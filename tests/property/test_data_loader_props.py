"""Property-based tests for DataLoader."""

import tempfile
from pathlib import Path

import pandas as pd
from hypothesis import given, settings
from hypothesis import strategies as st

from crop_ai.data_loader import DataLoader

# ---------------------------------------------------------------------------
# Strategies
# ---------------------------------------------------------------------------

# Column names: at least 1 column, each name is a non-empty ASCII identifier
_col_name = st.text(
    alphabet=st.characters(whitelist_categories=("Ll", "Lu"), whitelist_characters="_"),
    min_size=1,
    max_size=10,
)

_unique_col_names = st.lists(_col_name, min_size=1, max_size=8, unique=True)

# Cell values: simple integers to keep CSV parsing unambiguous
_cell_value = st.integers(min_value=0, max_value=9999)


def _csv_content(columns: list[str], rows: list[list[int]]) -> str:
    """Build a CSV string from column names and row data."""
    header = ",".join(columns)
    body = "\n".join(",".join(str(v) for v in row) for row in rows)
    return f"{header}\n{body}\n" if rows else f"{header}\n"


# ---------------------------------------------------------------------------
# Property 1: CSV Loading Returns Valid DataFrame
# Validates: Requirements 2.1, 2.2
# ---------------------------------------------------------------------------

# Feature: crop-recommendation-system, Property 1: CSV loading returns valid DataFrame
@given(
    columns=_unique_col_names,
    rows=st.lists(
        st.lists(_cell_value, min_size=1, max_size=8),
        min_size=0,
        max_size=50,
    ),
)
@settings(max_examples=100)
def test_csv_loading_returns_valid_dataframe(columns: list[str], rows: list[list[int]]) -> None:
    """For any valid CSV with arbitrary columns and rows, DataLoader.load_csv()
    returns a DataFrame whose shape matches the file content."""
    # Ensure every row has exactly len(columns) cells
    trimmed_rows = [row[: len(columns)] + [0] * max(0, len(columns) - len(row)) for row in rows]

    csv_text = _csv_content(columns, trimmed_rows)

    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".csv", delete=False, encoding="utf-8"
    ) as tmp:
        tmp.write(csv_text)
        tmp_path = Path(tmp.name)

    try:
        loader = DataLoader()
        df = loader.load_csv(tmp_path)

        assert isinstance(df, pd.DataFrame), "load_csv must return a pandas DataFrame"
        assert df.shape[1] == len(columns), (
            f"Expected {len(columns)} columns, got {df.shape[1]}"
        )
        assert df.shape[0] == len(trimmed_rows), (
            f"Expected {len(trimmed_rows)} rows, got {df.shape[0]}"
        )
    finally:
        tmp_path.unlink(missing_ok=True)
