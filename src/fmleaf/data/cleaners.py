"""Cleaning utilities: date normalization, number parsing, dtype coercion.

These are pure functions: input DataFrame, return cleaned DataFrame. Never
mutate inputs.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# Common date column aliases seen in raw Vietnamese macro CSVs
DATE_ALIASES = ["date", "Date", "time", "Time", "Ngày", "ngay", "month_date"]


def normalize_date_column(df: pd.DataFrame, target_name: str = "date") -> pd.DataFrame:
    """Find the date column (under various aliases) and rename to `target_name`.

    Raises ValueError if no date column found.
    """
    df = df.copy()
    for alias in DATE_ALIASES:
        if alias in df.columns:
            if alias != target_name:
                df = df.rename(columns={alias: target_name})
            df[target_name] = pd.to_datetime(df[target_name], errors="coerce")
            return df
    raise ValueError(f"No date column found in {list(df.columns)[:5]}...")


def clean_vn_number(x) -> float:
    """Parse Vietnamese-style numbers: '1,234,567' → 1234567, '--' → NaN, '%' stripped."""
    if pd.isna(x):
        return np.nan
    s = str(x).strip().replace(",", "").replace("%", "")
    if s in ("", "--", "nan", "None", "N/A"):
        return np.nan
    try:
        return float(s)
    except ValueError:
        return np.nan


def clean_numeric_columns(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """Apply clean_vn_number to specified columns."""
    df = df.copy()
    for col in columns:
        if col in df.columns:
            df[col] = df[col].apply(clean_vn_number)
    return df


def dedupe_and_sort(df: pd.DataFrame, on: str = "date") -> pd.DataFrame:
    """Drop duplicate dates, sort ascending."""
    return df.dropna(subset=[on]).drop_duplicates(subset=[on]).sort_values(on).reset_index(drop=True)


def filter_date_range(
    df: pd.DataFrame, start: str, end: str, date_col: str = "date"
) -> pd.DataFrame:
    """Restrict df to [start, end] inclusive."""
    df = df.copy()
    mask = (df[date_col] >= pd.Timestamp(start)) & (df[date_col] <= pd.Timestamp(end))
    return df[mask].reset_index(drop=True)
