"""SBV Refinancing Rate — manual source.

Read user-provided CSV from State Bank of Vietnam, return clean monthly DataFrame.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd


def load_refinancing_rate(path: Path) -> pd.DataFrame:
    """Load refinancing rate CSV.

    Returns DataFrame with columns: month_date, interest_rate, interest_rate_lag1, ir_change.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Refinancing rate file not found: {path}\n"
            f"See data/01_raw/manual/README.md for sourcing instructions."
        )

    df = pd.read_csv(path, encoding="utf-8-sig")

    # Accept multiple schemas — old project has 'interest_rate' / 'month_date' columns,
    # raw SBV download has 'Year' / 'Date (YYYY-MM)' / 'Rate (%)'
    if "Rate (%)" in df.columns:
        df = df.rename(columns={"Rate (%)": "interest_rate"})
    if "Date (YYYY-MM)" in df.columns:
        df["month_date"] = pd.to_datetime(df["Date (YYYY-MM)"] + "-01")
    elif "month_date" in df.columns:
        df["month_date"] = pd.to_datetime(df["month_date"])
    else:
        raise ValueError(
            f"No date column. Expected 'Date (YYYY-MM)' or 'month_date'. Got: {list(df.columns)}"
        )

    if "interest_rate" not in df.columns:
        raise ValueError(
            f"No 'interest_rate' column. Expected 'Rate (%)' or 'interest_rate'. "
            f"Got: {list(df.columns)}"
        )

    df = df.sort_values("month_date").reset_index(drop=True)
    df["interest_rate_lag1"] = df["interest_rate"].shift(1)
    df["ir_change"] = df["interest_rate"].diff()

    return df[["month_date", "interest_rate", "interest_rate_lag1", "ir_change"]]
