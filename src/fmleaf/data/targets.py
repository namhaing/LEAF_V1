"""Target creation — CORRECT from the start, no leakage.

The legacy code had a subtle issue where y_return_1d was computed via
close_ret_1d[i+1] which caused confusion in leakage analysis even though
mathematically equivalent. We compute directly from Close prices.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def add_log_return_targets(
    df: pd.DataFrame,
    horizons: tuple[int, ...] = (1, 5),
) -> pd.DataFrame:
    """Add y_return_{h}d log return targets, computed per ticker.

    Definition:  y_return_{h}d[t] = ln(Close[t+h] / Close[t])

    The last `h` rows per ticker get NaN target (no future Close available).

    Args:
        df: long-format panel sorted by [ticker, date], with 'Close' column.
        horizons: list of forecast horizons in days.

    Returns: df with added columns y_return_{h}d for each h, plus y_direction_1d.
    """
    df = df.copy().sort_values(["ticker", "date"]).reset_index(drop=True)

    for h in horizons:
        col = f"y_return_{h}d"
        # Per-ticker: future close shifted back h positions
        future_close = df.groupby("ticker", sort=False)["Close"].shift(-h)
        df[col] = np.log(future_close / df["Close"])

    # Binary direction for 1-day horizon
    if 1 in horizons:
        df["y_direction_1d"] = (df["y_return_1d"] > 0).astype("Int64")
        # Mark NaN where target itself is NaN
        df.loc[df["y_return_1d"].isna(), "y_direction_1d"] = pd.NA

    return df


def drop_missing_targets(df: pd.DataFrame, target_col: str = "y_return_1d") -> pd.DataFrame:
    """Drop rows where target is NaN (typically last `horizon` rows per ticker)."""
    return df.dropna(subset=[target_col]).reset_index(drop=True)
