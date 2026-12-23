"""Sanity checks and leakage detection for the data pipeline.

Run at the end of stage 5 to catch issues before model training. Each
check returns a (passed: bool, message: str) tuple.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from fmleaf.data.targets import target_skips_session


@dataclass
class CheckResult:
    name: str
    passed: bool
    message: str


def check_splits_disjoint(
    train: pd.DataFrame, val: pd.DataFrame, test: pd.DataFrame
) -> CheckResult:
    """Splits must be temporally non-overlapping."""
    if len(train) == 0 or len(val) == 0 or len(test) == 0:
        return CheckResult("splits_disjoint", False, "Empty split detected")

    train_max = pd.to_datetime(train["date"]).max()
    val_min = pd.to_datetime(val["date"]).min()
    val_max = pd.to_datetime(val["date"]).max()
    test_min = pd.to_datetime(test["date"]).min()

    if train_max >= val_min:
        return CheckResult(
            "splits_disjoint",
            False,
            f"Train max ({train_max.date()}) >= val min ({val_min.date()})",
        )
    if val_max >= test_min:
        return CheckResult(
            "splits_disjoint",
            False,
            f"Val max ({val_max.date()}) >= test min ({test_min.date()})",
        )

    return CheckResult(
        "splits_disjoint",
        True,
        f"Train [..{train_max.date()}] | Val [{val_min.date()}..{val_max.date()}] | "
        f"Test [{test_min.date()}..]",
    )


def check_no_target_leakage(
    df: pd.DataFrame,
    target_col: str = "y_return_1d",
    feature_col: str = "close_ret_1d",
    threshold: float = 0.15,
) -> CheckResult:
    """Correlation between current-day return and target should be small.

    `close_ret_1d[t]` and `y_return_1d[t]` are returns on DIFFERENT days, so
    their correlation should be near zero (momentum effect <~0.1).

    A high correlation (>0.5) usually indicates an off-by-one error in the
    target computation.
    """
    sub = df[[target_col, feature_col]].dropna()
    if len(sub) < 100:
        return CheckResult("no_target_leakage", False, "Not enough data to compute correlation")

    corr = sub[target_col].corr(sub[feature_col])
    if abs(corr) > threshold:
        return CheckResult(
            "no_target_leakage",
            False,
            f"corr({feature_col}, {target_col}) = {corr:.4f} > threshold {threshold}",
        )
    return CheckResult(
        "no_target_leakage",
        True,
        f"corr({feature_col}, {target_col}) = {corr:.4f} (OK, < {threshold})",
    )


def check_target_definition(df: pd.DataFrame, horizon: int = 1) -> CheckResult:
    """Verify y_return_{h}d[t] = ln(Close[t+h] / Close[t]) on first ticker."""
    target_col = f"y_return_{horizon}d"
    if target_col not in df.columns:
        return CheckResult("target_definition", False, f"Missing column {target_col}")

    first_ticker = df["ticker"].iloc[0]
    sub = df[df["ticker"] == first_ticker].sort_values("date").reset_index(drop=True)

    # Pick a random index where both close and target are valid
    valid = sub.dropna(subset=[target_col, "Close"])
    if len(valid) < 5:
        return CheckResult("target_definition", False, "Not enough valid rows")

    test_idx = valid.index[len(valid) // 2]  # middle row
    if test_idx + horizon >= len(sub):
        test_idx = valid.index[0]

    expected = float(np.log(sub.iloc[test_idx + horizon]["Close"] / sub.iloc[test_idx]["Close"]))
    actual = float(sub.iloc[test_idx][target_col])

    if not np.isclose(expected, actual, atol=1e-6):
        return CheckResult(
            "target_definition",
            False,
            f"y_return_{horizon}d mismatch at idx {test_idx}: expected {expected:.6f}, got {actual:.6f}",
        )
    return CheckResult(
        "target_definition",
        True,
        f"y_return_{horizon}d[t] = ln(Close[t+{horizon}]/Close[t]) verified for {first_ticker}",
    )


def check_per_ticker_completeness(df: pd.DataFrame, expected_tickers: list[str]) -> CheckResult:
    """All expected tickers present with reasonable row counts."""
    found = set(df["ticker"].unique())
    missing = set(expected_tickers) - found
    if missing:
        return CheckResult(
            "per_ticker_completeness", False, f"Missing tickers: {sorted(missing)}"
        )

    counts = df.groupby("ticker").size()
    min_count = counts.min()
    max_count = counts.max()
    if max_count - min_count > 0.2 * max_count:
        return CheckResult(
            "per_ticker_completeness",
            False,
            f"Ticker row counts vary >20%: min={min_count}, max={max_count}",
        )
    return CheckResult(
        "per_ticker_completeness",
        True,
        f"{len(found)} tickers, rows per ticker in [{min_count}, {max_count}]",
    )


def check_one_session_target(df: pd.DataFrame, calendar: pd.Series, n_masked: int) -> CheckResult:
    """No market session may be missing between a row and the ticker's next row.

    `n_masked` rows were removed on purpose (suspended ticker), so the row before
    each of them legitimately skips one session. Its label is still correct: it was
    computed before the removal.
    """
    skips = int(target_skips_session(df.sort_values(["ticker", "date"]), calendar).sum())
    return CheckResult(
        "one_session_target", skips <= n_masked,
        f"{skips} rows followed by a missing session ({n_masked} expected from suspensions)",
    )


def run_all_checks(
    df: pd.DataFrame,
    train: pd.DataFrame | None = None,
    val: pd.DataFrame | None = None,
    test: pd.DataFrame | None = None,
    expected_tickers: list[str] | None = None,
) -> list[CheckResult]:
    """Run all available validators. Returns list of results."""
    results = []
    results.append(check_target_definition(df))
    results.append(check_no_target_leakage(df))
    if expected_tickers:
        results.append(check_per_ticker_completeness(df, expected_tickers))
    if train is not None and val is not None and test is not None:
        results.append(check_splits_disjoint(train, val, test))
    return results
