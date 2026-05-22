"""Critical leakage tests for target creation."""

import numpy as np
import pandas as pd

from fmleaf.data.targets import add_log_return_targets, drop_missing_targets


def test_target_uses_future_close():
    """y_return_1d[t] must equal ln(Close[t+1] / Close[t])."""
    df = pd.DataFrame({
        "ticker": ["A"] * 5,
        "date": pd.date_range("2024-01-01", periods=5),
        "Close": [100.0, 102.0, 101.0, 103.0, 105.0],
    })
    out = add_log_return_targets(df, horizons=(1,))
    expected = np.log(102 / 100)
    assert np.isclose(out["y_return_1d"].iloc[0], expected)
    assert pd.isna(out["y_return_1d"].iloc[-1])  # last row has no future


def test_target_5day_horizon():
    """y_return_5d[t] must equal ln(Close[t+5] / Close[t])."""
    df = pd.DataFrame({
        "ticker": ["A"] * 10,
        "date": pd.date_range("2024-01-01", periods=10),
        "Close": np.linspace(100, 110, 10),
    })
    out = add_log_return_targets(df, horizons=(5,))
    expected = np.log(out["Close"].iloc[5] / out["Close"].iloc[0])
    assert np.isclose(out["y_return_5d"].iloc[0], expected)
    # Last 5 rows should be NaN
    assert out["y_return_5d"].iloc[-5:].isna().all()


def test_targets_per_ticker():
    """Targets must NOT cross ticker boundaries."""
    df = pd.DataFrame({
        "ticker": ["A"] * 3 + ["B"] * 3,
        "date": pd.date_range("2024-01-01", periods=6),
        "Close": [100, 101, 102, 200, 201, 202],
    })
    out = add_log_return_targets(df, horizons=(1,))
    # Last row of ticker A must be NaN (no future for A)
    a_last = out[out["ticker"] == "A"].iloc[-1]
    assert pd.isna(a_last["y_return_1d"]), "Last row of A leaks across ticker"


def test_low_correlation_close_ret_vs_y_return():
    """corr(close_ret_1d[t], y_return_1d[t]) should be near 0 (different days)."""
    np.random.seed(0)
    n = 500
    close = 100 * np.exp(np.cumsum(np.random.normal(0, 0.01, n)))
    df = pd.DataFrame({
        "ticker": ["X"] * n,
        "date": pd.date_range("2024-01-01", periods=n, freq="B"),
        "Close": close,
    })
    df["close_ret_1d"] = df["Close"].pct_change()
    df = add_log_return_targets(df, horizons=(1,))
    sub = df.dropna(subset=["close_ret_1d", "y_return_1d"])
    corr = sub["close_ret_1d"].corr(sub["y_return_1d"])
    assert abs(corr) < 0.15, f"Suspiciously high corr={corr:.4f} — possible leakage"


def test_drop_missing_targets():
    """Rows with NaN target are dropped."""
    df = pd.DataFrame({
        "ticker": ["A"] * 4,
        "date": pd.date_range("2024-01-01", periods=4),
        "Close": [100, 101, 102, 103],
    })
    df = add_log_return_targets(df, horizons=(1,))
    out = drop_missing_targets(df, "y_return_1d")
    assert len(out) == 3
    assert out["y_return_1d"].notna().all()
