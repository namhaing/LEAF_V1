"""Tests for stock feature engineering — verify shift correctness."""

import numpy as np
import pandas as pd

from fmleaf.data.features import add_stock_features


def test_features_added(tiny_panel):
    out = add_stock_features(tiny_panel, windows=[5, 20])
    # All expected feature columns present
    expected = {"close_ret_1d", "log_ret_1d", "vol_5d", "vol_20d",
                "volume_log", "volume_ratio_20d", "trading_value_log"}
    assert expected.issubset(out.columns)


def test_features_per_ticker_independent(tiny_panel):
    """First row of EACH ticker should have NaN close_ret_1d (no prior close)."""
    out = add_stock_features(tiny_panel)
    for ticker in out["ticker"].unique():
        sub = out[out["ticker"] == ticker].sort_values("date")
        assert pd.isna(sub["close_ret_1d"].iloc[0]), f"{ticker}: first row should be NaN"
        assert sub["close_ret_1d"].iloc[1:].notna().all(), f"{ticker}: NaN inside series"


def test_close_ret_matches_manual(tiny_panel):
    """close_ret_1d[t] = Close[t]/Close[t-1] - 1"""
    out = add_stock_features(tiny_panel)
    ticker = out["ticker"].iloc[0]
    sub = out[out["ticker"] == ticker].sort_values("date").reset_index(drop=True)
    expected = sub["Close"].iloc[1] / sub["Close"].iloc[0] - 1
    assert np.isclose(sub["close_ret_1d"].iloc[1], expected)


def test_vol_uses_past_only(tiny_panel):
    """vol_5d[t] should use returns from days [t-4..t], not future."""
    out = add_stock_features(tiny_panel, windows=[5])
    ticker = out["ticker"].iloc[0]
    sub = out[out["ticker"] == ticker].sort_values("date").reset_index(drop=True)

    # First 4 vol_5d entries must be NaN (insufficient history)
    assert sub["vol_5d"].iloc[:4].isna().all()
    # From idx 4 onwards (5th row), vol_5d should be defined
    assert sub["vol_5d"].iloc[4:].notna().all()


def test_features_do_not_mutate_input(tiny_panel):
    before = tiny_panel.copy()
    _ = add_stock_features(tiny_panel)
    pd.testing.assert_frame_equal(tiny_panel, before)
