"""Pytest fixtures shared across test files."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from fmleaf.config import load_config


@pytest.fixture(scope="session")
def config():
    """Load default config once per session."""
    return load_config()


@pytest.fixture
def tiny_panel():
    """Synthetic 2-ticker × 60-day panel for unit tests.

    Deterministic — same data every call.
    """
    rng = np.random.default_rng(42)
    dates = pd.date_range("2024-01-01", periods=60, freq="B")

    parts = []
    for ticker, drift in [("AAA", 0.0005), ("BBB", -0.0002)]:
        # Simulate prices via random walk
        rets = rng.normal(drift, 0.015, len(dates))
        close = 100.0 * np.exp(np.cumsum(rets))
        parts.append(pd.DataFrame({
            "date": dates,
            "ticker": ticker,
            "Open":  close * (1 + rng.normal(0, 0.002, len(dates))),
            "High":  close * (1 + np.abs(rng.normal(0, 0.005, len(dates)))),
            "Low":   close * (1 - np.abs(rng.normal(0, 0.005, len(dates)))),
            "Close": close,
            "Volume": rng.integers(1e5, 1e6, len(dates)),
        }))
    return pd.concat(parts, ignore_index=True)
