"""PMI (Purchasing Managers Index) — manual source.

Read Excel/CSV provided by user (S&P Global Vietnam PMI), validate schema,
return clean monthly DataFrame.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd


def load_pmi(path: Path) -> pd.DataFrame:
    """Load PMI from Excel or CSV.

    Returns DataFrame with columns: month_date (YYYY-MM-01), pmi (float), pmi_lag1.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"PMI file not found: {path}\n"
            f"See data/01_raw/manual/README.md for sourcing instructions."
        )

    if path.suffix.lower() in (".xlsx", ".xls"):
        df = pd.read_excel(path)
    else:
        df = pd.read_csv(path, encoding="utf-8-sig")

    # Accept Vietnamese column names from original source
    rename_map = {
        "Năm": "year",
        "Tháng": "month",
        "Chỉ số PMI": "pmi",
        "PMI": "pmi",
    }
    df = df.rename(columns={k: v for k, v in rename_map.items() if k in df.columns})

    # Drop any extra columns (e.g. 'Link')
    keep = [c for c in ["year", "month", "pmi"] if c in df.columns]
    df = df[keep]

    # Expected columns: year, month, pmi
    required = {"year", "month", "pmi"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(
            f"PMI file missing required columns {missing}. "
            f"Got: {list(df.columns)}. See manual/README.md."
        )

    # Build month_date as first day of the (year, month)
    df["month_date"] = pd.to_datetime(
        df[["year", "month"]].assign(day=1).rename(columns={"year": "year", "month": "month"})
    )

    # Lag1 — PMI for month M is announced in month M+1, so model on day d of month M
    # can only use PMI for month M-1 (=> pmi.shift(1))
    df = df.sort_values("month_date").reset_index(drop=True)
    df["pmi_lag1"] = df["pmi"].shift(1)
    df["pmi_change_lag1"] = df["pmi_lag1"].diff()

    return df[["month_date", "pmi", "pmi_lag1", "pmi_change_lag1"]]
