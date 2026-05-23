"""Foreign investor trading flow on HOSE.

Two-stage collection workflow (matching legacy `collect_hose_vnindex_fg.ipynb`):

  1. **Manual base**: user downloads monthly Excel files from cafef.vn
     into `data/01_raw/foreign/vnindex/` (one file per month).
     We merge them into a single base DataFrame.

  2. **HSX API fill**: for any trading day missing from the base, fetch from
     official HSX endpoint and append.
       value endpoint:  /mk/api/v1/market/foreign-trading-value-report
       volume endpoint: /mk/api/v1/market/foreign-trading-volumn-report

Output schema (matches downstream cleaner, Vietnamese headers retained for
back-compat with legacy CSV):
    Ngày, KLGD ròng, GTGD ròng, KL Mua, GT Mua, KL Bán, GT Bán

Units:
    - HSX value comes in million VND → divided by 1000 → billion VND
    - HSX volume comes in "lô" (round-lot) = 100 shares → multiplied by 100 → shares
      NOTE: legacy notebook used ×10 (off by 10x). Verified against cafef:
        HSX raw = 72,202.40 → ×100 = 7,220,240 shares (= cafef value)
"""

from __future__ import annotations

import time
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry


# ─── HSX API endpoints ───────────────────────────────────────────────────────
BASE_URL = "https://api.hsx.vn/mk/api/v1/market"
VALUE_ENDPOINT = BASE_URL + "/foreign-trading-value-report"
VOLUME_ENDPOINT = BASE_URL + "/foreign-trading-volumn-report"

# Output column order (matches downstream cleaner)
OUTPUT_COLUMNS = [
    "Ngày", "KLGD ròng", "GTGD ròng",
    "KL Mua", "GT Mua", "KL Bán", "GT Bán",
]


def _make_session() -> requests.Session:
    """HTTP session with retry policy for transient HSX failures."""
    s = requests.Session()
    retries = Retry(total=5, backoff_factor=1, status_forcelist=[500, 502, 503, 504])
    adapter = HTTPAdapter(max_retries=retries)
    s.mount("http://", adapter)
    s.mount("https://", adapter)
    return s


_SESSION: requests.Session | None = None


def _session() -> requests.Session:
    global _SESSION
    if _SESSION is None:
        _SESSION = _make_session()
    return _SESSION


# ─── Helpers ─────────────────────────────────────────────────────────────────
def clean_number(x) -> float | None:
    """Parse Vietnamese number strings ('1,234', '--', '5%')."""
    if x is None:
        return None
    s = str(x).strip().replace(",", "").replace("%", "")
    if s in ("", "--"):
        return None
    try:
        return float(s)
    except ValueError:
        return None


def trading_daterange(start_date: str, end_date: str):
    """Yield Mon-Fri dates between start and end (inclusive)."""
    current = datetime.strptime(start_date, "%Y-%m-%d")
    end = datetime.strptime(end_date, "%Y-%m-%d")
    while current <= end:
        if current.weekday() < 5:
            yield current.strftime("%Y-%m-%d")
        current += timedelta(days=1)


def _fetch_json(url: str, date_str: str, timeout: int = 20) -> dict | None:
    """One HSX API call for a single date."""
    params = {"fromDate": date_str, "toDate": date_str, "securitiesType": ""}
    headers = {
        "User-Agent": "Mozilla/5.0",
        "Accept": "application/json, text/plain, */*",
        "Connection": "keep-alive",
    }
    try:
        r = _session().get(url, params=params, headers=headers, timeout=timeout)
        r.raise_for_status()
        return r.json()
    except Exception as e:
        print(f"[HSX] error {date_str}: {e}")
        return None


def _parse_value(payload: dict | None) -> dict:
    """Convert mil VND → billion VND for value fields."""
    result = {"GT Mua": None, "GT Bán": None, "GTGD ròng": None}
    if not payload:
        return result
    for row in payload.get("data", []):
        name = row.get("trading_type_name")
        v_mil = clean_number(row.get("foreign_trading_value"))
        if v_mil is None:
            continue
        v_bil = v_mil / 1000
        if name == "Mua":
            result["GT Mua"] = v_bil
        elif name == "Bán":
            result["GT Bán"] = v_bil
        elif name == "Mua - Bán":
            result["GTGD ròng"] = v_bil
    return result


def _parse_volume(payload: dict | None) -> dict:
    """Convert HSX volume from "lô" (1 lô = 100 shares) → actual share count.

    HSX raw API value has decimals (e.g. 72202.40) which confirms unit is
    NOT individual shares but a round-lot. The legacy notebook used ×10 and
    produced values 10× smaller than cafef; ×100 reproduces cafef exactly.
    """
    result = {"KL Mua": None, "KL Bán": None, "KLGD ròng": None}
    if not payload:
        return result
    for row in payload.get("data", []):
        name = row.get("trading_type_name")
        v_lot = clean_number(row.get("foreign_trading_volumn"))
        if v_lot is None:
            continue
        v = v_lot * 100   # 1 lô = 100 cổ phiếu
        if name == "Mua":
            result["KL Mua"] = v
        elif name == "Bán":
            result["KL Bán"] = v
        elif name == "Mua - Bán":
            result["KLGD ròng"] = v
    return result


# ─── Stage 1: merge cafef xlsx ───────────────────────────────────────────────
def merge_cafef_xlsx(xlsx_dir: Path) -> pd.DataFrame:
    """Read all .xlsx files in `xlsx_dir` (one per month from cafef) and merge.

    Each cafef file has rows with the Vietnamese headers listed in OUTPUT_COLUMNS.
    Sheet structure varies slightly across years — we attempt a tolerant read.

    Returns: DataFrame in OUTPUT_COLUMNS order, or empty DataFrame if folder
    is missing/empty.
    """
    xlsx_dir = Path(xlsx_dir)
    if not xlsx_dir.exists():
        print(f"[foreign] cafef folder not found: {xlsx_dir}")
        return pd.DataFrame(columns=OUTPUT_COLUMNS)

    files = sorted(xlsx_dir.glob("*.xlsx"))
    if not files:
        print(f"[foreign] no .xlsx in {xlsx_dir}")
        return pd.DataFrame(columns=OUTPUT_COLUMNS)

    parts = []
    for f in files:
        try:
            df = pd.read_excel(f)
            # Try to detect the right columns (Vietnamese headers may have
            # surrounding whitespace or slight variants)
            df.columns = [str(c).strip() for c in df.columns]
            keep = [c for c in OUTPUT_COLUMNS if c in df.columns]
            if not keep:
                print(f"[foreign] {f.name}: no matching columns, skipping")
                continue
            parts.append(df[keep])
        except Exception as e:
            print(f"[foreign] {f.name}: read error {e}")

    if not parts:
        return pd.DataFrame(columns=OUTPUT_COLUMNS)
    merged = pd.concat(parts, ignore_index=True)
    return merged


# ─── Stage 2: HSX fill missing ───────────────────────────────────────────────
def fill_missing_from_hsx(
    base_df: pd.DataFrame,
    start_date: str,
    end_date: str,
    sleep_between: float = 0.05,
) -> tuple[pd.DataFrame, list[dict]]:
    """For each weekday in [start, end] not present in base_df, fetch from HSX.

    Returns: (new_rows_df, error_log_list)
    """
    if base_df.empty or "Ngày" not in base_df.columns:
        existing_dates = set()
    else:
        # Parse Vietnamese-format dates (dd/mm/YYYY)
        dates = pd.to_datetime(base_df["Ngày"], dayfirst=True, errors="coerce")
        existing_dates = set(dates.dropna().dt.strftime("%Y-%m-%d"))

    expected = list(trading_daterange(start_date, end_date))
    missing = [d for d in expected if d not in existing_dates]

    print(f"[foreign] expected trading days: {len(expected)}")
    print(f"[foreign] in base CSV:           {len(existing_dates)}")
    print(f"[foreign] missing to fetch:      {len(missing)}")

    new_rows, errors = [], []
    for d in missing:
        try:
            v = _parse_value(_fetch_json(VALUE_ENDPOINT, d))
            vol = _parse_volume(_fetch_json(VOLUME_ENDPOINT, d))
            row = {"Ngày": d, **vol, **v}
            if any(row.get(k) is not None for k in OUTPUT_COLUMNS[1:]):
                new_rows.append(row)
            time.sleep(sleep_between)
        except Exception as e:
            errors.append({"Ngày": d, "error": str(e)})
            time.sleep(0.5)

    return pd.DataFrame(new_rows, columns=OUTPUT_COLUMNS), errors


# ─── Top-level orchestrator ──────────────────────────────────────────────────
def collect_foreign(
    start_date: str,
    end_date: str,
    out_path: Path,
    xlsx_dir: Path | None = None,
    skip_hsx_fill: bool = False,
) -> int:
    """Build foreign.csv from (cafef xlsx folder) + (HSX API gap-fill).

    Args:
        start_date, end_date: "YYYY-MM-DD" range to cover.
        out_path: where to write the final foreign.csv.
        xlsx_dir: folder containing user-downloaded cafef monthly .xlsx files.
                  Pass None to skip stage 1 (HSX-only).
        skip_hsx_fill: if True, only merge xlsx files (skip API calls).

    Returns: number of rows written.
    """
    # Stage 1
    if xlsx_dir is not None:
        base = merge_cafef_xlsx(xlsx_dir)
        print(f"[foreign] merged {len(base)} rows from cafef xlsx")
    else:
        base = pd.DataFrame(columns=OUTPUT_COLUMNS)

    # Stage 2
    if not skip_hsx_fill:
        filled, errors = fill_missing_from_hsx(base, start_date, end_date)
        if errors:
            print(f"[foreign] {len(errors)} HSX fetch errors")
    else:
        filled = pd.DataFrame(columns=OUTPUT_COLUMNS)

    # Combine
    combined = pd.concat([base, filled], ignore_index=True)
    if combined.empty:
        print("[foreign] no data collected")
        return 0

    # Normalize dates → dd/mm/YYYY format (matches legacy CSV)
    combined["date_sort"] = pd.to_datetime(combined["Ngày"], dayfirst=True, errors="coerce")
    combined = combined.dropna(subset=["date_sort"]).sort_values("date_sort").drop_duplicates(
        subset=["date_sort"], keep="first"
    )
    combined["Ngày"] = combined["date_sort"].dt.strftime("%d/%m/%Y")

    # Clean numeric columns
    for col in ["GTGD ròng", "GT Mua", "GT Bán"]:
        combined[col] = pd.to_numeric(combined[col], errors="coerce").round(2)
    for col in ["KLGD ròng", "KL Mua", "KL Bán"]:
        combined[col] = pd.to_numeric(combined[col], errors="coerce").round(0).astype("Int64")

    combined = combined[OUTPUT_COLUMNS]
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    combined.to_csv(out_path, index=False, encoding="utf-8-sig")
    print(f"[foreign] wrote {len(combined)} rows → {out_path}")
    return len(combined)


def validate_foreign_csv(path: Path) -> bool:
    """Sanity-check a user-provided foreign.csv has expected headers."""
    if not Path(path).exists():
        return False
    df = pd.read_csv(path, nrows=1, encoding="utf-8")
    return set(OUTPUT_COLUMNS).issubset(set(df.columns))
