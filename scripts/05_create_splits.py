"""Step 05 — Add targets, create temporal splits, run leakage validators.

Reads:  data/04_features/panel_features.csv
Writes: data/05_splits/{train,val,test}.csv + full panel with targets
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fmleaf.config import load_config
from fmleaf.data.panel import MACRO_FEATURE_COLS
from fmleaf.data.splits import fit_scaler_on_train, save_scaler, temporal_split
from fmleaf.data.targets import add_log_return_targets, drop_missing_targets, mask_multi_session_targets
from fmleaf.data.validators import check_one_session_target, run_all_checks
from fmleaf.utils import ensure_dir, get_logger, utf8_stdout

utf8_stdout()
log = get_logger("05_create_splits")


def main():
    cfg = load_config()
    feat_path = cfg.paths.features / "panel_features.csv"
    out_dir = ensure_dir(cfg.paths.splits)

    log.info(f"Loading {feat_path}")
    df = pd.read_csv(feat_path, parse_dates=["date"])
    log.info(f"  shape: {df.shape}")

    log.info("Adding log-return targets (horizons 1, 5)...")
    df = add_log_return_targets(df, horizons=(1, 5))

    if cfg.data.keep_all_sessions:
        calendar = pd.read_csv(cfg.paths.clean / "vnindex.csv", parse_dates=["date"])["date"]
        df, n_masked = mask_multi_session_targets(df, calendar)
        log.info(f"  removed {n_masked} targets spanning more than one session (suspended ticker)")

    n_total = len(df)
    df = drop_missing_targets(df, "y_return_1d")
    log.info(f"  after dropping NaN y_return_1d: {len(df)} (-{n_total - len(df)} rows)")

    log.info(f"Splitting at train_end={cfg.data.train_end}, val_end={cfg.data.val_end}")
    train, val, test = temporal_split(df, cfg.data.train_end, cfg.data.val_end)
    log.info(f"  train: {len(train):>6d} rows ({train['date'].min().date()} → {train['date'].max().date()})")
    log.info(f"  val:   {len(val):>6d} rows ({val['date'].min().date()} → {val['date'].max().date()})")
    log.info(f"  test:  {len(test):>6d} rows ({test['date'].min().date()} → {test['date'].max().date()})")

    # --- Scale macro features (match OLD pipeline) ---
    # Scaler fits on TRAIN ONLY. Stock-level features remain unscaled.
    scale_cols = [c for c in MACRO_FEATURE_COLS if c in train.columns]

    # If legacy scaler exists, use it for byte-exact reproduction of OLD results.
    # Otherwise fit a fresh scaler on the macro-deduplicated train data
    # (1 row per date, matching how OLD fit it in preprocess_macro.py).
    legacy_dir = cfg.external_sources.get("legacy_raw_dir")
    legacy_scaler_path = Path(legacy_dir) / "processed" / "macro" / "scaler_macro.pkl" if legacy_dir else None

    if legacy_scaler_path and legacy_scaler_path.exists():
        import pickle
        with open(legacy_scaler_path, "rb") as f:
            scaler = pickle.load(f)
        log.info(f"Using legacy scaler: {legacy_scaler_path}")
        # Reorder scale_cols to match scaler's fit order if available
        if hasattr(scaler, "feature_names_in_"):
            scaler_cols = list(scaler.feature_names_in_)
            scale_cols = [c for c in scaler_cols if c in train.columns]
        train[scale_cols] = scaler.transform(train[scale_cols])
        val[scale_cols] = scaler.transform(val[scale_cols])
        test[scale_cols] = scaler.transform(test[scale_cols])
    else:
        # Fit on macro-deduplicated train (1 row per date — matches OLD method)
        from sklearn.preprocessing import StandardScaler
        macro_train = train[["date"] + scale_cols].drop_duplicates(subset=["date"]).sort_values("date")
        scaler = StandardScaler()
        scaler.fit(macro_train[scale_cols])
        train[scale_cols] = scaler.transform(train[scale_cols])
        val[scale_cols] = scaler.transform(val[scale_cols])
        test[scale_cols] = scaler.transform(test[scale_cols])
        log.info(f"Fit fresh scaler on {len(macro_train)} unique dates")

    save_scaler(scaler, out_dir / "scaler_macro.pkl")
    log.info(f"Scaled {len(scale_cols)} macro features")

    # --- Save ---
    df.to_csv(out_dir / "panel_full.csv", index=False)
    train.to_csv(out_dir / "train.csv", index=False)
    val.to_csv(out_dir / "val.csv", index=False)
    test.to_csv(out_dir / "test.csv", index=False)
    log.info(f"Saved 4 files + scaler to {out_dir}")

    # --- Run validators ---
    log.info("Running data validators...")
    results = run_all_checks(df, train, val, test, expected_tickers=cfg.tickers)
    if cfg.data.keep_all_sessions:
        results.append(check_one_session_target(df, calendar, n_masked))
    all_passed = all(r.passed for r in results)
    for r in results:
        sym = "[OK]" if r.passed else "[FAIL]"
        log.info(f"  {sym} {r.name}: {r.message}")

    if not all_passed:
        log.error("Some checks failed — investigate before training.")
        sys.exit(2)
    log.info("All checks passed.")


if __name__ == "__main__":
    main()
