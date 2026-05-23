# Pipeline overview

```
[01] collect       scripts/01_collect.py [--mode {auto, legacy, hybrid}]
       │             - auto:    real APIs (VNDirect stocks/indices, Yahoo VIX/HSI/VNM)
       │             - legacy:  copy from fm-forecasting/ project
       │             - hybrid:  auto → fall back to legacy on failure (default)
       │           Foreign + PMI + refinancing rate must be in data/01_raw/
       ▼           manually OR copied via legacy mode.
data/01_raw/

[02] clean         scripts/02_clean.py
       │           Normalize dates/dtypes per source, build unified macro frame
       ▼
data/02_clean/

[03] panel         scripts/03_build_panel.py
       │           Long-format panel: ticker × date × features (OHLCV + macro)
       ▼
data/03_panel/panel.parquet

[04] features      scripts/04_compute_features.py
       │           Stock features (returns, vol, volume) + ensure no leakage
       ▼
data/04_features/panel_features.parquet

[05] splits        scripts/05_create_splits.py
       │           Add targets (y_return_1d), temporal train/val/test split
       ▼           + scale macro features (fit on train only)
data/05_splits/{train,val,test}.csv

[04b] feature-selection   scripts/04b_feature_selection.py  (OPTIONAL/EXPLORATORY)
       │           3-method voting (variance, correlation, MI) over all
       │           candidate features. Used to JUSTIFY the 8 features
       │           hard-coded in config/default.yaml. Not part of `make all`.
       ▼
outputs/feature_selection/{summary.csv, recommended.txt, scores.png}

[06] baselines     scripts/06_run_baselines.py --model {arima,lstm}
       │           ARIMA + LSTM rolling forecast
       ▼
data/06_results/{arima,lstm}_predictions.csv

[07] foundation    scripts/07_run_foundation.py --model {timesfm,chronos2,moirai2}
       │           Zero-shot FM rolling forecast (val + test together)
       ▼
data/06_results/{fm}_{val,test}_predictions.csv

[08] leaf          scripts/08_run_leaf.py
       │           5-seed LEAF ensemble (regime encoder + router + calibration)
       ▼
data/06_results/leaf_predictions.csv

[09] ablation      scripts/09_run_ablation.py
       │           R0 → R4 ablation table
       ▼
data/06_results/leaf_ablation.csv

[10] evaluate      scripts/10_evaluate.py
       │           Metrics, significance tests, portfolio simulation
       ▼
data/06_results/metrics_summary.csv

[11] figures       scripts/11_make_figures.py
       │           Generate paper-ready PNG figures
       ▼
outputs/figures/
```

## Invariants (enforced by tests)

- All splits are temporally disjoint (train < val < test).
- Scaler fits on train only.
- Target uses Close[t+1], never Close[t].
- All rolling features use `.shift(1)` to prevent leakage.
- FMs only see information up to and including day t.
- LEAF training data = FM val predictions (true out-of-sample for FMs).
- Same evaluation period for every model.

## Reproducibility

- `cudnn.deterministic = True` + fixed seeds → byte-reproducible LEAF.
- `uv.lock` pins exact dependency versions.
- Re-run pipeline twice → identical CSV outputs.

## Hand-off between stages

Each stage reads from `data/0X/...` and writes to `data/0(X+1)/...`. No
stage reaches further back than its direct predecessor — this keeps the
pipeline a clean DAG, easy to re-run partially via `make`.
