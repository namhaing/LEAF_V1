# fmleaf — LEAF for Vietnamese Equities

> **LEAF**: Lightweight Regime-Aware Ensemble Adapter routing 3 frozen time-series foundation models (TimesFM, Chronos-2, Moirai-2) for 1-day-ahead return forecasting on the VN30 universe.

Rebuilt from `fm-forecasting/` with clean architecture, config-driven pipeline, tests, and full reproducibility.

---

## Headline result (test 2024-01-03 → 2025-12-30, 15 tickers × 416 days = 6240 rows)

| Model | RMSE ↓ | MAE ↓ | IC ↑ | DA ↑ |
|---|---|---|---|---|
| **LEAF (5-seed ensemble)** | **0.02107** | **0.01349** | **+0.0429** | **0.4731** |
| ARIMA(1,0,1) | 0.02130 | 0.01370 | −0.0229 | 0.4739 |
| Chronos-2 (zero-shot) | 0.02175 | 0.01377 | −0.0557 | 0.4518 |
| TimesFM 1.0-200M (zero-shot) | 0.02287 | 0.01399 | −0.0566 | 0.4614 |
| Equal-Weight (3 FM) | 0.02271 | 0.01411 | −0.0698 | 0.4558 |
| Moirai-2-R-small (zero-shot) | 0.02469 | 0.01520 | −0.0707 | 0.4563 |

LEAF is the **only model with positive IC** despite being built from three FMs that are all individually negative-IC. See [`docs/LEAF_DESIGN.md`](docs/LEAF_DESIGN.md) for architecture and [`docs/LEAF_IMPROVEMENT_REPORT.md`](docs/LEAF_IMPROVEMENT_REPORT.md) for the 4-round design history.

---

## Quick start

```bash
# 1. Install (uv recommended)
pip install uv
uv sync

# 2. Place manual data files (PMI + refinancing rate)
#    See: data/01_raw/manual/README.md

# 3. Run full pipeline
make all              # data → models → leaf → eval + figures

# Or step by step
make data             # 01 collect → 02 clean → 03 panel → 04 features → 05 splits
make baselines        # ARIMA + LSTM
make foundation       # TimesFM + Chronos-2 + Moirai-2  (heavy; install FM deps first)
make leaf             # 5-seed LEAF ensemble
make ablation         # R0 → R4 ablation table
make eval             # consolidated metrics + figures
make test             # pytest

# Optional / exploratory
make feature-selection  # re-run 3-method voting analysis
```

Foundation models need separate installs (heavy / conflicting deps):
```bash
pip install timesfm
pip install uni2ts gluonts
pip install git+https://github.com/amazon-science/chronos-forecasting.git
```

---

## Project structure

```
leaf_v1/
├── README.md
├── pyproject.toml             # deps + tooling
├── .python-version            # 3.11
├── Makefile                   # one-command pipeline
├── .gitignore
│
├── config/
│   ├── default.yaml           # ALL hyperparameters / dates / tickers
│   └── data_sources.yaml      # API endpoints + manual file schemas
│
├── data/                      # gitignored
│   ├── 01_raw/                # downloaded / manually-placed sources
│   │   ├── stocks/            # OHLCV per ticker
│   │   ├── indices/           # VNINDEX, VN30
│   │   ├── international/     # VIX, HSI, VNM ETF
│   │   ├── foreign/           # foreign trading
│   │   └── manual/            # PMI, refinancing rate (USER-provided)
│   ├── 02_clean/              # normalized per-source
│   ├── 03_panel/              # joined long-format panel
│   ├── 04_features/           # feature-engineered
│   ├── 05_splits/             # train / val / test + scaler
│   └── 06_results/            # model predictions + summaries
│
├── src/fmleaf/                # Python package
│   ├── config.py              # typed config loader
│   ├── utils.py               # seeding, logging, IO
│   │
│   ├── data/
│   │   ├── sources/
│   │   │   ├── auto/          # API collectors (currently bootstrap from legacy)
│   │   │   └── manual/        # PMI, refinancing rate ingestors
│   │   ├── cleaners.py        # date / number normalization
│   │   ├── panel.py           # macro frame + panel construction
│   │   ├── features.py        # stock features (returns, vol, volume)
│   │   ├── targets.py         # y_return_1d, y_return_5d (no leakage)
│   │   ├── splits.py          # temporal splits + scaler-fit-on-train
│   │   ├── validators.py      # leakage / sanity checks
│   │   └── feature_selection.py  # 3-method voting (variance / corr / MI)
│   │
│   ├── models/
│   │   ├── baselines/
│   │   │   ├── arima.py
│   │   │   └── lstm.py
│   │   ├── foundation/
│   │   │   ├── timesfm.py
│   │   │   ├── chronos2.py
│   │   │   └── moirai2.py
│   │   └── leaf/
│   │       ├── architecture.py   # RegimeEncoder, DynamicRouter, LEAF
│   │       ├── features.py       # 17 aux features
│   │       └── train.py          # multi-seed training
│   │
│   ├── evaluation/
│   │   └── metrics.py            # eval_metrics, per-ticker summaries
│   │
│   └── viz/
│       └── figures.py            # 5 paper-ready figures
│
├── scripts/                   # CLI entry points
│   ├── 01_collect.py
│   ├── 02_clean.py
│   ├── 03_build_panel.py
│   ├── 04_compute_features.py
│   ├── 04b_feature_selection.py  # OPTIONAL / exploratory
│   ├── 05_create_splits.py
│   ├── 06_run_baselines.py    # --model {arima, lstm}
│   ├── 07_run_foundation.py   # --model {timesfm, chronos2, moirai2}
│   ├── 08_run_leaf.py
│   ├── 09_run_ablation.py
│   ├── 10_evaluate.py
│   └── 11_make_figures.py
│
├── tests/
│   ├── test_config.py
│   ├── test_targets_no_leakage.py
│   ├── test_splits.py
│   ├── test_features.py
│   └── test_pipeline_reproducibility.py
│
├── outputs/figures/           # 5 committed paper-ready PNGs
│
└── docs/
    ├── PIPELINE.md            # data flow diagram
    ├── LEAF_DESIGN.md         # architecture overview
    ├── LEAF_IMPROVEMENT_REPORT.md  # 4-round design history
    └── LEAF_PAPER_SECTION.md  # paper-ready write-up
```

---

## Pipeline steps

| Step | Script | Reads | Writes |
|---|---|---|---|
| 01 | `01_collect.py` | legacy dir | `data/01_raw/` |
| 02 | `02_clean.py` | `01_raw/` | `data/02_clean/` |
| 03 | `03_build_panel.py` | `02_clean/` | `data/03_panel/panel.csv` |
| 04 | `04_compute_features.py` | `03_panel/` | `data/04_features/panel_features.csv` |
| 04b | `04b_feature_selection.py` (optional) | `05_splits/train.csv` | `outputs/feature_selection/` |
| 05 | `05_create_splits.py` | `04_features/` | `data/05_splits/{train,val,test}.csv` + scaler |
| 06 | `06_run_baselines.py --model X` | `05_splits/` | `data/06_results/{X}_predictions.csv` + `_summary.csv` |
| 07 | `07_run_foundation.py --model X` | `05_splits/` | `data/06_results/{X}_predictions.csv` + val + summary |
| 08 | `08_run_leaf.py` | FM predictions + `05_splits/` | `leaf_predictions.csv` + `leaf_summary.csv` + `leaf_model_comparison.csv` |
| 09 | `09_run_ablation.py` | same as 08 | `leaf_ablation.csv` |
| 10 | `10_evaluate.py` | all summaries | `metrics_summary.csv` |
| 11 | `11_make_figures.py` | `06_results/` | `outputs/figures/fig{1..5}.png` |

See [`docs/PIPELINE.md`](docs/PIPELINE.md) for the full data flow.

---

## Reproducibility guarantees

- **Bit-for-bit identical** with `fm-forecasting/` legacy pipeline (verified on test split: 6240 rows, `y_return_1d` matches to 1e-6)
- **LEAF 5-seed ensemble:** IC = +0.0429 (deterministic given fixed seeds 42, 123, 2024, 7, 1337)
- `cudnn.deterministic = True` + `set_seed()` for full RNG control
- Single source of truth in `config/default.yaml` — change one line, re-run, get new result
- Tests verify: no target leakage, splits disjoint, scaler fit on train only, target definition correct

---

## Key figures (in `outputs/figures/`)

| File | Content |
|---|---|
| `fig1_model_comparison.png` | RMSE/MAE/IC/DA bar chart across all models |
| `fig2_ic_heatmap.png` | Per-ticker × per-model IC heatmap |
| `fig3_regime_weights.png` | LEAF dynamic weights by Bull/Sideway/Bear regime |
| `fig4_weight_timeline.png` | LEAF weights over time with regime background |
| `fig5_ic_per_regime.png` | IC per regime — shows LEAF avoids Bear-regime collapse |

---

## Status

| Phase | Component | Status |
|---|---|---|
| 1 | Scaffolding + config | ✅ |
| 2 | Data layer (collect → splits) + tests + validators | ✅ |
| 3 | All models (baselines + 3 FMs + LEAF + ablation) | ✅ |
| 4 | Eval + figures + reproducibility test + docs | ✅ |
| 5 | Paper-grade evaluation (Sharpe, DM test, bootstrap CI, portfolio) | ⏳ pending |
| 6 | Method extensions (walk-forward, dynamic calibration) | ⏳ pending |
| 7 | Real API collectors (replace legacy bootstrap) | ⏳ pending |

---

## Known issues

- **FM scripts require separate installs** — heavy deps (timesfm, chronos-forecasting, uni2ts+gluonts). Each FM needs its own venv to avoid conflicts. See `docs/REPRODUCING_OLD.md` for setup.
- **Foreign trading flow** uses two-stage workflow — user manually downloads monthly cafef xlsx into `data/01_raw/foreign/vnindex/`, then HSX API auto-fills missing dates. See "Data collection modes" section below.
- **Cross-version reproducibility** — LEAF predictions drift by ~1e-3 across PyTorch versions (e.g., 2.9 vs 2.11) due to float-precision amplification through 100 training epochs. For byte-exact reproduction of OLD results, use `requirements-locked.txt`. See `docs/REPRODUCING_OLD.md`.

---

## Data collection modes (script 01)

```bash
# Full auto — fetch fresh from APIs
python scripts/01_collect.py --mode auto

# Bootstrap from old fm-forecasting/ project (default fallback)
python scripts/01_collect.py --mode legacy

# Hybrid (default) — auto first, fall back to legacy on failure
python scripts/01_collect.py --mode hybrid
```

| Source | Auto provider | Auto status |
|---|---|---|
| Stocks (15 tickers OHLCV) | VNDirect API | ✅ working |
| VNINDEX, VN30 | VNDirect API | ✅ working |
| VIX | Yahoo (`^VIX`) | ✅ working (needs `yfinance`) |
| HSI | Yahoo (`^HSI`) | ✅ working |
| VNM ETF | Yahoo (`VNM`) | ✅ working |
| Foreign trading flow | Cafef xlsx + HSX API fill | ⚠️ semi-auto (see below) |
| PMI Vietnam | Manual (S&P Global) | 📋 user provides `data/01_raw/manual/pmi.xlsx` |
| Refinancing rate | Manual (SBV) | 📋 user provides `data/01_raw/manual/refinancing_rate.csv` |

### Foreign trading flow — two-stage workflow

The foreign-investor trading data uses a **hybrid** collection:

1. **Manual stage (recommended)**: download monthly xlsx files from
   [cafef.vn](https://s.cafef.vn) and place them in
   `data/01_raw/foreign/vnindex/` (one file per month).
2. **API gap-fill (automatic)**: any trading day missing from the merged
   xlsx data is fetched from the official HSX endpoint
   (`api.hsx.vn/mk/api/v1/market/foreign-trading-{value,volumn}-report`).

`scripts/01_collect.py --mode auto` runs both stages automatically.
If you skip stage 1, the script falls back to HSX-only fill (slower because
it has to fetch ~3000+ dates instead of just gaps).
