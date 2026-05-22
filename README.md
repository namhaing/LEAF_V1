# fmleaf — LEAF for Vietnamese Equities

> **LEAF**: Lightweight Regime-Aware Ensemble Adapter for routing 3 frozen time-series foundation models (TimesFM, Chronos-2, Moirai-2) on the VN30 universe.

**Status**: scaffolding phase — being migrated from `fm-forecasting/` legacy code with cleaner structure, full reproducibility, and tests.

---

## Quick start

```bash
# Install uv (one-time, https://docs.astral.sh/uv/)
# Windows:   winget install --id=astral-sh.uv -e
# macOS/Linux: curl -LsSf https://astral.sh/uv/install.sh | sh

# Install dependencies (reads pyproject.toml + creates .venv)
make install
# or:  uv sync

# Place manual macro files (see data/01_raw/manual/README.md)
# - pmi.xlsx
# - refinancing_rate.csv

# Run full pipeline
make all

# Or step by step:
make data          # collect → clean → panel → features → splits
make models        # baselines + foundation models
make leaf          # LEAF ensemble
make eval          # metrics + figures

# Run tests
make test
```

---

## Project structure

```
leaf_v1/
├── README.md
├── pyproject.toml             # dependencies, build, tooling
├── .python-version            # 3.11
├── Makefile                   # one-command pipeline
│
├── config/
│   ├── default.yaml           # ALL hyperparameters / dates / tickers
│   └── data_sources.yaml      # API endpoints, manual file schemas
│
├── data/                      # gitignored
│   ├── 01_raw/
│   │   ├── stocks/            # OHLCV per ticker (auto)
│   │   ├── international/     # VIX, HSI, VNM ETF (auto)
│   │   ├── foreign/           # foreign trading (auto)
│   │   └── manual/            # PMI, refinancing rate (USER provides)
│   ├── 02_clean/              # normalized per-source
│   ├── 03_panel/              # joined long-format panel
│   ├── 04_features/           # feature-engineered panel
│   ├── 05_splits/             # train/val/test
│   └── 06_results/            # model predictions + metrics
│
├── src/fmleaf/                # Python package
│   ├── config.py              # typed config loader
│   ├── utils.py               # seeding, logging, IO
│   ├── data/
│   │   ├── sources/
│   │   │   ├── auto/          # API collectors
│   │   │   └── manual/        # CSV/Excel ingestors
│   │   ├── cleaners.py
│   │   ├── panel.py
│   │   ├── features.py
│   │   ├── targets.py
│   │   ├── splits.py
│   │   └── validators.py      # leakage checks
│   ├── models/
│   │   ├── baselines/         # ARIMA, LSTM
│   │   ├── foundation/        # TimesFM, Chronos-2, Moirai-2
│   │   └── leaf/              # architecture + training + ablation
│   ├── evaluation/
│   │   ├── metrics.py
│   │   ├── significance.py
│   │   └── portfolio.py
│   └── viz/
│       └── figures.py
│
├── scripts/                   # CLI entry points
│   ├── 01_collect.py          ...  11_make_figures.py
│
├── tests/                     # pytest
│   ├── test_config.py
│   ├── test_targets_no_leakage.py
│   └── ...
│
├── outputs/figures/           # paper-ready PNGs
└── docs/
    ├── PIPELINE.md
    └── LEAF_DESIGN.md
```

---

## Migration status

| Phase | Component | Status |
|---|---|---|
| 1 | Scaffolding + config | ✅ done |
| 2 | Data layer (collect → splits) + tests | ⏳ in progress |
| 3 | Models (baselines + FMs + LEAF) | ⏳ pending |
| 4 | Eval + viz + docs | ⏳ pending |

See `docs/PIPELINE.md` for the data flow.

---

## Headline result (from legacy project — to be re-verified post-migration)

| Model | RMSE ↓ | MAE ↓ | IC ↑ | DA ↑ |
|---|---|---|---|---|
| **LEAF (5-seed ensemble)** | **0.02107** | **0.01349** | **+0.0429** | **0.4731** |
| ARIMA | 0.02130 | 0.01370 | −0.0229 | 0.4739 |
| Chronos-2 | 0.02175 | 0.01377 | −0.0557 | 0.4518 |
| TimesFM | 0.02287 | 0.01399 | −0.0566 | 0.4614 |
| Moirai-2 | 0.02469 | 0.01520 | −0.0707 | 0.4563 |

LEAF is the only model with positive IC despite being built from three FMs that are all individually negative-IC on the test period (2024-01-03 → 2025-12-30).

---

## Reproducibility

- `uv.lock` pins exact dependency versions
- `cudnn.deterministic = True` + fixed 5-seed list → byte-identical LEAF output across runs on same hardware
- `pytest` verifies no data leakage in targets/splits/features before any model runs
- `make all` is the only sanctioned entry point
