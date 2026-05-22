# LEAF VN Pipeline — one-command reproducibility
# Usage:
#   make all          full pipeline (data → models → leaf → eval)
#   make data         data layer only
#   make models       run all models (after data)
#   make leaf         run LEAF (after models)
#   make eval         evaluate + figures
#   make test         pytest
#   make clean        wipe intermediate data (keeps raw)
#   make clean-all    wipe everything including raw

PYTHON := uv run python
PYTEST := uv run pytest

# ── Top-level targets ────────────────────────────────────────────────────────
.PHONY: all data models leaf eval test clean clean-all install

all: leaf eval

install:
	uv sync

# ── Data pipeline ────────────────────────────────────────────────────────────
.PHONY: collect clean-source build-panel features splits

data: collect clean-source build-panel features splits

collect:
	$(PYTHON) scripts/01_collect.py

clean-source:
	$(PYTHON) scripts/02_clean.py

build-panel:
	$(PYTHON) scripts/03_build_panel.py

features:
	$(PYTHON) scripts/04_compute_features.py

splits:
	$(PYTHON) scripts/05_create_splits.py

# Optional, exploratory — re-runs the 3-method feature voting analysis
# that justified the 8 features in config/default.yaml. NOT part of `make all`.
feature-selection:
	$(PYTHON) scripts/04b_feature_selection.py

# ── Models ───────────────────────────────────────────────────────────────────
.PHONY: baselines foundation

models: baselines foundation

baselines:
	$(PYTHON) scripts/06_run_baselines.py --model arima
	$(PYTHON) scripts/06_run_baselines.py --model lstm

foundation:
	$(PYTHON) scripts/07_run_foundation.py --model timesfm
	$(PYTHON) scripts/07_run_foundation.py --model chronos2
	$(PYTHON) scripts/07_run_foundation.py --model moirai2

# ── LEAF ─────────────────────────────────────────────────────────────────────
.PHONY: ablation

leaf: models
	$(PYTHON) scripts/08_run_leaf.py

ablation: models
	$(PYTHON) scripts/09_run_ablation.py

# ── Evaluation + figures ─────────────────────────────────────────────────────
eval: leaf
	$(PYTHON) scripts/10_evaluate.py
	$(PYTHON) scripts/11_make_figures.py

# ── Utilities ────────────────────────────────────────────────────────────────
test:
	$(PYTEST) tests/

clean:
	rm -rf data/02_clean/* data/03_panel/* data/04_features/* data/05_splits/* data/06_results/*

clean-all: clean
	rm -rf data/01_raw/*
