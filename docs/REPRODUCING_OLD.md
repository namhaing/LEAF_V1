# Reproducing OLD fm-forecasting/ results bit-for-bit

> **Superseded (2026-12-23).** The results below, including IC +0.0429, chose epochs on the test set and used multi-session labels. They are not valid evidence. Current results: [E002](../experiments/EXPERIMENT_LOG.md).

The current `.venv` uses recent library versions (torch 2.9.x, pandas 3.x,
numpy 2.x) which produce results that differ from OLD by ~0.001 IC due to
float-precision drift amplified through 100 training epochs.

To **byte-reproduce OLD results**, recreate OLD's exact environment using
`requirements-locked.txt`.

---

## OLD env versions (source: conda env_core)

```
Python              3.10.20
torch               2.11.0
numpy               1.26.4
pandas              2.1.4
scipy               1.11.4
scikit-learn        1.7.2
statsmodels         0.14.6
matplotlib          3.10.8
seaborn             0.13.2
pyyaml              6.0.3
tqdm                4.67.3
huggingface_hub     0.36.2
openpyxl            3.1.5
requests            2.32.5
yfinance            0.2.57
hmmlearn            0.3.3

(Foundation models)
timesfm             1.3.0
uni2ts              2.0.0
gluonts             0.14.4
chronos             0.3
```

---

## Setup steps

### Quick way — 1 command (Windows)

```cmd
cd d:\leaf_v1
scripts\utils\setup_locked_env.bat
```

This runs all 3 steps below automatically. Estimated time: 5–10 min.

### Manual way — step by step

#### 1. Install Python 3.10.20

```bash
uv python install 3.10.20
```

#### 2. Create venv with locked Python version

```bash
cd d:/leaf_v1
uv venv .venv_locked --python 3.10.20
```

#### 3. Install locked dependencies

```bash
uv pip install --python .venv_locked/Scripts/python.exe -r requirements-locked.txt
```

### 4. (Optional) Install FMs separately

```bash
uv pip install --python .venv_locked/Scripts/python.exe timesfm==1.3.0
uv pip install --python .venv_locked/Scripts/python.exe uni2ts==2.0.0 gluonts==0.14.4
uv pip install --python .venv_locked/Scripts/python.exe \
    "chronos-forecasting @ git+https://github.com/amazon-science/chronos-forecasting.git"
```

### 5. Run pipeline with locked env

```bash
# Data pipeline
.venv_locked/Scripts/python.exe scripts/01_collect.py --mode legacy
.venv_locked/Scripts/python.exe scripts/02_clean.py
.venv_locked/Scripts/python.exe scripts/03_build_panel.py
.venv_locked/Scripts/python.exe scripts/04_compute_features.py
.venv_locked/Scripts/python.exe scripts/05_create_splits.py

# Models
.venv_locked/Scripts/python.exe scripts/06_run_baselines.py --model arima
.venv_locked/Scripts/python.exe scripts/06_run_baselines.py --model lstm
.venv_locked/Scripts/python.exe scripts/08_run_leaf.py

# Compare
.venv_locked/Scripts/python.exe scripts/utils/diff_old_vs_new.py
```

---

## Expected result

After running with locked env:

- ARIMA: identical to OLD (already byte-exact even with new env)
- LSTM: identical to OLD (RMSE=0.02128, IC=-0.0028)
- LEAF: **identical to OLD** (RMSE=0.02107, IC=+0.0429, leaf_pred max_diff ≤ 1e-10)

If LEAF still drifts after locked env → remaining noise is from BLAS backend
(MKL vs OpenBLAS) which depends on platform. Cannot fix further without Docker.

---

## Why current env (.venv) gives different LEAF result

| | Current `.venv` | OLD env_core | Effect |
|---|---|---|---|
| Python | 3.12.4 | 3.10.20 | Different bytecode → marginal RNG diff |
| torch | 2.9.1 | 2.11.0 | Different `nn.Linear` default init algorithm |
| numpy | 2.2.6 | 1.26.4 | numpy 2.x breaking float ops changes |
| pandas | 3.0.0 | 2.1.4 | Different rolling.std() internal |
| sklearn | 1.8.0 | 1.7.2 | Different StandardScaler trailing bit |

These cumulate to ~1e-15 input noise → 1e-3 LEAF prediction drift after 100 epochs.

---

## Recommendation

- **For active development** (current pipeline): use `.venv` with `pyproject.toml`
  (current versions). Reproducible within itself.
- **For byte-match with OLD/paper figures**: use `.venv_locked` with
  `requirements-locked.txt`. Slower setup but reproduces OLD exactly.
- **For deployment / paper submission**: pin `.venv_locked` versions in
  `pyproject.toml` and remove `.venv`.
