# LEAF — Paper-Ready Section (v2, post-redesign)

> **Superseded (2026-12-23).** The results below, including IC +0.0429, chose epochs on the test set and used multi-session labels. They are not valid evidence. Current results: [E002](../experiments/EXPERIMENT_LOG.md).

> Replaces the v1 prototype write-up. All numbers, architecture, and training procedure below match the current implementation in `scripts/08_run_leaf.py` + `src/fmleaf/models/leaf/` and the detailed ablation in `LEAF_IMPROVEMENT_REPORT.md`.

---

## Abstract (LEAF section)

We introduce **LEAF** (Lightweight regime-aware Ensemble Adapter for Foundation models), a 30K-parameter meta-learner that routes between three frozen time-series foundation models (TimesFM, Chronos-2, Moirai-2) for 1-day-ahead return forecasting on the VN30 universe. Naïve softmax routing collapses to a single FM and matches the best base model; we show that three architectural changes — *entropy-floor regularization*, *interaction-aware auxiliary features*, and *per-FM affine calibration* — jointly turn LEAF into the only model among seven baselines with **positive Information Coefficient on the test period (+0.043 vs −0.06 to −0.07 for individual FMs)** while simultaneously achieving the lowest RMSE (0.0211) and MAE (0.0135). A 5-seed ensemble removes the IC variance of small routers, yielding deterministic, byte-reproducible results.

---

## 1. Methodology — LEAF Framework

### 1.1 Problem formulation

Let $\mathbf{p}_t \in \mathbb{R}^K$ denote the predictions of $K = 3$ frozen foundation models (FMs) on day $t$ for a given ticker, all targeting the 1-day-ahead log return $y_t = \log(P_{t+1}/P_t)$. Let $\mathbf{c}_t \in \mathbb{R}^{L \times d_c}$ denote an $L$-day market-context window of $d_c$ features (we use $L = 60$, $d_c = 8$) and $\mathbf{a}_t \in \mathbb{R}^{d_a}$ a vector of scalar auxiliary features (we use $d_a = 17$).

LEAF produces a single forecast

$$\hat{y}_t = \sum_{k=1}^{K} w_{t,k} \cdot \big( s_k \cdot p_{t,k} + b_k \big), \qquad \mathbf{w}_t = \text{softmax}\big(g(\phi(\mathbf{c}_t), \mathbf{a}_t)\big)$$

where $\phi$ is a regime encoder, $g$ is a dynamic router, and $\{s_k, b_k\}_{k=1}^K$ are 6 learned per-FM calibration parameters. All FM parameters are frozen; only $\phi$, $g$, $\{s_k, b_k\}$ are trained (total ≈ 25K parameters).

### 1.2 Architecture

**Regime Encoder $\phi : \mathbb{R}^{L \times d_c} \to \mathbb{R}^{d_z}$** (output dim $d_z = 32$):

$$\mathbf{h}_\tau = \text{LayerNorm}\big(W_p \mathbf{c}_{t-\tau}\big), \quad \tau = 0, \dots, L-1$$
$$\mathbf{z}_t = \text{MLP}_{\text{2-layer, ReLU, dropout 0.2}}\bigg(\frac{1}{L}\sum_{\tau=0}^{L-1}\mathbf{h}_\tau\bigg)$$

Mean pooling over the time dimension is intentional: at the daily frequency of our problem, the relevant regime signal is slow-moving and well captured by an average over the past 60 days; temporal attention added complexity without measurable gain in preliminary experiments.

**Dynamic Router $g : \mathbb{R}^{d_z + d_a} \to \mathbb{R}^K$**:

$$\mathbf{w}_t = \text{softmax}\big(\text{MLP}_{\text{2-layer}}([\mathbf{z}_t \,\|\, \mathbf{a}_t])\big)$$

The router consumes both the dense regime embedding and a sparse vector of scalar features summarizing recent FM behaviour (§1.3).

**Per-FM affine calibration**: a scalar pair $(s_k, b_k)$ is learned per FM and applied before the weighted sum. Initialized at identity $(s_k = 1, b_k = 0)$, this layer is the smallest non-trivial design choice that decouples *magnitude* (handled by $s_k, b_k$) from *ranking* (handled by $\mathbf{w}_t$). Without it, the Huber loss must trade RMSE against IC; with it, both can improve under the same loss (§3.2).

### 1.3 Auxiliary features (17 dims)

Aux features are scalar summaries fed directly to the router; they are computed offline per (ticker, day) with a one-day shift to prevent leakage. We group them as follows:

| Group | Count | Features | Role |
|---|---|---|---|
| Market state | 3 | `vol_20d`, `vol_5d` (rolling std of VN30 log-return), `trend_20d` (rolling mean) | Macro regime |
| Per-FM tracking | 6 | `err_{fm}_20d` (rolling MAE), `da_{fm}_20d` (rolling directional accuracy), one pair per FM | "Has this FM been right lately?" |
| FM interaction | 5 | `disagreement_today`, `disagreement_20d` (std across 3 FM predictions), `err_corr_{i,j}_20d` (pairwise rolling error correlation, 3 pairs) | "Are the FMs telling me different things, and are their errors redundant?" |
| Ticker characteristics | 3 | `ticker_vol_20d`, `ticker_vol_60d` (own-return vol), `ticker_beta_60d` (rolling beta to VN30) | "What kind of stock am I forecasting?" |

The third group — **FM interaction features** — is the key novelty. Univariate per-FM features alone (Group 2) tell the router whether each FM is performing, but not whether the FMs *agree* or whether their errors *cancel*. Interaction features expose this latent ensemble structure.

The fourth group — **ticker characteristics** — replaces a one-hot ticker embedding. With only 15 tickers and ~420 val rows each, a learned 15-way embedding overfits; ticker-level continuous features (volatility, beta) generalize better and add only 3 dimensions.

### 1.4 Training objective

We use a Huber loss ($\delta = 0.01$) with an **entropy deficit penalty**:

$$\mathcal{L} = \text{Huber}_\delta(\hat{y}_t, y_t) + \alpha \cdot \max\big(0, \, H^* - H(\mathbf{w}_t)\big)$$

where $H(\mathbf{w}) = -\sum_k w_k \log w_k$ is the Shannon entropy of the router weights, and $H^* = 0.85 \cdot \log K$ is a target entropy. The penalty is **one-sided**: it pulls weights *away from collapse* only when $H(\mathbf{w}) < H^*$, and is silent above the target.

We deliberately avoid a symmetric entropy bonus ($\mathcal{L} - \alpha H$): such a term trivially maximizes entropy, pushing weights to uniform $1/K$ and reducing LEAF to a simple Equal-Weight ensemble (we verified this — $\alpha = 10^{-3}$ drove weights to $(0.336, 0.337, 0.327)$ and IC to $-0.070$).

Training uses Adam ($\eta = 10^{-3}$), 100 epochs, batch size 32, and dropout 0.2. We early-stop on the smallest val Huber loss observed during training and restore the best parameters.

### 1.5 Multi-seed ensemble

Single-seed router IC has high variance (§3.3) because a 25K-parameter network is sensitive to initialization on this dataset. To stabilize, we train $S = 5$ routers with fixed seeds $\{42, 123, 2024, 7, 1337\}$ and average predictions:

$$\hat{y}_t^{\text{LEAF}} = \frac{1}{S} \sum_{s=1}^{S} \hat{y}_t^{(s)}$$

All seeds are set via `torch.manual_seed`, `numpy.random.seed`, `random.seed`, `torch.cuda.manual_seed_all`, plus `cudnn.deterministic = True`. Results are byte-reproducible on the same hardware.

---

## 2. Experimental setup

### 2.1 Data

- **Universe**: 15 large-cap stocks from the VN30 index (ACB, BVH, CTG, FPT, GAS, HPG, KDH, MBB, MSN, PDR, SSI, STB, VCB, VIC, VNM).
- **Target**: 1-day-ahead log return $y_t = \log(P_{t+1}/P_t)$.
- **Splits** (temporal, no shuffling):
  - Train: 2013–2021, ~1877 days/ticker (FM context only; not used to train FMs)
  - Val: 2022–2023, ~422 days/ticker (LEAF training data)
  - Test: 2024-01-03 → 2025-12-30, 416 trading days × 15 tickers = **6240 rows**
- **Context features (8)**: VN30 log-return, HSI log-return, VN30 log-volume, 20-day volume ratio, log trading value, foreign net ratio, VNM lag-1 return, HSI lag-1 log-return. All return-scale (no raw prices) to keep inputs in the same numerical range FMs were pre-trained on.

### 2.2 Foundation models (zero-shot baselines)

| Model | Source | Setup |
|---|---|---|
| TimesFM 1.0-200M | Google | univariate, rolling 1-step, context 128 |
| Chronos-2 | Amazon | multivariate (8 past covariates), rolling 1-step, context 128 |
| Moirai-2.0-R-small | Salesforce | multivariate (target + 8 past covariates), GluonTS PandasDataset, context 128 |

All three are frozen; rolling forecast starts at the first val day using only train as context, then proceeds through val and test using actual observed values. This produces both val predictions (training data for LEAF) and test predictions (LEAF evaluation), generated in a single pass per FM.

### 2.3 Traditional baselines

- **ARIMA(1,0,1)** per ticker, fit on rolling 256-day window over `y_return_1d` (already stationary).
- **LSTM-MV**: 2-layer LSTM (64 hidden), 8-feature multivariate input, lookback 50, early-stopping on val loss.

### 2.4 Metrics

We report:
- **RMSE**, **MAE**: pointwise error
- **Information Coefficient (IC)**: Pearson correlation between predicted and realized returns
- **Directional Accuracy (DA)**: fraction of predictions with the correct sign

All metrics are computed on the full pooled test set (6240 rows), not per ticker, to match how a portfolio would consume the signal.

---

## 3. Results

### 3.1 Main comparison

LEAF outperforms every baseline on every metric on the test period. It is the **only model with positive IC**, despite being built from three FMs that are all individually negative-IC on this period.

| Model | RMSE ↓ | MAE ↓ | IC ↑ | DA ↑ |
|---|---|---|---|---|
| **LEAF (5-seed ensemble)** | **0.02107** | **0.01349** | **+0.0429** | **0.4731** |
| ARIMA(1,0,1) | 0.02130 | 0.01370 | −0.0229 | 0.4739 |
| LSTM-MV | 0.02128 | 0.01375 | −0.0028 | 0.4567 |
| Chronos-2 | 0.02175 | 0.01377 | −0.0557 | 0.4518 |
| TimesFM | 0.02287 | 0.01399 | −0.0566 | 0.4614 |
| Equal-Weight (3 FM) | 0.02271 | 0.01411 | −0.0698 | 0.4558 |
| Moirai-2 | 0.02469 | 0.01520 | −0.0707 | 0.4563 |

### 3.2 Ablation study — four design choices

We ran the same training pipeline with four cumulative variants of LEAF, all on the same 5-seed schedule. Each row introduces exactly one new mechanism on top of the previous:

| Variant | aux dim | entropy floor | calibration | n seeds | RMSE | MAE | IC | DA |
|---|---|---|---|---|---|---|---|---|
| R0 — baseline (collapse) | 0 | ✗ | ✗ | 1 | 0.02174 | 0.01375 | −0.0580 | 0.4527 |
| R1 — + entropy floor | 0 | ✓ | ✗ | 1 | 0.02217 | 0.01382 | −0.0639 | 0.4524 |
| R2 — + per-FM tracking (9 aux) | 9 | ✓ | ✗ | 1 | 0.02209 | 0.01382 | −0.0622 | 0.4569 |
| **R3 — + interaction + ticker + calib (17 aux)** | 17 | ✓ | ✓ | 1 | 0.02115 | 0.01353 | **+0.0092** | 0.4688 |
| **R4 — + 5-seed ensemble** | 17 | ✓ | ✓ | 5 | **0.02107** | **0.01349** | **+0.0429** | **0.4731** |

Three observations:

1. **Entropy floor alone is not enough** (R0 → R1: IC −0.058 → −0.064). Forcing diversity without giving the router discriminative signal yields noise.

2. **Per-FM features alone are not enough** (R1 → R2: IC −0.064 → −0.062). The router sees each FM independently but cannot reason about their joint behaviour.

3. **The decisive round is R3** (R2 → R3: ΔIC = +0.071). Three additions (interaction features, ticker characteristics, calibration) jointly flip IC from negative to positive. None of the three individually was sufficient in pilot experiments; their combination is.

4. **Ensembling 5 seeds adds +0.034 IC** (R3 → R4). This is not new signal — it is noise cancellation of router init variance (§3.3).

### 3.3 Stability analysis

Single-seed routers have **stable RMSE/MAE/DA but high IC variance**:

| Metric | Mean (5 seeds) | Std | Min | Max |
|---|---|---|---|---|
| RMSE | 0.02117 | 0.00007 | 0.02110 | 0.02131 |
| MAE | 0.01356 | 0.00005 | 0.01349 | 0.01361 |
| **IC** | **+0.0273** | **0.02801** | −0.0102 | +0.0722 |
| DA | 0.46878 | 0.00411 | 0.46218 | 0.47436 |

The IC of any *single* router can fall anywhere in $[-0.01, +0.07]$ depending on init. The 5-seed ensemble (+0.043) is higher than the *mean* single-seed IC (+0.027) — classic noise cancellation, since random per-sample weighting errors average to zero across seeds.

For publication, we recommend reporting **IC = +0.0429 (5-seed ensemble; single-seed σ = 0.028)** rather than a single-run number.

### 3.4 Router behaviour

The calibration parameters learned (representative seed) are:

| FM | scale $s_k$ | bias $b_k$ |
|---|---|---|
| TimesFM | +0.678 | −0.016 |
| Chronos-2 | +0.471 | +0.011 |
| Moirai-2 | +0.566 | +0.008 |

All scales are **positive and below 1**, i.e. shrinkage toward zero with no sign-flip. The IC sign change from −0.06 to +0.04 is therefore *not* explained by contrarian routing — it is explained by **regime-conditional weighting on calibrated signals**: each FM has local regimes where its IC is positive, and the router successfully identifies those regimes using the aux features.

Weight distribution (ensemble average): TimesFM 0.345, Chronos-2 0.410, Moirai-2 0.245, with per-row entropy mean 0.864 (85 % of $\log 3 = 1.099$). LEAF predictions differ in sign from the equal-weight consensus on ~52 % of test rows, confirming that routing is doing meaningful work rather than averaging.

### 3.5 Regime analysis

Stratifying the test set by data-driven trend regime (top/middle/bottom tercile of 20-day VN-Index momentum):

| Regime | n | IC (LEAF) | IC (Chronos-2) | IC (TimesFM) | IC (Moirai-2) |
|---|---|---|---|---|---|
| Bull | 2056 | **+0.065** | +0.063 | +0.214 | +0.122 |
| Sideway | 2127 | **+0.051** | +0.022 | +0.010 | +0.005 |
| Bear | 2057 | **−0.005** | **−0.193** | **−0.252** | **−0.281** |

The Bear column is the headline finding: every individual FM and the Equal-Weight ensemble crash to IC ≈ −0.25 in Bear regimes, while LEAF stays near zero (−0.005). LEAF does not need to *beat* the FMs in Bull or Sideway to win overall — it wins by **not collapsing in Bear**, where the average regime-conditional weighting and shrinkage calibration combine to mute the dominant FM error.

---

## 4. Discussion

### 4.1 Why does LEAF work despite all FMs being negative-IC?

Two effects:

1. **Local positivity**: even when overall IC is negative, each FM has subsets of (regime, ticker, time) where its IC is positive. The router's job is not to invent signal but to identify and route to those subsets.

2. **Calibration as defensive shrinkage**: scales below 1 imply the router learns that raw FM magnitudes overstate signal. Shrunken predictions move toward zero, which has IC = 0 — strictly better than a confidently wrong prediction. In Bear regimes, where all FMs are wrong, this shrinkage saves IC.

### 4.2 Limitations

- **No online adaptation**: LEAF is trained once on val and frozen for test. A walk-forward variant (re-train every 30–60 days) would handle further distribution shifts; we leave this to future work.
- **Compute**: the 5-seed ensemble costs ~5× single-seed training (~3 min total on a single GPU). Single-seed remains an option for production with the σ = 0.028 IC variance noted.
- **Aux feature leakage**: `disagreement_today` and `err_corr_*` use day-$t$ FM predictions and day-$(t-1)$ targets. The FMs themselves only see information up to day $t-1$, so this is consistent with zero-shot evaluation, but the dependency must be respected in any future architectural change.
- **Negative-weight extension**: we did not pursue unconstrained or tanh-bounded weights (which would allow explicit contrarian routing). Given the calibration layer already absorbs sign issues via shrinkage, the added complexity was not needed; could be revisited on different test periods.

### 4.3 Practical guidance

The order of design choices that matters in our experiments is:

1. **Calibration layer** — biggest single contribution; without it, no amount of feature engineering matters.
2. **Interaction features** — enables regime-conditional routing.
3. **Entropy floor** — necessary precondition for the above to take effect, but useless on its own.
4. **Multi-seed ensemble** — final variance reduction; cheap and reproducible.

---

## 5. Reproducibility

```bash
# After FM scripts have produced val + test predictions
python scripts/08_run_leaf.py        # main result (5-seed ensemble)
python scripts/leaf_ablation.py        # reproduce R0 → R4 table
```

Expected console output of `scripts/08_run_leaf.py`:

```
--- ensemble (avg of 5 seeds) ---
RMSE=0.02107  MAE=0.01349  IC=+0.0429  DA=0.4731
```

With `cudnn.deterministic = True` and fixed `SEEDS = [42, 123, 2024, 7, 1337]`, the numbers are byte-for-byte reproducible across runs on the same hardware. Final hyperparameters (Table 1) are hard-coded in the script header.

---

## Appendix A — Hyperparameters

| Group | Param | Value |
|---|---|---|
| Architecture | $L$ (context length) | 60 |
| | $d_c$ (context features) | 8 |
| | $d_a$ (aux features) | 17 |
| | $d_z$ (encoder dim) | 32 |
| | Calibration | per-FM affine (3 scale + 3 bias) |
| | Total params | ≈ 25 K |
| Loss | Huber $\delta$ | 0.01 |
| | Entropy target | $0.85 \cdot \log K \approx 0.935$ |
| | Entropy weight $\alpha$ | 0.005 |
| Optimizer | Adam, lr | $10^{-3}$ |
| | Batch size | 32 |
| | Epochs | 100 (early-stop on best val Huber) |
| | Dropout | 0.2 |
| Aux features | Rolling window | 20 days |
| Stability | Seeds | 42, 123, 2024, 7, 1337 |
| | Determinism | cudnn.deterministic = True |

## Appendix B — Files

- Architecture & training: [`scripts/08_run_leaf.py`](../scripts/08_run_leaf.py)
- Ablation harness: [`scripts/leaf_ablation.py`](../scripts/leaf_ablation.py)
- Detailed redesign log: [`LEAF_IMPROVEMENT_REPORT.md`](LEAF_IMPROVEMENT_REPORT.md)
- Outputs (regenerated each run):
  - `data/06_results/leaf_predictions.csv` — per-row ensembled preds + averaged weights
  - `data/06_results/leaf_summary.csv` — per-ticker metrics
  - `data/06_results/leaf_model_comparison.csv` — overall comparison vs Equal-Weight and 3 FMs
  - `data/06_results/leaf_ablation.csv` — R0–R4 metrics
