# LEAF Design — Architecture & Training

This document explains the LEAF architecture in the current pipeline. For the
full design rationale and 4-round ablation story see
[`LEAF_IMPROVEMENT_REPORT.md`](LEAF_IMPROVEMENT_REPORT.md). For paper-ready
write-up see [`LEAF_PAPER_SECTION.md`](LEAF_PAPER_SECTION.md).

---

## Architecture (~25K trainable params)

```
                                       ┌─── per-FM affine calibration ───┐
context (60×8)  →  RegimeEncoder  →  z (32)                              │
                                       │                                  ▼
aux features (17 scalars) ────────────┼──→ Router ──→ softmax weights ──→ Σ wᵢ·(sᵢ pᵢ + bᵢ)  →  ŷ
                                       │
base FM predictions (3) ───────────────┘
```

### Components

**RegimeEncoder** (`fmleaf.models.leaf.architecture.RegimeEncoder`, ~6.9 K params)
- Linear(8 → 64) + LayerNorm
- Mean pool across 60 days (slow-moving regime signal)
- MLP 64 → 64 → 32

**DynamicRouter** (`fmleaf.models.leaf.architecture.DynamicRouter`, ~5 K params)
- Concat [z_regime (32), aux (17)] = 49 dims
- MLP 49 → 64 → 3
- Softmax over 3 base FMs

**Per-FM calibration** (6 params total)
- `scale_k * pred_k + bias_k` per FM (3 scales + 3 biases)
- Identity-initialized
- Decouples magnitude from ranking

### Auxiliary features (17 scalars)

Grouped (see [`fmleaf.models.leaf.features`](../src/fmleaf/models/leaf/features.py)):

| Group | Count | Examples |
|---|---|---|
| Market state | 3 | `vol_20d`, `vol_5d`, `trend_20d` (from vn30_logret) |
| Per-FM rolling tracking | 6 | `err_{fm}_20d`, `da_{fm}_20d` per FM |
| FM interaction | 5 | `disagreement_today/20d`, `err_corr_{ij}_20d` |
| Ticker characteristics | 3 | `ticker_vol_20d/60d`, `ticker_beta_60d` |

All computed with `.shift(1)` to prevent lookahead leakage.

---

## Training

**Loss:**
```
L = Huber(ŷ, y, δ=0.01) + α · max(0, H* − H(w))
α = 0.005,  H* = 0.85 · log(3) ≈ 0.935
```

- Huber for pointwise accuracy
- Entropy-deficit penalty prevents router collapse to a single FM
- Penalty is one-sided (only kicks in below target H*) — see paper for why a
  symmetric entropy bonus degenerates LEAF to Equal-Weight

**Optimizer:** Adam, lr=1e-3, batch=32, 100 epochs, dropout=0.2
**Early-stop:** best Huber loss on the last 20% of val dates; LEAF trains on the first 80%
**Ensemble:** 5 fixed seeds [42, 123, 2024, 7, 1337], averaged predictions
**Determinism:** `cudnn.deterministic=True`, byte-reproducible

---

## Why this design

1. **Frozen base models** — keep TimesFM/Chronos-2/Moirai-2 untouched, train a small adapter
2. **Two information streams** — slow regime context (via encoder) + fast per-sample signals (aux features) feed the router separately
3. **Calibration decouples scale from ranking** — design intent. In E002, calibration (added together with interaction and ticker features) lowered RMSE slightly but turned daily IC negative
4. **Entropy floor (one-sided)** — necessary precondition for the other two pieces to take effect (without it the router collapses to a single FM)
5. **Multi-seed ensemble** — single-seed IC has σ ≈ 0.028; averaging 5 seeds reduces that noise. The earlier +0.0429 result is superseded: in E002 pooled IC is −0.021

---

## Where the code lives

```
src/fmleaf/models/leaf/
├── architecture.py    # RegimeEncoder, DynamicRouter, LEAF
├── features.py        # 17 aux features + context window builder
└── train.py           # TrainConfig + train_one_seed + train_multi_seed

scripts/
├── 08_run_leaf.py     # 5-seed ensemble main result (entry point)
└── 09_run_ablation.py # R0 → R4 ablation table

config/default.yaml    # all hyperparameters (single source of truth)
```

Reproducibility:
- Determinism enforced via `set_seed()` (torch + numpy + random + cudnn.deterministic).
- 5-seed ensemble averaged over fixed seeds `[42, 123, 2024, 7, 1337]`.
- For byte-exact match with original OLD env_core results, see [`REPRODUCING_OLD.md`](REPRODUCING_OLD.md).
