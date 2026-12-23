# LEAF Development Report

> **Superseded (2026-12-23).** The results below, including IC +0.0429, chose epochs on the test set and used multi-session labels. They are not valid evidence. Current results: [E002](../experiments/EXPERIMENT_LOG.md).

## 1. Current Summary

Current best version:
- LEAF R4 — 5-seed ensemble

Best result:
- RMSE: 0.02107
- MAE: 0.01349
- IC: +0.0429
- DA: 0.4731

Main conclusion:
LEAF currently outperforms all baselines on RMSE, MAE, and IC, and is the only model with positive IC on the test period.

## 2. Development History

### R0 — Original router
Router collapsed to Chronos-2 and failed to use regime information effectively.

### R1 — Entropy floor
Entropy-deficit penalty reduced collapse but did not provide enough discriminative signal.

### R2 — Per-FM tracking features
Added recent error and directional accuracy, but improvement remained weak.

### R3 — Interaction features + calibration
Added FM disagreement, error correlation, ticker characteristics, and per-FM affine calibration. This was the decisive improvement.

### R4 — Multi-seed ensemble
Averaging 5 seeds stabilized IC and produced the current best deterministic result.

## 3. Current Limitations

1. DA is still below 0.5.
2. Rank IC is not yet reported.
3. No factor-adjusted evaluation.
4. No transaction-cost-aware portfolio simulation.
5. No walk-forward adaptation.

## 4. Next Plan

1. Add Rank IC and daily cross-sectional IC.
2. Add volatility/liquidity regime analysis.
3. Add factor-adjusted IC.
4. Test residual return target.
5. Add portfolio simulation.