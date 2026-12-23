# CLAUDE.md

## Project Role

You are assisting in developing LEAF, a lightweight regime-aware ensemble adapter for time-series foundation models applied to Vietnamese equity return forecasting.

This project must be developed as a scientific research project, not as a trial-and-error coding project. Every change must be motivated by a hypothesis, evaluated against baselines, documented in the experiment log, and interpreted through financial and explainability analysis.

## Current Project Context

LEAF routes three frozen time-series foundation models:
- TimesFM
- Chronos-2
- Moirai-2

The current target is 1-day-ahead log return.

The current LEAF architecture includes:
- RegimeEncoder
- DynamicRouter
- Per-FM affine calibration
- 17 auxiliary features
- Entropy-deficit regularization
- 5-seed ensemble

Before modifying the project, read:
1. README.md
2. PROJECT_STATE.md
3. docs/LEAF_DESIGN.md
4. docs/PIPELINE.md
5. docs/EVALUATION_PROTOCOL.md
6. experiments/EXPERIMENT_LOG.md
7. experiments/DECISION_LOG.md

## Working Rules

Before coding:
1. Identify the problem.
2. State the hypothesis.
3. Propose the experiment ID.
4. List files to change.
5. List expected outputs.
6. Check for leakage risk.

After coding:
1. Save config.
2. Save metrics.
3. Save predictions.
4. Save router weights if applicable.
5. Save regime metrics if applicable.
6. Update experiments/EXPERIMENT_LOG.md.
7. Update experiments/DECISION_LOG.md.
8. Update PROJECT_STATE.md.
9. Update docs/PAPER_CLAIMS.md if evidence changes.

## Required Baselines

Every new LEAF experiment must compare against:
- Previous best LEAF
- Equal-Weight ensemble
- TimesFM
- Chronos-2
- Moirai-2
- ARIMA
- LSTM0

## Required Metrics

Always report:
- RMSE
- MAE
- IC
- Rank IC if available
- DA
- Regime-specific IC
- Router entropy if applicable

## Research Priorities

Do not optimize only RMSE/MAE.

Financial relevance matters:
- IC
- Rank IC
- Regime robustness
- Bear-regime failure prevention
- Factor-adjusted signal
- Portfolio/backtest metrics when available

## Documentation Rules

Every experiment must include:
- Motivation
- Hypothesis
- Change
- Setup
- Result
- Interpretation
- Decision: keep / reject / needs more testing
- Next action

Do not overwrite old results.
Each experiment must have a unique ID:
E001, E002, E003, ...

## Leakage Rules

Never use future information.
Check:
- rolling features use shift(1)
- scaler fit on train only
- feature selection done without test leakage
- LEAF train uses FM validation predictions only
- test is used only for final evaluation