# Paper Claims

## Claim 1 — LEAF improves over individual foundation models

Status: strong

Evidence:
- LEAF IC: +0.0429
- TimesFM IC: -0.0566
- Chronos-2 IC: -0.0557
- Moirai-2 IC: -0.0707

## Claim 2 — LEAF improves over Equal-Weight ensemble

Status: strong

Evidence:
- LEAF RMSE: 0.02107
- Equal-Weight RMSE: 0.02271
- LEAF IC: +0.0429
- Equal-Weight IC: -0.0698

## Claim 3 — Calibration and interaction features are decisive

Status: moderate to strong

Evidence:
- R2 IC: -0.0581 / -0.0622 depending table
- R3 IC: +0.0438 or +0.0092 depending seed/ablation setting
- R4 IC: +0.0429

Need:
- More clean ablation separating calibration vs interaction features.

## Claim 4 — LEAF avoids Bear-regime collapse

Status: moderate

Evidence:
- LEAF Bear IC near zero.
- Individual FMs strongly negative in Bear regime.

Need:
- More regime definitions: volatility, liquidity, stress.

## Claim 5 — LEAF contains residual alpha beyond market factors

Status: untested

Need:
- Factor regression.
- Residual return target.
- Factor-adjusted IC.