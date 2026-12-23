"""LEAF architecture: RegimeEncoder + DynamicRouter + per-FM calibration."""

from __future__ import annotations

import torch
import torch.nn as nn


class RegimeEncoder(nn.Module):
    """Encode 60-day market context into a 32-dim regime embedding.

    Architecture: Linear(d_in → 64) → LayerNorm → mean-pool(time) → MLP(64 → 64 → d_out)
    """

    def __init__(self, input_dim: int, output_dim: int = 32, dropout: float = 0.2):
        super().__init__()
        self.projection = nn.Linear(input_dim, 64)
        self.norm = nn.LayerNorm(64)
        self.mlp = nn.Sequential(
            nn.Linear(64, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, output_dim),
        )

    def forward(self, context: torch.Tensor) -> torch.Tensor:
        """context: (batch, context_len, input_dim) → z: (batch, output_dim)"""
        x = self.norm(self.projection(context))
        x = x.mean(dim=1)
        return self.mlp(x)


class DynamicRouter(nn.Module):
    """Route base forecasts using regime embedding + auxiliary scalar features."""

    def __init__(self, regime_dim: int, aux_dim: int = 0, n_models: int = 3, dropout: float = 0.2):
        super().__init__()
        in_dim = regime_dim + aux_dim
        self.router = nn.Sequential(
            nn.Linear(in_dim, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, n_models),
        )

    def forward(self, z_regime: torch.Tensor, aux: torch.Tensor | None = None) -> torch.Tensor:
        x = z_regime if aux is None else torch.cat([z_regime, aux], dim=1)
        return torch.softmax(self.router(x), dim=1)


class LEAF(nn.Module):
    """LEAF: Lightweight Regime-Aware Ensemble Adapter.

    context (60×8) → RegimeEncoder → z_regime (32) ─┐
                                                    ├─→ Router → weights (3)
    aux (17 scalars) ───────────────────────────────┘
    base_forecasts (3) ─→ per-FM calibration ─→ weighted sum → ŷ
    """

    def __init__(
        self,
        context_dim: int,
        aux_dim: int = 0,
        encoder_dim: int = 32,
        n_models: int = 3,
        calibrate: bool = True,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.encoder = RegimeEncoder(context_dim, encoder_dim, dropout=dropout)
        self.router = DynamicRouter(encoder_dim, aux_dim, n_models, dropout=dropout)
        self.calibrate = calibrate
        if calibrate:
            self.scale = nn.Parameter(torch.ones(n_models))
            self.bias = nn.Parameter(torch.zeros(n_models))

    def forward(
        self,
        context: torch.Tensor,
        base_forecasts: torch.Tensor,
        aux: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        z = self.encoder(context)
        w = self.router(z, aux)
        if self.calibrate:
            base_forecasts = self.scale * base_forecasts + self.bias
        return (base_forecasts * w).sum(dim=1), w
