"""Training loop for LEAF — single seed + multi-seed ensemble."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn

from fmleaf.models.leaf.architecture import LEAF
from fmleaf.utils import set_seed


@dataclass
class TrainConfig:
    context_dim: int
    aux_dim: int
    encoder_dim: int
    n_models: int = 3
    calibrate: bool = True
    dropout: float = 0.2
    lr: float = 1e-3
    epochs: int = 100
    batch_size: int = 32
    huber_delta: float = 0.01
    entropy_target_frac: float = 0.85
    entropy_alpha: float = 0.005
    use_entropy: bool = True


def train_one_seed(
    cfg: TrainConfig,
    ctx_tr: torch.Tensor, ctx_te: torch.Tensor,
    base_tr: torch.Tensor, base_te: torch.Tensor,
    aux_tr: torch.Tensor | None, aux_te: torch.Tensor | None,
    y_tr: torch.Tensor, y_te: torch.Tensor,
    seed: int,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Train one LEAF instance, return (test_preds, test_weights, learned_calib_dict)."""
    set_seed(seed)

    leaf = LEAF(
        context_dim=cfg.context_dim,
        aux_dim=cfg.aux_dim,
        encoder_dim=cfg.encoder_dim,
        n_models=cfg.n_models,
        calibrate=cfg.calibrate,
        dropout=cfg.dropout,
    ).to(device)

    optimizer = torch.optim.Adam(leaf.parameters(), lr=cfg.lr)
    criterion = nn.HuberLoss(delta=cfg.huber_delta)

    max_entropy = float(np.log(cfg.n_models))
    target_entropy = cfg.entropy_target_frac * max_entropy

    best_val_loss = float("inf")
    best_state = None

    for _ in range(cfg.epochs):
        leaf.train()
        idx = torch.randperm(len(ctx_tr))
        for i in range(0, len(ctx_tr), cfg.batch_size):
            b = idx[i : i + cfg.batch_size]
            optimizer.zero_grad()
            aux_b = aux_tr[b] if aux_tr is not None else None
            pred, w = leaf(ctx_tr[b], base_tr[b], aux_b)
            loss = criterion(pred, y_tr[b])
            if cfg.use_entropy:
                ent = -(w * torch.log(w + 1e-9)).sum(dim=1).mean()
                deficit = torch.clamp(target_entropy - ent, min=0.0)
                loss = loss + cfg.entropy_alpha * deficit
            loss.backward()
            optimizer.step()

        leaf.eval()
        with torch.no_grad():
            vp, _ = leaf(ctx_te, base_te, aux_te)
            vloss = criterion(vp, y_te).item()
        if vloss < best_val_loss:
            best_val_loss = vloss
            best_state = {k: v.clone() for k, v in leaf.state_dict().items()}

    leaf.load_state_dict(best_state)
    leaf.eval()

    with torch.no_grad():
        preds, weights = leaf(ctx_te, base_te, aux_te)

    calib = {}
    if cfg.calibrate:
        calib = {
            "scale": leaf.scale.detach().cpu().numpy().tolist(),
            "bias": leaf.bias.detach().cpu().numpy().tolist(),
        }

    return preds.cpu().numpy(), weights.cpu().numpy(), calib


def train_multi_seed(
    cfg: TrainConfig,
    ctx_tr, ctx_te, base_tr, base_te, aux_tr, aux_te, y_tr, y_te,
    seeds: list[int],
    device: torch.device,
    on_seed_callback=None,
) -> tuple[np.ndarray, np.ndarray, list[dict]]:
    """Train multiple seeds, return ensemble-averaged (preds, weights, [calibs])."""
    all_preds, all_weights, all_calibs = [], [], []
    for s in seeds:
        p, w, c = train_one_seed(
            cfg, ctx_tr, ctx_te, base_tr, base_te,
            aux_tr, aux_te, y_tr, y_te, seed=s, device=device,
        )
        all_preds.append(p)
        all_weights.append(w)
        all_calibs.append(c)
        if on_seed_callback:
            on_seed_callback(s, p, w, c)

    preds_ensemble = np.stack(all_preds).mean(axis=0)
    weights_ensemble = np.stack(all_weights).mean(axis=0)
    return preds_ensemble, weights_ensemble, all_calibs
