"""Training loop for LEAF — single seed + multi-seed ensemble.

Protocol (since E001): fit on the first 80% of val dates, pick the epoch on the
last 20% of val dates. Test inputs are used only for the final forward pass, and
test labels are never passed to this module.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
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


@dataclass
class LeafTensors:
    """Inputs for one LEAF run. There is deliberately no field for test labels."""

    ctx_tr: np.ndarray
    base_tr: np.ndarray
    y_tr: np.ndarray
    ctx_es: np.ndarray
    base_es: np.ndarray
    y_es: np.ndarray
    ctx_te: np.ndarray
    base_te: np.ndarray
    aux_tr: np.ndarray | None = None
    aux_es: np.ndarray | None = None
    aux_te: np.ndarray | None = None


def train_one_seed(
    cfg: TrainConfig,
    data: LeafTensors,
    seed: int,
    device: torch.device | str = "cpu",
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Train one LEAF instance, return (test_preds, test_weights, info).

    The returned model is the epoch with the lowest Huber loss on the
    early-stopping block (ctx_es / y_es).
    info: best_epoch (1-based), best_es_loss, es_loss (per epoch), scale, bias.
    """
    set_seed(seed)

    def to_t(a):
        return None if a is None else torch.as_tensor(a, dtype=torch.float32, device=device)

    ctx_tr, base_tr, aux_tr, y_tr = map(to_t, (data.ctx_tr, data.base_tr, data.aux_tr, data.y_tr))
    ctx_es, base_es, aux_es, y_es = map(to_t, (data.ctx_es, data.base_es, data.aux_es, data.y_es))
    ctx_te, base_te, aux_te = map(to_t, (data.ctx_te, data.base_te, data.aux_te))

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

    best_es_loss = float("inf")
    best_epoch = 0
    best_state = None
    es_history = []

    for epoch in range(1, cfg.epochs + 1):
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
            es_pred, _ = leaf(ctx_es, base_es, aux_es)
            es_loss = criterion(es_pred, y_es).item()
        es_history.append(es_loss)
        if es_loss < best_es_loss:
            best_es_loss = es_loss
            best_epoch = epoch
            best_state = {k: v.clone() for k, v in leaf.state_dict().items()}

    leaf.load_state_dict(best_state)
    leaf.eval()

    with torch.no_grad():
        preds, weights = leaf(ctx_te, base_te, aux_te)

    info = {"seed": seed, "best_epoch": best_epoch, "best_es_loss": best_es_loss, "es_loss": es_history}
    if cfg.calibrate:
        info["scale"] = leaf.scale.detach().cpu().numpy().tolist()
        info["bias"] = leaf.bias.detach().cpu().numpy().tolist()

    return preds.cpu().numpy(), weights.cpu().numpy(), info


def _run_job(job):
    # One thread per process: the model is tiny, so parallelism comes from the jobs.
    torch.set_num_threads(1)
    return train_one_seed(*job)


def train_many(
    jobs: list[tuple[TrainConfig, LeafTensors, int]],
    max_workers: int = 5,
) -> list[tuple[np.ndarray, np.ndarray, dict]]:
    """Run independent (cfg, data, seed) jobs in parallel CPU processes, in order."""
    with ProcessPoolExecutor(max_workers=min(max_workers, len(jobs))) as pool:
        return list(pool.map(_run_job, jobs))


def train_multi_seed(
    cfg: TrainConfig,
    data: LeafTensors,
    seeds: list[int],
    max_workers: int = 5,
) -> tuple[np.ndarray, np.ndarray, list[tuple[np.ndarray, np.ndarray, dict]]]:
    """Train seeds in parallel, return ensemble-averaged (preds, weights, per-seed results)."""
    results = train_many([(cfg, data, s) for s in seeds], max_workers=max_workers)
    preds_ensemble = np.stack([r[0] for r in results]).mean(axis=0)
    weights_ensemble = np.stack([r[1] for r in results]).mean(axis=0)
    return preds_ensemble, weights_ensemble, results
