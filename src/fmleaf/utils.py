"""Shared utilities: logging, seeding, IO helpers."""

from __future__ import annotations

import logging
import random
import sys
from pathlib import Path

import numpy as np

try:
    import torch

    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


# ─── Logging ─────────────────────────────────────────────────────────────────
def get_logger(name: str = "fmleaf", level: int = logging.INFO) -> logging.Logger:
    """Get a configured logger. Idempotent — same name returns same logger."""
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger

    logger.setLevel(level)
    handler = logging.StreamHandler(sys.stdout)
    fmt = logging.Formatter(
        fmt="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    handler.setFormatter(fmt)
    logger.addHandler(handler)
    logger.propagate = False
    return logger


# ─── Seeding ─────────────────────────────────────────────────────────────────
def set_seed(seed: int) -> None:
    """Set all random seeds for byte-reproducible runs.

    Covers random, numpy, torch (CPU + CUDA), plus cudnn deterministic flags.
    """
    random.seed(seed)
    np.random.seed(seed)
    if HAS_TORCH:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


# ─── IO helpers ──────────────────────────────────────────────────────────────
def ensure_dir(path: Path) -> Path:
    """mkdir -p"""
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def utf8_stdout() -> None:
    """Reconfigure stdout to UTF-8 (Windows fix)."""
    if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
