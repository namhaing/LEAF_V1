"""Typed configuration loader.

Single source of truth: config/default.yaml. All hyper-parameters and paths
flow from here so changing one place re-configures the entire pipeline.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


# ─── Repo paths ──────────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config" / "default.yaml"
DATA_SOURCES_PATH = PROJECT_ROOT / "config" / "data_sources.yaml"


# ─── Dataclasses ─────────────────────────────────────────────────────────────
@dataclass(frozen=True)
class DataCfg:
    start_date: str
    end_date: str
    train_end: str
    val_end: str
    panel_start: str
    # False = legacy panel (drops Vietnamese sessions on US/HK holidays). True from E002 on.
    keep_all_sessions: bool = False


@dataclass(frozen=True)
class TargetCfg:
    name: str
    type: str
    horizon_days: int


@dataclass(frozen=True)
class LeafLossCfg:
    huber_delta: float
    entropy_target_frac: float
    entropy_alpha: float


@dataclass(frozen=True)
class LeafCfg:
    context_len: int
    encoder_dim: int
    dropout: float
    calibrate: bool
    aux_features: dict[str, list[str]]
    rolling_window: int
    epochs: int
    batch_size: int
    lr: float
    loss: LeafLossCfg
    seeds: list[int]

    @property
    def all_aux_features(self) -> list[str]:
        """Flatten aux_features dict into a single ordered list."""
        out = []
        for group in ["market", "fm_track", "interaction", "ticker"]:
            out.extend(self.aux_features.get(group, []))
        return out


@dataclass(frozen=True)
class PathsCfg:
    raw: Path
    clean: Path
    panel: Path
    features: Path
    splits: Path
    results: Path
    figures: Path

    def resolve(self, root: Path) -> "PathsCfg":
        """Make all paths absolute under root."""
        return PathsCfg(
            raw=root / self.raw,
            clean=root / self.clean,
            panel=root / self.panel,
            features=root / self.features,
            splits=root / self.splits,
            results=root / self.results,
            figures=root / self.figures,
        )


@dataclass(frozen=True)
class Config:
    project_name: str
    seed: int
    data: DataCfg
    tickers: list[str]
    context_features: list[str]
    rolling_windows: list[int]
    target: TargetCfg
    leaf: LeafCfg
    foundation_models: dict[str, dict[str, Any]]
    baselines: dict[str, dict[str, Any]]
    paths: PathsCfg
    external_sources: dict[str, Any] = field(default_factory=dict)


# ─── Loader ──────────────────────────────────────────────────────────────────
def load_config(path: Path | None = None) -> Config:
    """Load config from YAML and return typed Config object.

    Override path via env var FMLEAF_CONFIG.
    """
    if path is None:
        path = Path(os.environ.get("FMLEAF_CONFIG", DEFAULT_CONFIG_PATH))

    with open(path) as f:
        raw = yaml.safe_load(f)

    paths = PathsCfg(
        raw=Path(raw["paths"]["raw"]),
        clean=Path(raw["paths"]["clean"]),
        panel=Path(raw["paths"]["panel"]),
        features=Path(raw["paths"]["features"]),
        splits=Path(raw["paths"]["splits"]),
        results=Path(raw["paths"]["results"]),
        figures=Path(raw["paths"]["figures"]),
    ).resolve(PROJECT_ROOT)

    leaf_raw = raw["leaf"]
    leaf = LeafCfg(
        context_len=leaf_raw["context_len"],
        encoder_dim=leaf_raw["encoder_dim"],
        dropout=leaf_raw["dropout"],
        calibrate=leaf_raw["calibrate"],
        aux_features=leaf_raw["aux_features"],
        rolling_window=leaf_raw["rolling_window"],
        epochs=leaf_raw["epochs"],
        batch_size=leaf_raw["batch_size"],
        lr=float(leaf_raw["lr"]),
        loss=LeafLossCfg(
            huber_delta=float(leaf_raw["loss"]["huber_delta"]),
            entropy_target_frac=float(leaf_raw["loss"]["entropy_target_frac"]),
            entropy_alpha=float(leaf_raw["loss"]["entropy_alpha"]),
        ),
        seeds=leaf_raw["seeds"],
    )

    return Config(
        project_name=raw["project"]["name"],
        seed=raw["project"]["seed"],
        data=DataCfg(**raw["data"]),
        tickers=raw["tickers"],
        context_features=raw["features"]["context"],
        rolling_windows=raw["features"]["rolling_windows"],
        target=TargetCfg(**raw["target"]),
        leaf=leaf,
        foundation_models=raw["foundation_models"],
        baselines=raw["baselines"],
        paths=paths,
        external_sources=raw.get("external_sources", {}),
    )


def load_data_sources(path: Path | None = None) -> dict[str, Any]:
    """Load data_sources.yaml (raw dict — no schema enforcement)."""
    if path is None:
        path = DATA_SOURCES_PATH
    with open(path) as f:
        return yaml.safe_load(f)


def config_hash(config: Config) -> str:
    """Short stable hash of config for reproducibility tracking."""
    import hashlib
    import json
    from dataclasses import asdict

    def _serialize(obj: Any) -> Any:
        if isinstance(obj, Path):
            return str(obj)
        if hasattr(obj, "__dict__"):
            return asdict(obj)
        return obj

    json_str = json.dumps(_serialize(config), sort_keys=True, default=str)
    return hashlib.sha256(json_str.encode()).hexdigest()[:8]
