"""Sanity tests for config loading."""

import pytest

from fmleaf.config import config_hash, load_config


def test_config_loads():
    cfg = load_config()
    assert cfg.project_name == "fmleaf"
    assert len(cfg.tickers) == 15
    assert cfg.data.train_end < cfg.data.val_end < cfg.data.end_date


def test_aux_features_total_17():
    cfg = load_config()
    aux = cfg.leaf.all_aux_features
    assert len(aux) == 17, f"Expected 17 aux features, got {len(aux)}"
    assert len(set(aux)) == 17, "Aux features must be unique"


def test_context_features_8():
    cfg = load_config()
    assert len(cfg.context_features) == 8


def test_seeds_count():
    cfg = load_config()
    assert len(cfg.leaf.seeds) == 5


def test_config_hash_deterministic():
    cfg1 = load_config()
    cfg2 = load_config()
    assert config_hash(cfg1) == config_hash(cfg2)


def test_paths_are_absolute():
    cfg = load_config()
    assert cfg.paths.raw.is_absolute()
    assert cfg.paths.results.is_absolute()
