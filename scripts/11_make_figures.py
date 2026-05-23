"""Step 11 — Generate paper-ready figures from model outputs."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fmleaf.config import load_config
from fmleaf.utils import get_logger, utf8_stdout
from fmleaf.viz.figures import generate_all

utf8_stdout()
log = get_logger("11_figures")


def main():
    cfg = load_config()
    log.info(f"Reading results from: {cfg.paths.results}")
    log.info(f"Writing figures to:   {cfg.paths.figures}")

    paths = generate_all(cfg.paths.results, cfg.paths.figures, cfg.paths.splits)
    for p in paths:
        log.info(f"  saved: {p}")
    log.info(f"Done. {len(paths)} figures generated.")


if __name__ == "__main__":
    main()
