#!/usr/bin/env python3
"""Step 3: Evaluate 5-fold CV baselines (B0 Popularity, B1 Zero-Shot VL+SigLIP2, B2 C2C kNN)."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from vimemerec.config import load_config
from vimemerec.eval.baselines import export_ablation_ladder, run_cv_baselines
from vimemerec.training.trainer import load_embedding_stores


def main() -> None:
    parser = argparse.ArgumentParser(description="Run 5-fold CV baselines.")
    parser.add_argument("--config", default="configs/default.yaml", help="Path to YAML config.")
    parser.add_argument("--override", nargs="*", default=[], help="Dotted key=value overrides.")
    args = parser.parse_args()

    cfg = load_config(args.config, overrides=args.override)
    pdir = Path(cfg.paths.processed_dir)
    occ_df = pd.read_parquet(pdir / "occurrences_a.parquet")
    catalog_df = pd.read_parquet(pdir / "catalog.parquet")
    stores = load_embedding_stores(cfg)

    run_cv_baselines(occ_df=occ_df, catalog_df=catalog_df, stores=stores, cfg=cfg)
    export_ablation_ladder(cfg)


if __name__ == "__main__":
    main()
