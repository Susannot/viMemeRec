#!/usr/bin/env python3
"""Step 4: Train 5-Fold PragmaticDualEncoder, calibrate OOF weights, and export ablation & error reports."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from vimemerec.config import load_config
from vimemerec.eval.baselines import export_ablation_ladder
from vimemerec.eval.error_analysis import generate_error_analysis
from vimemerec.features.cache import load_embedding_stores
from vimemerec.training.trainer import train_cv


def main() -> None:
    parser = argparse.ArgumentParser(description="Train 5-fold ViMemeRec Dual-Encoder.")
    parser.add_argument("--config", default="configs/default.yaml", help="Path to YAML config.")
    parser.add_argument("--override", nargs="*", default=[], help="Dotted key=value overrides.")
    parser.add_argument(
        "--ablation",
        action="store_true",
        help="Also train M1_dual_only (without pragmatic heads) to populate full 6-tier ablation table.",
    )
    parser.add_argument(
        "--variant-name",
        default="M3_full_system",
        help="Checkpoint directory variant name.",
    )
    args = parser.parse_args()

    cfg = load_config(args.config, overrides=args.override)
    pdir = Path(cfg.paths.processed_dir)
    occ_df = pd.read_parquet(pdir / "occurrences_a.parquet")
    catalog_df = pd.read_parquet(pdir / "catalog.parquet")
    stores = load_embedding_stores(cfg)

    if args.ablation:
        train_cv(
            occ_df=occ_df,
            catalog_df=catalog_df,
            stores=stores,
            cfg=cfg,
            variant_name="M1_dual_only",
            use_pragmatic_override=False,
        )

    train_cv(
        occ_df=occ_df,
        catalog_df=catalog_df,
        stores=stores,
        cfg=cfg,
        variant_name=args.variant_name,
    )

    export_ablation_ladder(cfg)
    generate_error_analysis(
        occ_df=occ_df,
        catalog_df=catalog_df,
        cfg=cfg,
        variant_name=args.variant_name,
    )


if __name__ == "__main__":
    main()
