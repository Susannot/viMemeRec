#!/usr/bin/env python3
"""Step 1: Preprocess context_A & context_B, build catalog, and create leak-free splits."""

from __future__ import annotations

import argparse

from vimemerec.config import load_config
from vimemerec.data.preprocess import preprocess_dataset
from vimemerec.data.splits import build_and_save_splits
from vimemerec.utils.io import seed_everything


def main() -> None:
    parser = argparse.ArgumentParser(description="Preprocess ViMemeRec dataset and build splits.")
    parser.add_argument("--config", default="configs/default.yaml", help="Path to YAML config.")
    parser.add_argument("--override", nargs="*", default=[], help="Dotted key=value overrides.")
    args = parser.parse_args()

    cfg = load_config(args.config, overrides=args.override)
    seed_everything(cfg.seed)

    preprocess_dataset(
        context_a_path=cfg.paths.context_a_path,
        context_b_path=cfg.paths.context_b_path,
        output_dir=cfg.paths.processed_dir,
    )
    build_and_save_splits(
        processed_dir=cfg.paths.processed_dir,
        n_folds=cfg.n_folds,
        seed=cfg.seed,
    )


if __name__ == "__main__":
    main()
