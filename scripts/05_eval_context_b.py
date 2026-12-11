#!/usr/bin/env python3
"""Step 5: Leak-free evaluation on Clean context_B (196 queries; 170 overlapping threads excluded from train)."""

from __future__ import annotations

import argparse

from vimemerec.config import load_config
from vimemerec.eval.context_b import evaluate_clean_context_b


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate leak-free models on Clean context_B.")
    parser.add_argument("--config", default="configs/default.yaml", help="Path to YAML config.")
    parser.add_argument("--override", nargs="*", default=[], help="Dotted key=value overrides.")
    args = parser.parse_args()

    cfg = load_config(args.config, overrides=args.override)
    evaluate_clean_context_b(cfg)


if __name__ == "__main__":
    main()
