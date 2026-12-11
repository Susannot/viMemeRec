#!/usr/bin/env python3
"""Step 2: Extract & cache frozen multimodal embeddings (Qwen3-VL-Embedding, SigLIP2, BGE-M3)."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd

from vimemerec.config import load_config
from vimemerec.features.extract_siglip2 import extract_siglip2_embeddings
from vimemerec.features.extract_text import extract_text_embeddings
from vimemerec.features.extract_vl import extract_vl_embeddings
from vimemerec.features.optional_ocr import extract_optional_ocr
from vimemerec.utils.io import MediaReader
from vimemerec.utils.logging import get_logger

logger = get_logger("02_extract_features")


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract and cache frozen embeddings on Drive.")
    parser.add_argument("--config", default="configs/default.yaml", help="Path to YAML config.")
    parser.add_argument("--override", nargs="*", default=[], help="Dotted key=value overrides.")
    parser.add_argument("--limit", type=int, default=None, help="Limit images for fast smoke test.")
    parser.add_argument("--skip-vl", action="store_true", help="Skip Qwen3-VL extraction.")
    parser.add_argument("--skip-siglip", action="store_true", help="Skip SigLIP2 extraction.")
    parser.add_argument("--skip-text", action="store_true", help="Skip BGE-M3 text extraction.")
    parser.add_argument("--run-optional-ocr", action="store_true", help="Run optional OCR hook.")
    args = parser.parse_args()

    cfg = load_config(args.config, overrides=args.override)
    pdir = Path(cfg.paths.processed_dir)
    manifest_df = pd.read_parquet(pdir / "media_manifest.parquet")
    occ_df = pd.read_parquet(pdir / "occurrences_a.parquet")
    b_path = pdir / "queries_b.parquet"
    b_df = pd.read_parquet(b_path) if b_path.exists() else None

    readers: Dict[str, MediaReader] = {"context_a": MediaReader(cfg.paths.context_a_path)}
    if cfg.paths.context_b_path and Path(cfg.paths.context_b_path).exists():
        readers["context_b"] = MediaReader(cfg.paths.context_b_path)

    def load_bytes(item: Dict[str, Any]) -> bytes:
        src = str(item["source"])
        rel = str(item["relpath"])
        return readers[src].read_bytes(rel)

    try:
        all_items = manifest_df.to_dict(orient="records")
        ctx_items = [it for it in all_items if it["is_context_image"]]
        meme_items = [it for it in all_items if it["is_meme_image"]]

        if not args.skip_vl:
            extract_vl_embeddings(
                items=ctx_items,
                byte_loader=load_bytes,
                cache_dir=cfg.paths.cache_dir,
                model_name=cfg.features.vl_model,
                mrl_dim=cfg.features.vl_mrl_dim,
                max_image_size=cfg.features.vl_max_image_size,
                prompt=cfg.features.vl_context_prompt,
                role_tag="context",
                batch_size=cfg.features.vl_batch_size,
                checkpoint_every=cfg.features.vl_checkpoint_every,
                limit=args.limit,
            )
            extract_vl_embeddings(
                items=meme_items,
                byte_loader=load_bytes,
                cache_dir=cfg.paths.cache_dir,
                model_name=cfg.features.vl_model,
                mrl_dim=cfg.features.vl_mrl_dim,
                max_image_size=cfg.features.vl_max_image_size,
                prompt=cfg.features.vl_meme_prompt,
                role_tag="meme",
                batch_size=cfg.features.vl_batch_size,
                checkpoint_every=cfg.features.vl_checkpoint_every,
                limit=args.limit,
            )

        if not args.skip_siglip:
            extract_siglip2_embeddings(
                items=all_items,
                byte_loader=load_bytes,
                cache_dir=cfg.paths.cache_dir,
                model_name=cfg.features.siglip_model,
                batch_size=cfg.features.siglip_batch_size,
                checkpoint_every=cfg.features.siglip_checkpoint_every,
                limit=args.limit,
            )

        if not args.skip_text:
            texts: List[str] = (
                occ_df["root_text"].tolist()
                + occ_df["parent_text"].tolist()
                + occ_df["reply_text"].tolist()
            )
            if b_df is not None:
                texts += b_df["root_text"].tolist() + b_df["parent_text"].tolist()
            extract_text_embeddings(
                texts=texts,
                cache_dir=cfg.paths.cache_dir,
                model_name=cfg.features.text_model,
                batch_size=cfg.features.text_batch_size,
            )

        if args.run_optional_ocr or cfg.features.use_optional_ocr:
            extract_optional_ocr(
                items=all_items,
                byte_loader=load_bytes,
                cache_dir=cfg.paths.cache_dir,
                backend=cfg.features.optional_ocr_backend,
                limit=args.limit,
            )
    finally:
        for r in readers.values():
            r.close()

    logger.info("Feature extraction stage finished.")


if __name__ == "__main__":
    main()
