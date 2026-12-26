#!/usr/bin/env python3
"""Step 6: Exam-Day inference on 100 unseen test contexts -> validated submission.zip."""

from __future__ import annotations

import argparse
import json
import zipfile
from pathlib import Path

from vimemerec.config import load_config
from vimemerec.inference.predict import predict_submission
from vimemerec.utils.io import MediaReader, ensure_dir


def _build_dry_run_test_zip(context_b_path: str | Path, out_zip: Path, limit: int = 100) -> Path:
    """Create an anonymized .zip from context_B (strips labels/reply/meme) to rehearse Exam Day."""
    ensure_dir(out_zip.parent)
    cleaned = []
    media_rels = set()

    with MediaReader(context_b_path) as reader:
        cfile = reader.find_first_existing(["contexts.jsonl"])
        if cfile is None:
            raise FileNotFoundError(f"contexts.jsonl not found in {context_b_path}")
        rows = reader.read_jsonl(cfile)[:limit]

        for r in rows:
            ctx = r.get("context", {})
            r_imgs = list(ctx.get("root_images") or [])
            p_imgs = list(ctx.get("parent_images") or [])
            media_rels.update(r_imgs)
            media_rels.update(p_imgs)
            ctx_payload = {
                "root": ctx.get("root", ""),
                "root_images": r_imgs,
                "parent": ctx.get("parent", ""),
                "parent_images": p_imgs,
            }
            for opt_key in ("root_ocr", "parent_ocr", "thread_depth"):
                if opt_key in ctx and ctx[opt_key] is not None:
                    ctx_payload[opt_key] = ctx[opt_key]
            item_payload = {
                "context_id": r["query_id"],
                "context": ctx_payload,
            }
            if "thread_depth" in r and r["thread_depth"] is not None:
                item_payload["thread_depth"] = r["thread_depth"]
            cleaned.append(item_payload)

        with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            jsonl_str = "\n".join(json.dumps(x, ensure_ascii=False) for x in cleaned) + "\n"
            zf.writestr("contexts.jsonl", jsonl_str.encode("utf-8"))
            for rel in sorted(media_rels):
                if reader.has_file(rel):
                    zf.writestr(rel, reader.read_bytes(rel))

    return out_zip


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Exam-Day inference and validate submission.zip.")
    parser.add_argument("--config", default="configs/default.yaml", help="Path to YAML config.")
    parser.add_argument(
        "--test-path",
        default=None,
        help="Path to hidden test .zip, dir, or .jsonl/.json/.csv/.parquet.",
    )
    parser.add_argument("--output-zip", default=None, help="Output path for submission.zip.")
    parser.add_argument("--variant-name", default="M3_full_system", help="Model variant directory.")
    parser.add_argument(
        "--include-media-prefix",
        action="store_true",
        help="Include 'media/' prefix in meme_filename (default: basename only).",
    )
    parser.add_argument(
        "--dry-run-from-b",
        action="store_true",
        help="Rehearse Exam Day using 100 anonymized queries from context_B (strips reply/labels/meme).",
    )
    parser.add_argument(
        "--reply-weight",
        type=float,
        default=0.85,
        help="Weight for gated BGE-M3 reply_text matching channel when present in test data (0 disables).",
    )
    parser.add_argument("--override", nargs="*", default=[], help="Dotted key=value overrides.")
    args = parser.parse_args()

    cfg = load_config(args.config, overrides=args.override)

    test_path = args.test_path
    if args.dry_run_from_b:
        if not cfg.paths.context_b_path:
            raise ValueError("context_b_path is required for --dry-run-from-b")
        dry_file = Path(cfg.paths.submissions_dir) / "dry_run_100_contexts.zip"
        test_path = str(_build_dry_run_test_zip(cfg.paths.context_b_path, dry_file, limit=100))
    elif not test_path:
        raise ValueError("Please provide --test-path or pass --dry-run-from-b.")

    include_prefix = True if args.include_media_prefix else None
    predict_submission(
        cfg=cfg,
        test_path=test_path,
        output_zip=args.output_zip,
        variant_name=args.variant_name,
        include_media_prefix=include_prefix,
        save_explanations=True,
        reply_weight=args.reply_weight,
    )


if __name__ == "__main__":
    main()
