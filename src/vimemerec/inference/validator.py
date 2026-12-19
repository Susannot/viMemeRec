"""Hard 7-rule validator for Phase 3 Hidden Recommendation Challenge submission.zip."""

from __future__ import annotations

import io
import zipfile
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Sequence

import pandas as pd


def validate_submission_zip(
    zip_path: str | Path,
    expected_context_ids: Sequence[str],
    catalog_df: pd.DataFrame,
    include_media_prefix: bool = False,
    top_k: int = 20,
) -> Dict[str, Any]:
    """Enforce all 7 Phase 3 submission requirements from Detail_Final_KHDL.pdf Sections 5.3 & 5.4."""
    zpath = Path(zip_path)
    if not zpath.exists():
        raise FileNotFoundError(f"Submission zip not found: {zpath}")

    with zipfile.ZipFile(zpath, "r") as zf:
        file_members = [n for n in zf.namelist() if not n.endswith("/")]
        if file_members != ["submission.csv"]:
            raise ValueError(
                f"Rule 1 failed: zip must contain only root 'submission.csv', found {file_members!r}"
            )
        raw_bytes = zf.read("submission.csv")

    raw_text = raw_bytes.decode("utf-8")
    lines = raw_text.splitlines()
    if not lines:
        raise ValueError("Rule 1 failed: submission.csv is empty")
    if lines[0].strip() != "context_id,rank,meme_filename":
        raise ValueError(
            f"Rule 1 failed: expected header 'context_id,rank,meme_filename', got {lines[0]!r}"
        )

    df = pd.read_csv(io.StringIO(raw_text), dtype=str, keep_default_na=False)
    if list(df.columns) != ["context_id", "rank", "meme_filename"]:
        raise ValueError(
            f"Rule 1 failed: unexpected columns {list(df.columns)!r}"
        )
    for col in ("context_id", "rank", "meme_filename"):
        if (df[col].str.strip() == "").any():
            raise ValueError(f"Rule 1 failed: submission.csv contains empty/blank cells in '{col}'")

    expected_list = [str(cid) for cid in expected_context_ids]
    if len(expected_list) == 0:
        raise ValueError("Expected context_ids must not be empty")
    if len(set(expected_list)) != len(expected_list):
        raise ValueError("Expected context_ids contains duplicates")

    expected_rows = top_k * len(expected_list)
    if len(df) != expected_rows:
        raise ValueError(
            f"Rule 2 failed: expected {expected_rows} data rows ({top_k} * {len(expected_list)}), got {len(df)}"
        )

    actual_cids = set(df["context_id"].tolist())
    expected_set = set(expected_list)
    if actual_cids != expected_set:
        missing = sorted(expected_set - actual_cids)[:5]
        extra = sorted(actual_cids - expected_set)[:5]
        raise ValueError(
            f"Rule 3 failed: context_id mismatch (missing sample={missing}, extra sample={extra})"
        )

    col_key = "meme_relpath" if include_media_prefix else "meme_filename"
    valid_map: Dict[str, set[str]] = defaultdict(set)
    for _, r in catalog_df.iterrows():
        valid_map[str(r[col_key])].add(str(r["sha256"]))

    expected_rank_strs: List[str] = [str(r) for r in range(1, top_k + 1)]
    seen_blocks: set[str] = set()
    for block_idx in range(len(expected_list)):
        start = block_idx * top_k
        block = df.iloc[start : start + top_k]
        block_cids = block["context_id"].tolist()
        cid = block_cids[0]
        if any(c != cid for c in block_cids):
            raise ValueError(
                f"Rule 3 failed: rows {start}..{start + top_k - 1} are not a contiguous block for a single context_id"
            )
        if cid in seen_blocks:
            raise ValueError(f"Rule 3 failed: fragmented duplicate block for context_id={cid!r}")
        seen_blocks.add(cid)

        rank_strs = block["rank"].tolist()
        if rank_strs != expected_rank_strs:
            raise ValueError(
                f"Rule 4 failed for context_id={cid!r}: expected exact ranks {expected_rank_strs}, got {rank_strs}"
            )
        fnames = block["meme_filename"].tolist()
        for fn in fnames:
            if fn not in valid_map:
                raise ValueError(
                    f"Rule 5 failed for context_id={cid!r}: invalid meme_filename {fn!r} not in catalog"
                )
            if len(valid_map[fn]) != 1:
                raise ValueError(
                    f"Rule 5 failed for context_id={cid!r}: ambiguous meme_filename {fn!r} maps to multiple SHA-256 hashes"
                )
        if len(set(fnames)) != top_k:
            raise ValueError(
                f"Rule 6 failed for context_id={cid!r}: duplicate meme_filename within Top-{top_k}"
            )
        shas = [next(iter(valid_map[fn])) for fn in fnames]
        if len(set(shas)) != top_k:
            raise ValueError(
                f"Rule 7 failed for context_id={cid!r}: duplicate image SHA-256 within Top-{top_k}"
            )

    return {
        "status": "PASSED",
        "zip_path": str(zpath),
        "n_contexts": len(expected_list),
        "n_rows": len(df),
        "unique_memes_recommended": int(df["meme_filename"].nunique()),
    }
