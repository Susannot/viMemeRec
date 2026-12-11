"""Hard 7-rule validator for Phase 3 Hidden Recommendation Challenge submission.zip."""

from __future__ import annotations

import io
import zipfile
from pathlib import Path
from typing import Any, Dict, Iterable, Sequence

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
        csv_members = [n for n in zf.namelist() if n.endswith("submission.csv") and not n.endswith("/")]
        if not csv_members:
            raise ValueError(f"Rule 1 failed: submission.csv missing inside {zpath}")
        if "submission.csv" in zf.namelist():
            member_name = "submission.csv"
        else:
            member_name = csv_members[0]
            if member_name != "submission.csv":
                raise ValueError(
                    f"Rule 1 failed: submission.csv must be at root of zip, found {member_name!r}"
                )
        raw_bytes = zf.read(member_name)

    raw_text = raw_bytes.decode("utf-8")
    lines = raw_text.splitlines()
    if not lines:
        raise ValueError("Rule 1 failed: submission.csv is empty")
    if lines[0].strip() != "context_id,rank,meme_filename":
        raise ValueError(
            f"Rule 1 failed: expected header 'context_id,rank,meme_filename', got {lines[0]!r}"
        )

    df = pd.read_csv(io.StringIO(raw_text), dtype={"context_id": str, "meme_filename": str})
    if df.isna().any().any():
        raise ValueError("Rule 1 failed: submission.csv contains NaN/empty cells")

    expected_set = [str(cid) for cid in expected_context_ids]
    if len(set(expected_set)) != len(expected_set):
        raise ValueError("Expected context_ids contains duplicates")

    expected_rows = top_k * len(expected_set)
    if len(df) != expected_rows:
        raise ValueError(
            f"Rule 2 failed: expected {expected_rows} data rows ({top_k} * {len(expected_set)}), got {len(df)}"
        )

    actual_cids = set(df["context_id"].astype(str).tolist())
    if actual_cids != set(expected_set):
        missing = sorted(set(expected_set) - actual_cids)[:5]
        extra = sorted(actual_cids - set(expected_set))[:5]
        raise ValueError(
            f"Rule 3 failed: context_id mismatch (missing sample={missing}, extra sample={extra})"
        )

    col_key = "meme_relpath" if include_media_prefix else "meme_filename"
    valid_map: Dict[str, str] = {}
    for _, r in catalog_df.iterrows():
        valid_map[str(r[col_key])] = str(r["sha256"])

    expected_ranks = list(range(1, top_k + 1))
    for cid, grp in df.groupby("context_id", sort=False):
        ranks = grp["rank"].astype(int).tolist()
        if ranks != expected_ranks:
            raise ValueError(
                f"Rule 4 failed for context_id={cid!r}: expected consecutive ranks 1..{top_k}, got {ranks}"
            )
        fnames = grp["meme_filename"].astype(str).tolist()
        for fn in fnames:
            if fn not in valid_map:
                raise ValueError(
                    f"Rule 5 failed for context_id={cid!r}: invalid meme_filename {fn!r} not in catalog"
                )
        if len(set(fnames)) != top_k:
            raise ValueError(
                f"Rule 6 failed for context_id={cid!r}: duplicate meme_filename within Top-{top_k}"
            )
        shas = [valid_map[fn] for fn in fnames]
        if len(set(shas)) != top_k:
            raise ValueError(
                f"Rule 7 failed for context_id={cid!r}: duplicate image SHA-256 within Top-{top_k}"
            )

    return {
        "status": "PASSED",
        "zip_path": str(zpath),
        "n_contexts": len(expected_set),
        "n_rows": len(df),
        "unique_memes_recommended": int(df["meme_filename"].nunique()),
    }
