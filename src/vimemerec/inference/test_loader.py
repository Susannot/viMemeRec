"""Hardened Exam-Day test context loader supporting zip, dir, jsonl, json, csv, and parquet."""

from __future__ import annotations

import io
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from vimemerec.data.schemas import (
    build_thread_id,
    compute_context_flags,
    extract_text_field,
    merge_text_and_ocr,
)
from vimemerec.utils.io import MediaReader, sha256_bytes
from vimemerec.utils.logging import get_logger

logger = get_logger(__name__)

_MANIFEST_CANDIDATES: Tuple[str, ...] = (
    "contexts.jsonl",
    "test_contexts.jsonl",
    "test.jsonl",
    "contexts.json",
    "test_contexts.json",
    "test.json",
    "contexts.csv",
    "test_contexts.csv",
    "test.csv",
    "contexts.parquet",
    "test_contexts.parquet",
    "test.parquet",
)

_ID_KEYS: Tuple[str, ...] = ("context_id", "query_id", "id", "ctx_id")


def _is_missing_scalar(val: Any) -> bool:
    if val is None:
        return True
    if isinstance(val, float) and math.isnan(val):
        return True
    return False


def _coerce_img_list(val: Any) -> List[str]:
    if _is_missing_scalar(val):
        return []
    if isinstance(val, dict):
        for k in ("path", "relpath", "file", "filename", "image"):
            inner = val.get(k)
            if inner is not None and str(inner).strip():
                return [str(inner).strip()]
        return []
    if isinstance(val, (list, tuple, np.ndarray)):
        out: List[str] = []
        for item in val:
            out.extend(_coerce_img_list(item))
        return out
    if isinstance(val, str):
        s = val.strip()
        if not s:
            return []
        if s.startswith("["):
            try:
                parsed = json.loads(s)
                if isinstance(parsed, list):
                    return _coerce_img_list(parsed)
            except Exception:
                pass
        return [s]
    return []


def _parse_json_payload(data: Any) -> List[Dict[str, Any]]:
    if isinstance(data, list):
        return data
    if isinstance(data, dict):
        for k in ("contexts", "data", "queries", "items"):
            if isinstance(data.get(k), list):
                return data[k]
    raise ValueError("Unsupported JSON structure: expected a list or dict with contexts/data/queries/items.")


def _extract_raw_rows(test_path: Path) -> Tuple[List[Dict[str, Any]], Optional[MediaReader]]:
    """Load test context rows from .zip, directory, .jsonl, .json, .csv, or .parquet."""
    if test_path.is_dir() or test_path.suffix.lower() == ".zip":
        reader = MediaReader(test_path, allow_subdir_unwrap=True)
        cand = reader.find_first_existing(_MANIFEST_CANDIDATES)
        if cand is None:
            all_files = reader.list_files()
            ignored_tokens = ("target", "context_images", "meme_catalog", "sample_submission")
            for ext in (".jsonl", ".json", ".parquet", ".csv"):
                matches = [
                    f for f in all_files
                    if f.lower().endswith(ext) and not any(tok in f.lower() for tok in ignored_tokens)
                ]
                if matches:
                    cand = matches[0]
                    break
        if cand is None:
            reader.close()
            raise FileNotFoundError(f"No test context file (jsonl/json/csv/parquet) found in {test_path}")

        lower_cand = cand.lower()
        if lower_cand.endswith(".jsonl"):
            rows = reader.read_jsonl(cand)
        elif lower_cand.endswith(".json"):
            rows = _parse_json_payload(json.loads(reader.read_text(cand)))
        elif lower_cand.endswith(".csv"):
            rows = pd.read_csv(
                io.StringIO(reader.read_text(cand)), dtype=str, keep_default_na=False
            ).to_dict(orient="records")
        elif lower_cand.endswith(".parquet"):
            rows = pd.read_parquet(io.BytesIO(reader.read_bytes(cand))).to_dict(orient="records")
        else:
            reader.close()
            raise ValueError(f"Unsupported test manifest format inside archive: {cand}")
        return rows, reader

    suffix = test_path.suffix.lower()
    if suffix == ".jsonl":
        rows = [
            json.loads(line)
            for line in test_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    elif suffix == ".json":
        rows = _parse_json_payload(json.loads(test_path.read_text(encoding="utf-8")))
    elif suffix == ".csv":
        rows = pd.read_csv(test_path, dtype=str, keep_default_na=False).to_dict(orient="records")
    elif suffix == ".parquet":
        rows = pd.read_parquet(test_path).to_dict(orient="records")
    else:
        raise ValueError(f"Unsupported test file format: {test_path}")

    # Disable wrapper unwrap so a standalone file beside context_A/ never hijacks sibling folders.
    media_reader = (
        MediaReader(test_path.parent, allow_subdir_unwrap=False)
        if test_path.parent.exists()
        else None
    )
    return rows, media_reader


def _extract_context_id(row: Dict[str, Any], idx: int) -> str:
    for k in _ID_KEYS:
        if k not in row:
            continue
        val = row.get(k)
        if _is_missing_scalar(val):
            continue
        s = str(val).strip()
        if s != "":
            return s
    raise ValueError(
        f"Test row {idx} is missing a valid context identifier (checked keys: {_ID_KEYS})."
    )


def _extract_first_text(sources: Sequence[Dict[str, Any]], keys: Sequence[str]) -> str:
    for src in sources:
        for k in keys:
            if k not in src:
                continue
            txt = extract_text_field(src.get(k))
            if txt:
                return txt
    return ""


def _extract_first_imgs(sources: Sequence[Dict[str, Any]], keys: Sequence[str]) -> List[str]:
    for src in sources:
        for k in keys:
            if k not in src:
                continue
            imgs = _coerce_img_list(src.get(k))
            if imgs:
                return imgs
    return []


def _extract_raw_depth(sources: Sequence[Dict[str, Any]]) -> Any:
    for src in sources:
        if "thread_depth" in src and not _is_missing_scalar(src["thread_depth"]):
            val = src["thread_depth"]
            if str(val).strip() != "":
                return val
        meta = src.get("metadata")
        if isinstance(meta, dict) and "thread_depth" in meta and not _is_missing_scalar(meta["thread_depth"]):
            val = meta["thread_depth"]
            if str(val).strip() != "":
                return val
    return None


def _load_context_images_table(
    reader: Optional[MediaReader],
) -> Tuple[Dict[str, List[str]], Dict[str, List[str]]]:
    """Load optional context_images.csv join table mapping context_id -> root/parent image paths."""
    if reader is None:
        return {}, {}
    img_csv = reader.find_first_existing(["context_images.csv"])
    if img_csv is None:
        return {}, {}

    df = pd.read_csv(
        io.StringIO(reader.read_text(img_csv)), dtype=str, keep_default_na=False
    )
    if df.empty or "context_id" not in df.columns or "image_path" not in df.columns:
        return {}, {}

    root_tmp: Dict[str, List[Tuple[int, str]]] = {}
    parent_tmp: Dict[str, List[Tuple[int, str]]] = {}
    for _, r in df.iterrows():
        cid = str(r.get("context_id", "")).strip()
        path = str(r.get("image_path", "")).strip()
        if not cid or not path:
            continue
        role = str(r.get("role", "root")).strip().lower()
        idx_raw = str(r.get("image_index", "0")).strip()
        try:
            idx_num = int(idx_raw)
        except ValueError:
            idx_num = 0
        if role in ("root", "post"):
            root_tmp.setdefault(cid, []).append((idx_num, path))
        elif role == "parent":
            parent_tmp.setdefault(cid, []).append((idx_num, path))

    root_map = {k: [p for _, p in sorted(v, key=lambda x: (x[0], x[1]))] for k, v in root_tmp.items()}
    parent_map = {k: [p for _, p in sorted(v, key=lambda x: (x[0], x[1]))] for k, v in parent_tmp.items()}
    logger.info(
        "Loaded %s: root images for %d contexts, parent images for %d contexts",
        img_csv,
        len(root_map),
        len(parent_map),
    )
    return root_map, parent_map


def load_external_meme_catalog(
    reader: Optional[MediaReader],
) -> Optional[Tuple[Dict[str, str], set[str]]]:
    """Load optional meme_catalog.csv mapping sha256 -> official submission filename."""
    if reader is None:
        return None
    cat_csv = reader.find_first_existing(["meme_catalog.csv"])
    if cat_csv is None:
        return None

    df = pd.read_csv(
        io.StringIO(reader.read_text(cat_csv)), dtype=str, keep_default_na=False
    )
    if df.empty or "meme_id" not in df.columns or "meme_filename" not in df.columns:
        return None

    allowed_filenames: set[str] = set()
    sha_to_fname: Dict[str, str] = {}
    for _, r in df.iterrows():
        raw_mid = str(r.get("meme_id", "")).strip().lower()
        fname = str(r.get("meme_filename", "")).strip()
        if not raw_mid or not fname:
            continue
        sha = raw_mid[2:] if raw_mid.startswith("m_") else raw_mid
        allowed_filenames.add(fname)
        # Prefer m_* filename format to match sample_submission.csv deterministically
        if sha not in sha_to_fname:
            sha_to_fname[sha] = fname
        elif not sha_to_fname[sha].startswith("m_") and fname.startswith("m_"):
            sha_to_fname[sha] = fname

    logger.info(
        "Loaded %s: %d allowed filenames across %d unique SHA-256 IDs",
        cat_csv,
        len(allowed_filenames),
        len(sha_to_fname),
    )
    return sha_to_fname, allowed_filenames


def load_test_contexts(
    test_path: str | Path,
) -> Tuple[pd.DataFrame, List[Dict[str, Any]], Optional[MediaReader]]:
    """Parse unseen Phase 3 test contexts into standardized query-safe DataFrame + media items."""
    tpath = Path(test_path)
    raw_rows, reader = _extract_raw_rows(tpath)
    logger.info("Loaded %d test context rows from %s", len(raw_rows), tpath)

    root_img_map, parent_img_map = _load_context_images_table(reader)

    sha_to_rel: Dict[str, str] = {}
    media_items: List[Dict[str, Any]] = []

    def _hash_all_imgs(img_list: List[str]) -> List[str]:
        if not img_list or reader is None:
            return []
        shas: List[str] = []
        for rel in img_list:
            if not reader.has_file(rel):
                logger.warning("Test image %r not found under %s; treating as missing", rel, tpath)
                continue
            data = reader.read_bytes(rel)
            digest = sha256_bytes(data)
            if digest not in sha_to_rel:
                sha_to_rel[digest] = rel
                media_items.append({"sha256": digest, "relpath": rel})
            shas.append(digest)
        return shas

    records: List[Dict[str, Any]] = []
    seen_cids: set[str] = set()
    for idx, row in enumerate(raw_rows):
        cid_str = _extract_context_id(row, idx)
        if cid_str in seen_cids:
            if reader is not None:
                reader.close()
            raise ValueError(f"Duplicate context_id detected in test input: {cid_str!r}")
        seen_cids.add(cid_str)

        ctx = row.get("context") if isinstance(row.get("context"), dict) else {}
        sources: Tuple[Dict[str, Any], ...] = (ctx, row) if ctx else (row,)

        root_base = _extract_first_text(sources, ("root", "root_text", "post_text"))
        parent_base = _extract_first_text(sources, ("parent", "parent_text"))
        root_ocr = _extract_first_text(sources, ("root_ocr", "post_ocr"))
        parent_ocr = _extract_first_text(sources, ("parent_ocr",))
        if not root_ocr and not parent_ocr:
            shared_ocr = _extract_first_text(sources, ("ocr_text",))
            if shared_ocr:
                if root_base or not parent_base:
                    root_ocr = shared_ocr
                else:
                    parent_ocr = shared_ocr

        root_txt = merge_text_and_ocr(root_base, root_ocr)
        parent_txt = merge_text_and_ocr(parent_base, parent_ocr)
        reply_txt = _extract_first_text(sources, ("reply_text", "reply"))

        r_imgs = _extract_first_imgs(sources, ("root_images", "root_image", "post_images", "post_image"))
        p_imgs = _extract_first_imgs(sources, ("parent_images", "parent_image"))
        if not r_imgs and cid_str in root_img_map:
            r_imgs = root_img_map[cid_str]
        if not p_imgs and cid_str in parent_img_map:
            p_imgs = parent_img_map[cid_str]

        r_shas = _hash_all_imgs(r_imgs)
        p_shas = _hash_all_imgs(p_imgs)
        raw_depth = _extract_raw_depth(sources)
        flags = compute_context_flags(
            root_txt, r_shas, parent_txt, p_shas, raw_thread_depth=raw_depth
        )
        tid = build_thread_id(
            root_txt,
            r_shas,
            parent_text=parent_txt,
            parent_img_shas=p_shas,
            fallback_id=f"test_{cid_str}",
        )

        records.append(
            {
                "test_idx": idx,
                "context_id": cid_str,
                "thread_id": tid,
                "root_text": root_txt,
                "root_img_sha": r_shas[0] if r_shas else "",
                "root_img_shas": r_shas,
                "parent_text": parent_txt,
                "parent_img_sha": p_shas[0] if p_shas else "",
                "parent_img_shas": p_shas,
                "query_reply_text": reply_txt,
                **flags,
            }
        )

    test_df = pd.DataFrame(records)
    return test_df, media_items, reader
