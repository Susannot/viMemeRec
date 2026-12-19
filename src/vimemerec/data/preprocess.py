"""Dataset preprocessing: hashing, deduplication, soft label aggregation, and meme catalog."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from vimemerec.data.schemas import (
    CTX_REQ_LABELS,
    CTX_REQ_TO_IDX,
    FUNCTION_LABELS,
    FUNCTION_TO_IDX,
    STANCE_LABELS,
    STANCE_TO_IDX,
    TARGET_LABELS,
    TARGET_TO_IDX,
    build_thread_id,
    compute_context_flags,
    extract_text_field,
    merge_text_and_ocr,
    normalize_ext,
)
from vimemerec.features.image_utils import inspect_image_bytes
from vimemerec.utils.io import MediaReader, ensure_dir, save_json, sha256_bytes, sha256_text
from vimemerec.utils.logging import get_logger

logger = get_logger(__name__)


def _soft_dist(
    counts: List[Tuple[int, float]],
    n_classes: int,
    fallback_idx: int,
) -> List[float]:
    arr = np.zeros(n_classes, dtype=np.float32)
    for idx, w in counts:
        if 0 <= idx < n_classes:
            arr[idx] += float(w)
    total = float(arr.sum())
    if total <= 0.0:
        arr[fallback_idx] = 1.0
    else:
        arr /= total
    return arr.tolist()


def _parse_confidence(raw: Any) -> float:
    try:
        val = float(raw)
        return max(1.0, min(3.0, val))
    except (TypeError, ValueError):
        return 1.0


def _build_context_key(
    root_text: str,
    root_img_shas: Sequence[str],
    parent_text: str,
    parent_img_shas: Sequence[str],
) -> str:
    payload = json.dumps(
        [root_text, list(root_img_shas), parent_text, list(parent_img_shas)],
        ensure_ascii=False,
    )
    return sha256_text(payload)


def _extract_raw_thread_depth(row: Dict[str, Any], ctx: Dict[str, Any]) -> Any:
    for src in (ctx, row):
        if "thread_depth" in src and src["thread_depth"] is not None:
            return src["thread_depth"]
    meta = row.get("metadata") if isinstance(row.get("metadata"), dict) else ctx.get("metadata")
    if isinstance(meta, dict) and meta.get("thread_depth") is not None:
        return meta.get("thread_depth")
    return None


def _extract_context_texts(ctx: Dict[str, Any]) -> Tuple[str, str]:
    root_txt = extract_text_field(ctx.get("root"))
    parent_txt = extract_text_field(ctx.get("parent"))
    root_ocr = extract_text_field(ctx.get("root_ocr"))
    parent_ocr = extract_text_field(ctx.get("parent_ocr"))
    return merge_text_and_ocr(root_txt, root_ocr), merge_text_and_ocr(parent_txt, parent_ocr)


def _hash_media_for_reader(
    reader: MediaReader,
    relpaths: List[str],
    source_name: str,
) -> Tuple[Dict[str, str], Dict[str, Dict[str, Any]]]:
    rel_to_sha: Dict[str, str] = {}
    sha_to_meta: Dict[str, Dict[str, Any]] = {}
    for rel in sorted(set(relpaths)):
        if not rel:
            continue
        data = reader.read_bytes(rel)
        digest = sha256_bytes(data)
        rel_to_sha[rel] = digest
        if digest not in sha_to_meta:
            ext = Path(rel).suffix or ".jpg"
            meta = inspect_image_bytes(data, ext)
            meta["sha256"] = digest
            meta["relpath"] = rel
            meta["source"] = source_name
            sha_to_meta[digest] = meta
    return rel_to_sha, sha_to_meta


def preprocess_dataset(
    context_a_path: str | Path,
    context_b_path: Optional[str | Path],
    output_dir: str | Path,
) -> Dict[str, Any]:
    """Preprocess context_A (and optional context_B) into deduplicated Parquet tables."""
    out_dir = ensure_dir(output_dir)
    logger.info("Loading context_A from %s", context_a_path)

    with MediaReader(context_a_path) as reader_a:
        jsonl_a = reader_a.find_first_existing(["contexts.jsonl"])
        if jsonl_a is None:
            raise FileNotFoundError(f"contexts.jsonl not found in {context_a_path}")
        rows_a = reader_a.read_jsonl(jsonl_a)
        logger.info("Read %d raw rows from context_A", len(rows_a))

        all_rels_a: List[str] = []
        ctx_image_shas: set[str] = set()
        meme_image_shas: set[str] = set()

        for r in rows_a:
            ctx = r.get("context", {})
            all_rels_a.extend(ctx.get("root_images") or [])
            all_rels_a.extend(ctx.get("parent_images") or [])
            all_rels_a.append(r["meme"])

        rel_to_sha_a, sha_to_meta_a = _hash_media_for_reader(reader_a, all_rels_a, "context_a")
        logger.info("Hashed %d unique media files in context_A", len(sha_to_meta_a))

        # Collect meme catalog entries and track roles
        meme_sha_to_rel: Dict[str, str] = {}
        for r in rows_a:
            ctx = r.get("context", {})
            for p in ctx.get("root_images") or []:
                ctx_image_shas.add(rel_to_sha_a[p])
            for p in ctx.get("parent_images") or []:
                ctx_image_shas.add(rel_to_sha_a[p])
            m_rel = r["meme"]
            m_sha = rel_to_sha_a[m_rel]
            meme_image_shas.add(m_sha)
            # Keep deterministic lexicographically smallest relpath if duplicates existed
            if m_sha not in meme_sha_to_rel or m_rel < meme_sha_to_rel[m_sha]:
                meme_sha_to_rel[m_sha] = m_rel

        # Build deterministic catalog sorted by sha256
        catalog_records: List[Dict[str, Any]] = []
        meme_sha_to_id: Dict[str, int] = {}
        for meme_id, m_sha in enumerate(sorted(meme_sha_to_rel.keys())):
            m_rel = meme_sha_to_rel[m_sha]
            meta = sha_to_meta_a[m_sha]
            meme_sha_to_id[m_sha] = meme_id
            catalog_records.append(
                {
                    "meme_id": meme_id,
                    "meme_relpath": m_rel,
                    "meme_filename": Path(m_rel).name,
                    "sha256": m_sha,
                    "width": meta["width"],
                    "height": meta["height"],
                    "aspect_ratio": meta["aspect_ratio"],
                    "ext": normalize_ext(meta["ext"]),
                    "is_gif": bool(meta["is_gif"]),
                    "is_sprite_like": bool(meta["is_sprite_like"]),
                }
            )
        catalog_df = pd.DataFrame(catalog_records)
        assert catalog_df["sha256"].is_unique, "Catalog must not contain duplicate SHA-256 hashes!"
        catalog_df.to_parquet(out_dir / "catalog.parquet", index=False)
        logger.info("Saved catalog.parquet with %d unique memes", len(catalog_df))

        # Deduplicate occurrences in context_A preserving full multi-image SHA tuples
        GroupKey = Tuple[str, Tuple[str, ...], str, Tuple[str, ...], str, str]
        grouped: Dict[GroupKey, List[Dict[str, Any]]] = defaultdict(list)
        for r in rows_a:
            ctx = r.get("context", {})
            root_txt, parent_txt = _extract_context_texts(ctx)
            reply_txt = extract_text_field(ctx.get("reply"))
            # Optional meme OCR (Table 11) is strictly kept on reply/meme training side, NEVER query input
            meme_ocr = extract_text_field(r.get("ocr_text"))
            reply_full = merge_text_and_ocr(reply_txt, meme_ocr)
            root_shas = tuple(rel_to_sha_a[p] for p in (ctx.get("root_images") or []) if p)
            parent_shas = tuple(rel_to_sha_a[p] for p in (ctx.get("parent_images") or []) if p)
            meme_sha = rel_to_sha_a[r["meme"]]
            key = (root_txt, root_shas, parent_txt, parent_shas, reply_full, meme_sha)
            grouped[key].append(r)

        occ_records: List[Dict[str, Any]] = []
        empty_all_context_count = 0
        for occ_idx, (key, items) in enumerate(sorted(grouped.items(), key=lambda kv: kv[0])):
            root_txt, root_shas, parent_txt, parent_shas, reply_txt, meme_sha = key
            meme_id = meme_sha_to_id[meme_sha]
            ctx_key = _build_context_key(root_txt, root_shas, parent_txt, parent_shas)

            t_counts: List[Tuple[int, float]] = []
            s_counts: List[Tuple[int, float]] = []
            f_counts: List[Tuple[int, float]] = []
            c_counts: List[Tuple[int, float]] = []
            confs: List[float] = []
            a_ids: List[str] = []
            raw_depth: Any = None

            for item in items:
                a_ids.append(str(item.get("a_id", "")))
                if raw_depth is None:
                    raw_depth = _extract_raw_thread_depth(item, item.get("context", {}))
                lbl = item.get("labels", {})
                conf = _parse_confidence(lbl.get("confidence", 2))
                confs.append(conf)
                t_counts.append((TARGET_TO_IDX.get(lbl.get("target", "unclear"), TARGET_TO_IDX["unclear"]), conf))
                s_counts.append((STANCE_TO_IDX.get(lbl.get("stance", "unclear"), STANCE_TO_IDX["unclear"]), conf))
                f_counts.append((FUNCTION_TO_IDX.get(lbl.get("function", "unclear"), FUNCTION_TO_IDX["unclear"]), conf))
                creq = str(lbl.get("context_requirement", "") or "").strip()
                if creq in CTX_REQ_TO_IDX:
                    c_counts.append((CTX_REQ_TO_IDX[creq], conf))

            flags = compute_context_flags(
                root_txt, root_shas, parent_txt, parent_shas, raw_thread_depth=raw_depth
            )
            if (
                not flags["has_root_text"]
                and not flags["has_root_img"]
                and not flags["has_parent_text"]
                and not flags["has_parent_img"]
            ):
                empty_all_context_count += 1

            occ_records.append(
                {
                    "occ_id": occ_idx,
                    "a_id": a_ids[0],
                    "all_a_ids": a_ids,
                    "n_annotations": len(items),
                    "thread_id": build_thread_id(
                        root_txt,
                        root_shas,
                        parent_text=parent_txt,
                        parent_img_shas=parent_shas,
                        fallback_id=f"occ_{occ_idx}",
                    ),
                    "context_key": ctx_key,
                    "root_text": root_txt,
                    "root_img_sha": root_shas[0] if root_shas else "",
                    "root_img_shas": list(root_shas),
                    "parent_text": parent_txt,
                    "parent_img_sha": parent_shas[0] if parent_shas else "",
                    "parent_img_shas": list(parent_shas),
                    "reply_text": reply_txt,
                    "meme_id": meme_id,
                    "meme_sha": meme_sha,
                    **flags,
                    "target_probs": _soft_dist(t_counts, len(TARGET_LABELS), TARGET_TO_IDX["unclear"]),
                    "stance_probs": _soft_dist(s_counts, len(STANCE_LABELS), STANCE_TO_IDX["unclear"]),
                    "function_probs": _soft_dist(f_counts, len(FUNCTION_LABELS), FUNCTION_TO_IDX["unclear"]),
                    "ctx_req_probs": _soft_dist(c_counts, len(CTX_REQ_LABELS), CTX_REQ_TO_IDX["unclear"]),
                    "has_ctx_req_label": len(c_counts) > 0,
                    "mean_confidence": float(np.mean(confs)),
                    "sample_weight": float(np.clip(np.mean(confs) / 2.0, 0.5, 1.5)),
                }
            )

        if empty_all_context_count > 0:
            logger.info(
                "Retained %d occurrences with all 4 context modalities empty (assigned isolated singleton thread_ids).",
                empty_all_context_count,
            )

        occ_df = pd.DataFrame(occ_records)
        occ_df.to_parquet(out_dir / "occurrences_a.parquet", index=False)
        logger.info(
            "Saved occurrences_a.parquet: %d unique occurrences across %d unique threads",
            len(occ_df),
            occ_df["thread_id"].nunique(),
        )

    # Process optional context_B
    media_manifest_map: Dict[str, Dict[str, Any]] = {}
    for sha, meta in sha_to_meta_a.items():
        media_manifest_map[sha] = {
            "sha256": sha,
            "source": "context_a",
            "relpath": meta["relpath"],
            "ext": meta["ext"],
            "width": meta["width"],
            "height": meta["height"],
            "is_context_image": sha in ctx_image_shas,
            "is_meme_image": sha in meme_image_shas,
        }

    queries_b_count = 0
    if context_b_path is not None and Path(context_b_path).exists():
        logger.info("Loading context_B from %s", context_b_path)
        with MediaReader(context_b_path) as reader_b:
            jsonl_b = reader_b.find_first_existing(["contexts.jsonl"])
            if jsonl_b is None:
                raise FileNotFoundError(f"contexts.jsonl not found in {context_b_path}")
            rows_b = reader_b.read_jsonl(jsonl_b)

            all_rels_b: List[str] = []
            for r in rows_b:
                ctx = r.get("context", {})
                all_rels_b.extend(ctx.get("root_images") or [])
                all_rels_b.extend(ctx.get("parent_images") or [])
                if r.get("meme"):
                    all_rels_b.append(r["meme"])

            rel_to_sha_b, sha_to_meta_b = _hash_media_for_reader(reader_b, all_rels_b, "context_b")
            for r in rows_b:
                ctx = r.get("context", {})
                for p in (ctx.get("root_images") or []) + (ctx.get("parent_images") or []):
                    s = rel_to_sha_b[p]
                    if s in media_manifest_map:
                        media_manifest_map[s]["is_context_image"] = True
                    else:
                        m = sha_to_meta_b[s]
                        media_manifest_map[s] = {
                            "sha256": s,
                            "source": "context_b",
                            "relpath": m["relpath"],
                            "ext": m["ext"],
                            "width": m["width"],
                            "height": m["height"],
                            "is_context_image": True,
                            "is_meme_image": False,
                        }

            b_records: List[Dict[str, Any]] = []
            for idx, r in enumerate(rows_b):
                ctx = r.get("context", {})
                qid = str(r["query_id"])
                root_txt, parent_txt = _extract_context_texts(ctx)
                root_shas = [rel_to_sha_b[p] for p in (ctx.get("root_images") or []) if p]
                parent_shas = [rel_to_sha_b[p] for p in (ctx.get("parent_images") or []) if p]
                meme_sha = rel_to_sha_b[r["meme"]] if r.get("meme") else ""
                meme_id = meme_sha_to_id.get(meme_sha, -1)
                lbl = r.get("labels", {})
                raw_depth = _extract_raw_thread_depth(r, ctx)
                flags = compute_context_flags(
                    root_txt, root_shas, parent_txt, parent_shas, raw_thread_depth=raw_depth
                )

                b_records.append(
                    {
                        "b_idx": idx,
                        "query_id": qid,
                        "thread_id": build_thread_id(
                            root_txt,
                            root_shas,
                            parent_text=parent_txt,
                            parent_img_shas=parent_shas,
                            fallback_id=f"b_{qid}",
                        ),
                        "context_key": _build_context_key(root_txt, root_shas, parent_txt, parent_shas),
                        "root_text": root_txt,
                        "root_img_sha": root_shas[0] if root_shas else "",
                        "root_img_shas": root_shas,
                        "parent_text": parent_txt,
                        "parent_img_sha": parent_shas[0] if parent_shas else "",
                        "parent_img_shas": parent_shas,
                        "gt_meme_id": meme_id,
                        "gt_meme_sha": meme_sha,
                        "gt_meme_filename": Path(r["meme"]).name if r.get("meme") else "",
                        **flags,
                        # Stored for post-hoc evaluation & error analysis ONLY (never query input!)
                        "gt_target": str(lbl.get("target", "unclear")),
                        "gt_stance": str(lbl.get("stance", "unclear")),
                        "gt_function": str(lbl.get("function", "unclear")),
                        "gt_context_requirement": str(lbl.get("context_requirement", "")),
                    }
                )
            b_df = pd.DataFrame(b_records)
            b_df.to_parquet(out_dir / "queries_b.parquet", index=False)
            queries_b_count = len(b_df)
            logger.info("Saved queries_b.parquet with %d queries", queries_b_count)

    manifest_df = pd.DataFrame(sorted(media_manifest_map.values(), key=lambda x: x["sha256"]))
    manifest_df.to_parquet(out_dir / "media_manifest.parquet", index=False)

    summary = {
        "raw_rows_a": len(rows_a),
        "unique_occurrences_a": len(occ_df),
        "unique_threads_a": int(occ_df["thread_id"].nunique()),
        "unique_contexts_a": int(occ_df["context_key"].nunique()),
        "unique_memes": len(catalog_df),
        "unique_media_total": len(manifest_df),
        "unique_context_images": int(manifest_df["is_context_image"].sum()),
        "unique_meme_images": int(manifest_df["is_meme_image"].sum()),
        "queries_b": queries_b_count,
        "empty_text_rate_a": float(
            ((~occ_df["has_root_text"]) & (~occ_df["has_parent_text"])).mean()
        ),
        "empty_all_context_count_a": int(empty_all_context_count),
    }
    save_json(summary, out_dir / "preprocess_summary.json")
    logger.info("Preprocess summary: %s", json.dumps(summary, ensure_ascii=False))
    return summary
