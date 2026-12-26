"""Exam-day inference pipeline with fail-fast preflight, read-only cache isolation, and validation."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from vimemerec.config import ViMemeConfig
from vimemerec.data.dataset import EmbeddingStore
from vimemerec.data.schemas import (
    FUNCTION_LABELS,
    STANCE_LABELS,
    TARGET_LABELS,
)
from vimemerec.features.cache import (
    load_embedding_stores,
    siglip_cache_paths,
    text_cache_paths,
    vl_cache_paths,
)
from vimemerec.features.extract_siglip2 import extract_siglip2_embeddings
from vimemerec.features.extract_text import extract_text_embeddings
from vimemerec.features.extract_vl import extract_vl_embeddings
from vimemerec.inference.test_loader import load_external_meme_catalog, load_test_contexts
from vimemerec.inference.validator import validate_submission_zip
from vimemerec.models.scoring import compute_reply_match_scores, rank_topk_dedup
from vimemerec.training.trainer import score_fold_ensemble, verify_fold_checkpoints
from vimemerec.utils.io import ensure_dir, load_json, save_json
from vimemerec.utils.logging import get_logger

logger = get_logger(__name__)


def predict_submission(
    cfg: ViMemeConfig,
    test_path: str | Path,
    output_zip: Optional[str | Path] = None,
    variant_name: str = "M3_full_system",
    include_media_prefix: Optional[bool] = None,
    save_explanations: bool = True,
    reply_weight: float = 0.85,
) -> Dict[str, Any]:
    """Run Exam-Day embedding extraction (isolated test_cache), verified ensemble, and validation."""
    pdir = Path(cfg.paths.processed_dir)
    vdir = Path(cfg.paths.checkpoints_dir) / variant_name
    sdir = ensure_dir(cfg.paths.submissions_dir)

    # 1. Fail-fast preflight checks BEFORE loading any VLM or extracting test features
    catalog_df = pd.read_parquet(pdir / "catalog.parquet")
    occ_df = pd.read_parquet(pdir / "occurrences_a.parquet")
    base_stores = load_embedding_stores(cfg)

    fold_dirs = sorted(p for p in vdir.glob("fold_*") if (p / "best_model.pt").is_file())
    weights_file = vdir / "calibrated_weights.json"
    weights = load_json(weights_file) if weights_file.exists() else dict(cfg.scoring.default_weights)
    verify_fold_checkpoints(
        fold_dirs=fold_dirs,
        train_pool_df=occ_df,
        stores=base_stores,
        weights=weights,
        expected_vl_dim=cfg.features.vl_mrl_dim,
    )
    logger.info(
        "Preflight passed for %d-fold ensemble (%s) with weights=%s",
        len(fold_dirs),
        variant_name,
        weights,
    )

    # 2. Extract ONLY unseen test hashes into isolated submissions/test_cache (main cache/ stays read-only!)
    test_cache_dir = ensure_dir(sdir / "test_cache")
    test_df, media_items, test_reader = load_test_contexts(test_path)
    ext_catalog = None
    try:
        if len(test_df) == 0:
            raise ValueError(f"Test context input {test_path} contains 0 rows.")

        ext_catalog = load_external_meme_catalog(test_reader)

        if media_items and test_reader is not None:
            def _load_test_bytes(item: Dict[str, Any]) -> bytes:
                return test_reader.read_bytes(str(item["relpath"]))

            extract_vl_embeddings(
                items=media_items,
                byte_loader=_load_test_bytes,
                cache_dir=test_cache_dir,
                model_name=cfg.features.vl_model,
                mrl_dim=cfg.features.vl_mrl_dim,
                max_image_size=cfg.features.vl_max_image_size,
                prompt=cfg.features.vl_context_prompt,
                role_tag="context",
                batch_size=cfg.features.vl_batch_size,
                checkpoint_every=cfg.features.vl_checkpoint_every,
                exclude_keys=set(base_stores.vl_ctx.key_to_idx.keys()),
            )
            extract_siglip2_embeddings(
                items=media_items,
                byte_loader=_load_test_bytes,
                cache_dir=test_cache_dir,
                model_name=cfg.features.siglip_model,
                batch_size=cfg.features.siglip_batch_size,
                checkpoint_every=cfg.features.siglip_checkpoint_every,
                exclude_keys=set(base_stores.siglip.key_to_idx.keys()),
            )

        all_test_texts = test_df["root_text"].tolist() + test_df["parent_text"].tolist()
        if "query_reply_text" in test_df.columns:
            all_test_texts += test_df["query_reply_text"].tolist()
        extract_text_embeddings(
            texts=all_test_texts,
            cache_dir=test_cache_dir,
            model_name=cfg.features.text_model,
            batch_size=cfg.features.text_batch_size,
            exclude_keys=set(base_stores.text.key_to_idx.keys()),
        )
    finally:
        if test_reader is not None:
            test_reader.close()

    # 3. Overlay isolated test embeddings strictly in RAM
    vl_ext_npy, vl_ext_idx = vl_cache_paths(
        test_cache_dir, cfg.features.vl_model, "context", cfg.features.vl_mrl_dim
    )
    sig_ext_npy, sig_ext_idx = siglip_cache_paths(test_cache_dir, cfg.features.siglip_model)
    txt_ext_npy, txt_ext_idx = text_cache_paths(test_cache_dir, cfg.features.text_model)

    eval_stores = base_stores.with_test_overlays(
        vl_ctx_ext=EmbeddingStore(vl_ext_npy, vl_ext_idx, default_dim=base_stores.vl_ctx.dim),
        siglip_ext=EmbeddingStore(sig_ext_npy, sig_ext_idx, default_dim=base_stores.siglip.dim),
        text_ext=EmbeddingStore(txt_ext_npy, txt_ext_idx, default_dim=base_stores.text.dim),
    )

    # 4. Score ensemble & optionally remap filenames to external meme_catalog.csv via SHA-256
    ensemble_scores, ensemble_prag_probs = score_fold_ensemble(
        query_df=test_df,
        train_pool_df=occ_df,
        catalog_df=catalog_df,
        stores=eval_stores,
        fold_dirs=fold_dirs,
        weights=weights,
        cfg=cfg,
    )

    reply_gates = np.zeros(len(test_df), dtype=np.float32)
    if float(reply_weight) != 0.0 and "query_reply_text" in test_df.columns:
        s_reply_boost, reply_gates = compute_reply_match_scores(
            query_df=test_df,
            train_pool_df=occ_df,
            n_memes=len(catalog_df),
            stores=eval_stores,
        )
        ensemble_scores = ensemble_scores + float(reply_weight) * s_reply_boost
        logger.info(
            "Applied BGE-M3 reply_text channel (weight=%.2f): %d/%d rows non-empty, %d active after sim gate",
            float(reply_weight),
            int((test_df["query_reply_text"].astype(str).str.strip() != "").sum()),
            len(test_df),
            int((reply_gates > 0.0).sum()),
        )

    submit_catalog_df = catalog_df.copy()
    allowed_fnames: Optional[set[str]] = None
    if ext_catalog is not None:
        sha_to_official, allowed_fnames = ext_catalog
        new_fnames: List[str] = []
        new_relpaths: List[str] = []
        unmapped_ids: List[int] = []
        mapped_cnt = 0
        kept_cnt = 0
        for _, r in submit_catalog_df.iterrows():
            orig_fn = str(r["meme_filename"]).strip()
            orig_rel = str(r["meme_relpath"])
            sha = str(r["sha256"]).strip().lower()
            if orig_fn in allowed_fnames:
                new_fnames.append(orig_fn)
                new_relpaths.append(orig_rel)
                kept_cnt += 1
            elif sha in sha_to_official:
                mapped_fn = sha_to_official[sha]
                new_fnames.append(mapped_fn)
                new_relpaths.append(f"media/{mapped_fn}")
                mapped_cnt += 1
            else:
                new_fnames.append(orig_fn)
                new_relpaths.append(orig_rel)
                unmapped_ids.append(int(r["meme_id"]))
        submit_catalog_df["meme_filename"] = new_fnames
        submit_catalog_df["meme_relpath"] = new_relpaths
        if unmapped_ids:
            ensemble_scores = ensemble_scores.copy()
            ensemble_scores[:, unmapped_ids] = -1e9
        logger.info(
            "Mapped %d / %d catalog memes to official meme_catalog.csv filenames "
            "(exact=%d, via_sha256=%d, unmapped_masked=%d)",
            kept_cnt + mapped_cnt,
            len(submit_catalog_df),
            kept_cnt,
            mapped_cnt,
            len(unmapped_ids),
        )

    top_k = int(cfg.scoring.top_k)
    use_prefix = (
        cfg.submission.include_media_prefix
        if include_media_prefix is None
        else bool(include_media_prefix)
    )
    top20_ids = rank_topk_dedup(
        ensemble_scores, submit_catalog_df, k=top_k, include_media_prefix=use_prefix
    )

    ordered_cat = submit_catalog_df.sort_values("meme_id").reset_index(drop=True)
    col_key = "meme_relpath" if use_prefix else "meme_filename"
    id_to_name = ordered_cat[col_key].astype(str).tolist()

    sub_rows: List[Dict[str, Any]] = []
    cids = test_df["context_id"].astype(str).tolist()
    for i, cid in enumerate(cids):
        for rank_idx, mid in enumerate(top20_ids[i], start=1):
            sub_rows.append(
                {
                    "context_id": cid,
                    "rank": rank_idx,
                    "meme_filename": id_to_name[int(mid)],
                }
            )
    sub_df = pd.DataFrame(sub_rows)

    if allowed_fnames is not None and not use_prefix:
        unknown = sorted(set(sub_df["meme_filename"].astype(str)) - allowed_fnames)
        if unknown:
            raise ValueError(
                f"Generated submission contains {len(unknown)} filenames not in meme_catalog.csv "
                f"(sample: {unknown[:5]})"
            )

    csv_path = sdir / "submission.csv"
    sub_df.to_csv(csv_path, index=False, lineterminator="\n")

    zip_out = Path(output_zip) if output_zip is not None else (sdir / "submission.zip")
    ensure_dir(zip_out.parent)
    with zipfile.ZipFile(zip_out, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.write(csv_path, arcname="submission.csv")

    val_report = validate_submission_zip(
        zip_path=zip_out,
        expected_context_ids=cids,
        catalog_df=submit_catalog_df,
        include_media_prefix=use_prefix,
        top_k=top_k,
    )
    if ext_catalog is not None:
        val_report["mapped_to_meme_catalog"] = True
    val_report["reply_text_active_contexts"] = int((reply_gates > 0.0).sum())
    logger.info("Submission validated: %s", json.dumps(val_report))

    if save_explanations:
        exp_rows: List[Dict[str, Any]] = []
        for i, row in test_df.iterrows():
            rec: Dict[str, Any] = {
                "context_id": row["context_id"],
                "root_text": row["root_text"],
                "parent_text": row["parent_text"],
                "reply_text": row.get("query_reply_text", ""),
                "reply_gate": round(float(reply_gates[i]), 3),
                "top5_memes": ";".join(id_to_name[int(m)] for m in top20_ids[i, :5]),
            }
            if "target" in ensemble_prag_probs:
                rec["pred_target"] = TARGET_LABELS[int(np.argmax(ensemble_prag_probs["target"][i]))]
                rec["pred_stance"] = STANCE_LABELS[int(np.argmax(ensemble_prag_probs["stance"][i]))]
                rec["pred_function"] = FUNCTION_LABELS[int(np.argmax(ensemble_prag_probs["function"][i]))]
            exp_rows.append(rec)
        pd.DataFrame(exp_rows).to_csv(sdir / "submission_explanations.csv", index=False)

    save_json(val_report, sdir / "validation_report.json")
    return val_report
