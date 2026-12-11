"""Exam-day 100-context inference pipeline, 5-fold ensemble, and submission packaging."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from vimemerec.config import ViMemeConfig
from vimemerec.data.dataset import (
    EmbeddingStore,
    ViMemeDataset,
    build_catalog_tensors,
    collate_vimeme_batch,
)
from vimemerec.data.schemas import (
    FUNCTION_LABELS,
    STANCE_LABELS,
    TARGET_LABELS,
    normalize_text,
)
from vimemerec.data.splits import load_meme_profiles
from vimemerec.features.extract_siglip2 import extract_siglip2_embeddings, siglip_cache_paths
from vimemerec.features.extract_text import extract_text_embeddings, text_cache_paths
from vimemerec.features.extract_vl import _vl_cache_paths, extract_vl_embeddings
from vimemerec.features.image_utils import select_torch_dtype_and_device
from vimemerec.inference.validator import validate_submission_zip
from vimemerec.models.dual_encoder import PragmaticDualEncoder
from vimemerec.models.scoring import (
    compute_c2c_scores,
    compute_frozen_context_vectors,
    compute_pragmatic_scores,
    compute_zeroshot_vl_scores,
    fuse_scores,
    rank_topk_dedup,
)
from vimemerec.utils.io import MediaReader, ensure_dir, load_json, save_json, sha256_bytes
from vimemerec.utils.logging import get_logger

logger = get_logger(__name__)


def _coerce_img_list(val: Any) -> List[str]:
    if val is None:
        return []
    if isinstance(val, float) and np.isnan(val):
        return []
    if isinstance(val, list):
        return [str(x).strip() for x in val if x is not None and str(x).strip()]
    if isinstance(val, str):
        s = val.strip()
        if not s:
            return []
        if s.startswith("["):
            try:
                parsed = json.loads(s)
                if isinstance(parsed, list):
                    return [str(x).strip() for x in parsed if str(x).strip()]
            except Exception:
                pass
        return [s]
    return []


def _extract_raw_rows(test_path: Path) -> Tuple[List[Dict[str, Any]], Optional[MediaReader]]:
    """Load test context rows from .zip, directory, .jsonl, .json, or .csv."""
    if test_path.is_dir() or test_path.suffix.lower() == ".zip":
        reader = MediaReader(test_path)
        cand = reader.find_first_existing(
            [
                "contexts.jsonl",
                "test_contexts.jsonl",
                "test.jsonl",
                "contexts.json",
                "test_contexts.json",
                "test.json",
                "contexts.csv",
                "test.csv",
            ]
        )
        if cand is None:
            # Fallback to any single jsonl/json file inside
            all_files = reader.list_files()
            jsonls = [f for f in all_files if f.endswith(".jsonl") and "target" not in f.lower()]
            jsons = [f for f in all_files if f.endswith(".json") and "target" not in f.lower()]
            cand = jsonls[0] if jsonls else (jsons[0] if jsons else None)
        if cand is None:
            reader.close()
            raise FileNotFoundError(f"No contexts.jsonl/json/csv found in {test_path}")

        if cand.endswith(".jsonl"):
            rows = reader.read_jsonl(cand)
        elif cand.endswith(".json"):
            data = json.loads(reader.read_text(cand))
            rows = data if isinstance(data, list) else data.get("contexts", data.get("data", []))
        else:
            import io

            rows = pd.read_csv(io.StringIO(reader.read_text(cand))).to_dict(orient="records")
        return rows, reader

    # Standalone file (.jsonl, .json, .csv)
    if test_path.suffix.lower() == ".jsonl":
        rows = [json.loads(l) for l in test_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    elif test_path.suffix.lower() == ".json":
        data = json.loads(test_path.read_text(encoding="utf-8"))
        rows = data if isinstance(data, list) else data.get("contexts", data.get("data", []))
    elif test_path.suffix.lower() == ".csv":
        rows = pd.read_csv(test_path).to_dict(orient="records")
    else:
        raise ValueError(f"Unsupported test file format: {test_path}")

    media_reader = MediaReader(test_path.parent) if test_path.parent.exists() else None
    return rows, media_reader


def load_test_contexts(test_path: str | Path) -> Tuple[pd.DataFrame, List[Dict[str, Any]], Optional[MediaReader]]:
    """Parse unseen Phase 3 test contexts into standardized query-safe DataFrame + media items."""
    tpath = Path(test_path)
    raw_rows, reader = _extract_raw_rows(tpath)
    logger.info("Loaded %d test context rows from %s", len(raw_rows), tpath)

    sha_to_rel: Dict[str, str] = {}
    media_items: List[Dict[str, Any]] = []

    def _hash_first_img(img_list: List[str]) -> str:
        if not img_list or reader is None:
            return ""
        rel = img_list[0]
        if not reader.has_file(rel):
            logger.warning("Test image %r not found under %s; treating as missing", rel, tpath)
            return ""
        data = reader.read_bytes(rel)
        digest = sha256_bytes(data)
        if digest not in sha_to_rel:
            sha_to_rel[digest] = rel
            media_items.append({"sha256": digest, "relpath": rel})
        return digest

    records: List[Dict[str, Any]] = []
    for idx, row in enumerate(raw_rows):
        cid = row.get("context_id") or row.get("query_id") or row.get("id") or row.get("ctx_id")
        if cid is None or (isinstance(cid, float) and np.isnan(cid)):
            cid = f"CTX_{idx+1:03d}"
        cid_str = str(cid).strip()

        ctx = row.get("context") if isinstance(row.get("context"), dict) else row
        root_raw = ctx.get("root", ctx.get("root_text", ctx.get("post_text", "")))
        parent_raw = ctx.get("parent", ctx.get("parent_text", ""))
        if isinstance(root_raw, float) and np.isnan(root_raw):
            root_raw = ""
        if isinstance(parent_raw, float) and np.isnan(parent_raw):
            parent_raw = ""
        root_txt = normalize_text(root_raw)
        parent_txt = normalize_text(parent_raw)

        r_imgs = _coerce_img_list(ctx.get("root_images", ctx.get("root_image", ctx.get("post_image"))))
        p_imgs = _coerce_img_list(ctx.get("parent_images", ctx.get("parent_image")))

        r_sha = _hash_first_img(r_imgs)
        p_sha = _hash_first_img(p_imgs)
        tid = f"img:{r_sha}" if r_sha else f"txt:{hash(root_txt)}"

        records.append(
            {
                "test_idx": idx,
                "context_id": cid_str,
                "thread_id": tid,
                "root_text": root_txt,
                "root_img_sha": r_sha,
                "parent_text": parent_txt,
                "parent_img_sha": p_sha,
                "has_root_text": len(root_txt) > 0,
                "has_root_img": len(r_sha) > 0,
                "has_parent_text": len(parent_txt) > 0,
                "has_parent_img": len(p_sha) > 0,
                "is_reply_to_root": (root_txt == parent_txt) and (r_sha == p_sha),
                "root_len": len(root_txt),
                "parent_len": len(parent_txt),
            }
        )

    test_df = pd.DataFrame(records)
    return test_df, media_items, reader


def predict_submission(
    cfg: ViMemeConfig,
    test_path: str | Path,
    output_zip: Optional[str | Path] = None,
    variant_name: str = "M3_full_system",
    include_media_prefix: Optional[bool] = None,
    save_explanations: bool = True,
) -> Dict[str, Any]:
    """Run Exam-Day embedding extraction (test contexts only), 5-fold ensemble, and validation."""
    pdir = Path(cfg.paths.processed_dir)
    cdir = Path(cfg.paths.cache_dir)
    vdir = Path(cfg.paths.checkpoints_dir) / variant_name
    sdir = ensure_dir(cfg.paths.submissions_dir)

    catalog_df = pd.read_parquet(pdir / "catalog.parquet")
    occ_df = pd.read_parquet(pdir / "occurrences_a.parquet")

    test_df, media_items, test_reader = load_test_contexts(test_path)
    try:
        # 1. Extract & cache embeddings ONLY for new unseen test context images & texts
        if media_items and test_reader is not None:
            def _load_test_bytes(item: Dict[str, Any]) -> bytes:
                return test_reader.read_bytes(str(item["relpath"]))

            extract_vl_embeddings(
                items=media_items,
                byte_loader=_load_test_bytes,
                cache_dir=cdir,
                model_name=cfg.features.vl_model,
                mrl_dim=cfg.features.vl_mrl_dim,
                max_image_size=cfg.features.vl_max_image_size,
                prompt=cfg.features.vl_context_prompt,
                role_tag="context",
                batch_size=cfg.features.vl_batch_size,
                checkpoint_every=cfg.features.vl_checkpoint_every,
            )
            extract_siglip2_embeddings(
                items=media_items,
                byte_loader=_load_test_bytes,
                cache_dir=cdir,
                model_name=cfg.features.siglip_model,
                batch_size=cfg.features.siglip_batch_size,
                checkpoint_every=cfg.features.siglip_checkpoint_every,
            )

        all_test_texts = test_df["root_text"].tolist() + test_df["parent_text"].tolist()
        extract_text_embeddings(
            texts=all_test_texts,
            cache_dir=cdir,
            model_name=cfg.features.text_model,
            batch_size=cfg.features.text_batch_size,
        )
    finally:
        if test_reader is not None:
            test_reader.close()

    # 2. Load cached stores
    vl_ctx_npy, vl_ctx_idx = _vl_cache_paths(
        cdir, cfg.features.vl_model, "context", cfg.features.vl_mrl_dim
    )
    vl_meme_npy, vl_meme_idx = _vl_cache_paths(
        cdir, cfg.features.vl_model, "meme", cfg.features.vl_mrl_dim
    )
    sig_npy, sig_idx = siglip_cache_paths(cdir, cfg.features.siglip_model)
    txt_npy, txt_idx = text_cache_paths(cdir, cfg.features.text_model)

    vl_ctx_store = EmbeddingStore(vl_ctx_npy, vl_ctx_idx, default_dim=cfg.features.vl_mrl_dim)
    vl_meme_store = EmbeddingStore(vl_meme_npy, vl_meme_idx, default_dim=cfg.features.vl_mrl_dim)
    siglip_store = EmbeddingStore(sig_npy, sig_idx, default_dim=1152)
    text_store = EmbeddingStore(txt_npy, txt_idx, default_dim=1024)

    # 3. Discover fold checkpoints and fusion weights
    fold_dirs = sorted(p for p in vdir.glob("fold_*") if (p / "best_model.pt").exists())
    if not fold_dirs:
        raise FileNotFoundError(
            f"No fold checkpoints found in {vdir}. Run scripts/04_train_cv.py first."
        )
    weights_file = vdir / "calibrated_weights.json"
    weights = load_json(weights_file) if weights_file.exists() else dict(cfg.scoring.default_weights)
    logger.info("Running %d-fold ensemble (%s) with weights=%s", len(fold_dirs), variant_name, weights)

    test_ds = ViMemeDataset(
        test_df,
        vl_ctx_store=vl_ctx_store,
        siglip_store=siglip_store,
        text_store=text_store,
        is_train=False,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=max(128, len(test_ds)),
        shuffle=False,
        num_workers=0,
        collate_fn=collate_vimeme_batch,
    )

    test_frozen_vecs = compute_frozen_context_vectors(
        test_df, vl_ctx_store, siglip_store, text_store
    )
    occ_frozen_vecs = compute_frozen_context_vectors(
        occ_df, vl_ctx_store, siglip_store, text_store
    )
    s_zeroshot = (
        compute_zeroshot_vl_scores(
            test_df, catalog_df, vl_ctx_store, vl_meme_store, siglip_store
        )
        if float(weights.get("zeroshot", 0.0)) != 0.0
        else None
    )

    device_str, amp_dtype = select_torch_dtype_and_device()
    device = torch.device(device_str)
    use_amp = device.type == "cuda"

    n_test = len(test_df)
    n_memes = len(catalog_df)
    ensemble_scores = np.zeros((n_test, n_memes), dtype=np.float32)
    ensemble_prag_probs: Dict[str, np.ndarray] = {}

    for fdir in fold_dirs:
        fold_idx = int(fdir.name.split("_")[-1])
        ckpt = torch.load(fdir / "best_model.pt", map_location=device, weights_only=False)
        model = PragmaticDualEncoder(**ckpt["model_kwargs"]).to(device)
        model.load_state_dict(ckpt["model_state_dict"])
        model.eval()

        meme_profiles = load_meme_profiles(fdir / "meme_profiles.npz")
        catalog_tensors = {
            k: v.to(device)
            for k, v in build_catalog_tensors(
                catalog_df, vl_meme_store, siglip_store, meme_profiles
            ).items()
        }

        fold_s_dual_chunks: List[np.ndarray] = []
        fold_e_ctx_chunks: List[np.ndarray] = []
        fold_prag: Dict[str, List[np.ndarray]] = {"target": [], "stance": [], "function": [], "ctx_req": []}
        has_prag = model.context_encoder.use_pragmatic_head

        with torch.inference_mode():
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                e_meme = model.encode_all_memes(catalog_tensors)
            for batch in test_loader:
                b_dev = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}
                with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                    ctx_out = model.encode_context(b_dev)
                e_ctx = ctx_out["e_ctx"].float()
                s_dual_b = torch.matmul(e_ctx, e_meme.float().t()).cpu().numpy()
                fold_s_dual_chunks.append(s_dual_b)
                fold_e_ctx_chunks.append(e_ctx.cpu().numpy())
                if has_prag and ctx_out["pragmatic_logits"] is not None:
                    for key, lg in ctx_out["pragmatic_logits"].items():
                        fold_prag[key].append(F.softmax(lg.float(), dim=-1).cpu().numpy())

        s_dual = np.concatenate(fold_s_dual_chunks, axis=0).astype(np.float32)
        test_e_ctx = np.concatenate(fold_e_ctx_chunks, axis=0).astype(np.float32)
        if has_prag:
            p_dict = {k: np.concatenate(v, axis=0).astype(np.float32) for k, v in fold_prag.items()}
            s_prag = compute_pragmatic_scores(p_dict, meme_profiles)
            for k, arr in p_dict.items():
                ensemble_prag_probs[k] = ensemble_prag_probs.get(k, np.zeros_like(arr)) + arr / float(len(fold_dirs))
        else:
            s_prag = None

        # Compute fold-specific C2C scores against this fold's training occurrences
        train_mask = (occ_df["fold"] != fold_idx).to_numpy()
        train_tids_fold = occ_df.loc[train_mask, "thread_id"].astype(str).tolist()
        train_mids_fold = occ_df.loc[train_mask, "meme_id"].to_numpy(dtype=np.int64)
        test_tids = test_df["thread_id"].astype(str).tolist()

        s_c2c = (
            compute_c2c_scores(
                query_ctx_vecs=test_frozen_vecs,
                query_thread_ids=test_tids,
                train_ctx_vecs=occ_frozen_vecs[train_mask],
                train_thread_ids=train_tids_fold,
                train_meme_ids=train_mids_fold,
                n_memes=n_memes,
                top_k=cfg.scoring.c2c_top_k,
                knn_neighbors=cfg.scoring.c2c_knn_neighbors,
                knn_temp=cfg.scoring.c2c_knn_temp,
            )
            if float(weights.get("c2c", 0.0)) != 0.0
            else None
        )

        train_e_ctx_path = fdir / "train_e_ctx.npy"
        if float(weights.get("c2c_learned", 0.0)) != 0.0 and train_e_ctx_path.exists():
            train_e_ctx = np.load(train_e_ctx_path).astype(np.float32)
            if len(train_e_ctx) == len(train_mids_fold):
                s_c2c_learned = compute_c2c_scores(
                    query_ctx_vecs=test_e_ctx,
                    query_thread_ids=test_tids,
                    train_ctx_vecs=train_e_ctx,
                    train_thread_ids=train_tids_fold,
                    train_meme_ids=train_mids_fold,
                    n_memes=n_memes,
                    top_k=cfg.scoring.c2c_top_k,
                    knn_neighbors=cfg.scoring.c2c_knn_neighbors,
                    knn_temp=cfg.scoring.c2c_knn_temp,
                )
            else:
                logger.warning(
                    "Row mismatch for %s (%d vs %d train rows); skipping s_c2c_learned.",
                    train_e_ctx_path,
                    len(train_e_ctx),
                    len(train_mids_fold),
                )
                s_c2c_learned = None
        else:
            s_c2c_learned = None

        fold_fused = fuse_scores(
            s_dual=s_dual,
            s_prag=s_prag,
            s_c2c=s_c2c,
            log_pop=meme_profiles["log_pop"],
            weights=weights,
            s_c2c_learned=s_c2c_learned,
            s_zeroshot=s_zeroshot,
        )
        ensemble_scores += fold_fused / float(len(fold_dirs))

    # 4. Select Top-20 strictly deduplicated by SHA-256 and filename
    top_k = int(cfg.scoring.top_k)
    top20_ids = rank_topk_dedup(ensemble_scores, catalog_df, k=top_k)

    ordered_cat = catalog_df.sort_values("meme_id").reset_index(drop=True)
    use_prefix = (
        cfg.submission.include_media_prefix
        if include_media_prefix is None
        else bool(include_media_prefix)
    )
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

    csv_path = sdir / "submission.csv"
    sub_df.to_csv(csv_path, index=False)

    zip_out = Path(output_zip) if output_zip is not None else (sdir / "submission.zip")
    ensure_dir(zip_out.parent)
    with zipfile.ZipFile(zip_out, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.write(csv_path, arcname="submission.csv")

    val_report = validate_submission_zip(
        zip_path=zip_out,
        expected_context_ids=cids,
        catalog_df=catalog_df,
        include_media_prefix=use_prefix,
        top_k=top_k,
    )
    logger.info("Submission validated: %s", json.dumps(val_report))

    if save_explanations:
        exp_rows: List[Dict[str, Any]] = []
        for i, row in test_df.iterrows():
            rec: Dict[str, Any] = {
                "context_id": row["context_id"],
                "root_text": row["root_text"],
                "parent_text": row["parent_text"],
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
