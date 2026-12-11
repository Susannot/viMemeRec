"""PyTorch training loop, 5-fold cross-validation orchestrator, and Clean context_B trainer."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from vimemerec.config import ViMemeConfig, model_slug
from vimemerec.data.dataset import (
    EmbeddingStore,
    ViMemeDataset,
    build_catalog_tensors,
    build_context_tensors_from_df,
    collate_vimeme_batch,
)
from vimemerec.data.splits import fit_meme_profiles, save_meme_profiles
from vimemerec.eval.metrics import evaluate_rankings, evaluate_stratified
from vimemerec.features.extract_siglip2 import siglip_cache_paths
from vimemerec.features.extract_text import text_cache_paths
from vimemerec.features.extract_vl import _vl_cache_paths
from vimemerec.features.image_utils import select_torch_dtype_and_device
from vimemerec.models.dual_encoder import PragmaticDualEncoder
from vimemerec.models.losses import full_catalog_multipos_infonce, pragmatic_soft_ce_loss
from vimemerec.models.scoring import (
    compute_c2c_scores,
    compute_frozen_context_vectors,
    compute_pragmatic_scores,
    compute_zeroshot_vl_scores,
    fuse_scores,
    rank_topk_dedup,
    zscore_per_query,
)
from vimemerec.training.calibrate import calibrate_fusion_weights
from vimemerec.utils.io import ensure_dir, save_json, seed_everything
from vimemerec.utils.logging import get_logger

logger = get_logger(__name__)


def load_embedding_stores(cfg: ViMemeConfig) -> Dict[str, EmbeddingStore]:
    """Load cached VL (context & meme), SigLIP2, and BGE-M3 embedding stores."""
    cdir = Path(cfg.paths.cache_dir)
    vl_ctx_npy, vl_ctx_idx = _vl_cache_paths(
        cdir, cfg.features.vl_model, "context", cfg.features.vl_mrl_dim
    )
    vl_meme_npy, vl_meme_idx = _vl_cache_paths(
        cdir, cfg.features.vl_model, "meme", cfg.features.vl_mrl_dim
    )
    sig_npy, sig_idx = siglip_cache_paths(cdir, cfg.features.siglip_model)
    txt_npy, txt_idx = text_cache_paths(cdir, cfg.features.text_model)

    vl_ctx = EmbeddingStore(vl_ctx_npy, vl_ctx_idx, default_dim=cfg.features.vl_mrl_dim)
    vl_meme = EmbeddingStore(vl_meme_npy, vl_meme_idx, default_dim=cfg.features.vl_mrl_dim)
    siglip = EmbeddingStore(sig_npy, sig_idx, default_dim=1152)
    text = EmbeddingStore(txt_npy, txt_idx, default_dim=1024)

    for name, st in [("vl_ctx", vl_ctx), ("vl_meme", vl_meme), ("siglip", siglip), ("text", text)]:
        if st.dim <= 0 or len(st.key_to_idx) == 0:
            raise FileNotFoundError(
                f"Missing or empty embedding cache '{name}' at {st.npy_path}. "
                "Run scripts/02_extract_features.py first."
            )
    return {"vl_ctx": vl_ctx, "vl_meme": vl_meme, "siglip": siglip, "text": text}


def _to_device_dict(d: Dict[str, Any], device: torch.device) -> Dict[str, Any]:
    return {
        k: v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v
        for k, v in d.items()
    }


def _predict_dual_and_prag(
    model: PragmaticDualEncoder,
    val_loader: DataLoader,
    catalog_tensors_dev: Dict[str, torch.Tensor],
    device: torch.device,
    amp_dtype: torch.dtype,
    use_amp: bool,
) -> Tuple[np.ndarray, Optional[Dict[str, np.ndarray]], np.ndarray]:
    model.eval()
    all_s_dual: List[np.ndarray] = []
    all_e_ctx: List[np.ndarray] = []
    prag_lists: Dict[str, List[np.ndarray]] = {
        "target": [],
        "stance": [],
        "function": [],
        "ctx_req": [],
    }
    has_prag = model.context_encoder.use_pragmatic_head

    with torch.inference_mode():
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            e_meme = model.encode_all_memes(catalog_tensors_dev)
        for batch in val_loader:
            batch_dev = _to_device_dict(batch, device)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                ctx_out = model.encode_context(batch_dev)
            e_ctx = ctx_out["e_ctx"].float()
            s_dual = torch.matmul(e_ctx, e_meme.float().t()).cpu().numpy()
            all_s_dual.append(s_dual)
            all_e_ctx.append(e_ctx.cpu().numpy())

            if has_prag and ctx_out["pragmatic_logits"] is not None:
                for key, logits_t in ctx_out["pragmatic_logits"].items():
                    probs = F.softmax(logits_t.float(), dim=-1).cpu().numpy()
                    prag_lists[key].append(probs)

    s_dual_mat = np.concatenate(all_s_dual, axis=0).astype(np.float32)
    e_ctx_mat = np.concatenate(all_e_ctx, axis=0).astype(np.float32)
    prag_probs = (
        {k: np.concatenate(v, axis=0).astype(np.float32) for k, v in prag_lists.items()}
        if has_prag
        else None
    )
    return s_dual_mat, prag_probs, e_ctx_mat


def _encode_contexts_only(
    model: PragmaticDualEncoder,
    loader: DataLoader,
    device: torch.device,
    amp_dtype: torch.dtype,
    use_amp: bool,
) -> np.ndarray:
    model.eval()
    all_e_ctx: List[np.ndarray] = []
    with torch.inference_mode():
        for batch in loader:
            batch_dev = _to_device_dict(batch, device)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                ctx_out = model.encode_context(batch_dev)
            all_e_ctx.append(ctx_out["e_ctx"].float().cpu().numpy())
    return np.concatenate(all_e_ctx, axis=0).astype(np.float32)


def train_single_fold(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    catalog_df: pd.DataFrame,
    stores: Dict[str, EmbeddingStore],
    cfg: ViMemeConfig,
    fold_name: str,
    save_dir: str | Path,
    use_pragmatic_override: Optional[bool] = None,
    compute_c2c: bool = True,
) -> Dict[str, Any]:
    """Train PragmaticDualEncoder on a single leak-free fold and save best checkpoint + OOF scores."""
    out_dir = ensure_dir(save_dir)
    seed_everything(cfg.seed)

    use_prag = (
        cfg.model.use_pragmatic_head
        if use_pragmatic_override is None
        else bool(use_pragmatic_override)
    )

    # Fit meme empirical profiles strictly on train_df
    meme_profiles = fit_meme_profiles(
        train_df=train_df,
        catalog_df=catalog_df,
        text_store=stores["text"],
        dirichlet_alpha=cfg.training.dirichlet_alpha,
        class_weight_power=cfg.training.pragmatic_class_weight_power,
    )
    save_meme_profiles(meme_profiles, out_dir / "meme_profiles.npz")

    catalog_tensors_cpu = build_catalog_tensors(
        catalog_df=catalog_df,
        vl_meme_store=stores["vl_meme"],
        siglip_store=stores["siglip"],
        meme_profiles=meme_profiles,
    )

    train_ds = ViMemeDataset(
        train_df,
        vl_ctx_store=stores["vl_ctx"],
        siglip_store=stores["siglip"],
        text_store=stores["text"],
        is_train=True,
    )
    val_ds = ViMemeDataset(
        val_df,
        vl_ctx_store=stores["vl_ctx"],
        siglip_store=stores["siglip"],
        text_store=stores["text"],
        is_train=False,
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.training.batch_size,
        shuffle=True,
        drop_last=False,
        num_workers=0,
        collate_fn=collate_vimeme_batch,
    )
    train_eval_loader = DataLoader(
        train_ds,
        batch_size=max(256, cfg.training.batch_size),
        shuffle=False,
        drop_last=False,
        num_workers=0,
        collate_fn=collate_vimeme_batch,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=max(256, cfg.training.batch_size),
        shuffle=False,
        drop_last=False,
        num_workers=0,
        collate_fn=collate_vimeme_batch,
    )

    device_str, amp_dtype = select_torch_dtype_and_device()
    device = torch.device(device_str)
    use_amp = device.type == "cuda"
    use_scaler = use_amp and (amp_dtype == torch.float16)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    model = PragmaticDualEncoder(
        vl_dim=stores["vl_ctx"].dim,
        siglip_dim=stores["siglip"].dim,
        text_dim=stores["text"].dim,
        embed_dim=cfg.model.embed_dim,
        num_heads=cfg.model.num_heads,
        dropout=cfg.model.dropout,
        reply_dropout=cfg.model.reply_dropout,
        temperature_init=cfg.model.temperature_init,
        temperature_min=cfg.model.temperature_min,
        temperature_max=cfg.model.temperature_max,
        use_pragmatic_head=use_prag,
        use_reply_centroid=cfg.model.use_reply_centroid,
    ).to(device)

    catalog_tensors_dev = _to_device_dict(catalog_tensors_cpu, device)
    log_meme_priors = torch.from_numpy(meme_profiles["log_prior"]).to(device)
    class_weights_dev = {
        key: torch.from_numpy(meme_profiles[f"class_weight_{key}"]).to(device=device, dtype=torch.float32)
        for key in ("target", "stance", "function", "ctx_req")
        if f"class_weight_{key}" in meme_profiles
    }

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg.training.lr,
        weight_decay=cfg.training.weight_decay,
    )

    total_epochs = int(cfg.training.epochs)
    warmup_epochs = min(int(cfg.training.warmup_epochs), max(1, total_epochs - 1))

    def lr_lambda(epoch: int) -> float:
        if epoch < warmup_epochs:
            return float(epoch + 1) / float(max(1, warmup_epochs))
        progress = float(epoch - warmup_epochs) / float(max(1, total_epochs - warmup_epochs))
        return 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)

    gt_val_ids = val_ds.meme_ids.numpy()
    best_score = -1.0
    best_epoch = -1
    patience_left = int(cfg.training.early_stopping_patience)
    ckpt_path = out_dir / "best_model.pt"

    for epoch in range(1, total_epochs + 1):
        model.train()
        total_loss = 0.0
        n_steps = 0

        for batch in train_loader:
            batch_dev = _to_device_dict(batch, device)
            optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                out = model(batch_dev, catalog_tensors_dev)
                loss_ctr = full_catalog_multipos_infonce(
                    logits=out["logits"],
                    target_meme_ids=batch_dev["meme_id"],
                    multi_pos_list=batch_dev["multi_pos_ids"],
                    log_meme_priors=log_meme_priors,
                    logit_adjust_tau=cfg.training.logit_adjust_tau,
                )
                loss = loss_ctr
                if use_prag and out["pragmatic_logits"] is not None:
                    loss_prag = pragmatic_soft_ce_loss(
                        out["pragmatic_logits"],
                        batch_dev,
                        ctx_req_scale=cfg.training.ctx_req_loss_scale,
                        class_weights=class_weights_dev,
                    )
                    loss = loss + float(cfg.training.pragmatic_loss_weight) * loss_prag

            if use_scaler:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.training.grad_clip)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.training.grad_clip)
                optimizer.step()

            total_loss += float(loss.detach().item())
            n_steps += 1

        scheduler.step()

        # Validation evaluation
        s_dual_val, prag_probs_val, _ = _predict_dual_and_prag(
            model, val_loader, catalog_tensors_dev, device=device, amp_dtype=amp_dtype, use_amp=use_amp
        )
        s_prag_val = (
            compute_pragmatic_scores(prag_probs_val, meme_profiles)
            if (use_prag and prag_probs_val is not None)
            else None
        )
        val_score_mat = fuse_scores(
            s_dual=s_dual_val,
            s_prag=s_prag_val,
            s_c2c=None,
            log_pop=meme_profiles["log_pop"],
            weights={
                "dual": 1.0,
                "prag": cfg.scoring.default_weights.get("prag", 0.25) if use_prag else 0.0,
                "pop": cfg.scoring.default_weights.get("pop", 0.40),
            },
        )
        top20_val = rank_topk_dedup(val_score_mat, catalog_df, k=cfg.scoring.top_k)
        val_m = evaluate_rankings(top20_val, gt_val_ids)
        # Composite selection score prioritizes Recall@20 with MRR@20 tie-breaker
        cur_sel = val_m["recall@20"] + 0.01 * val_m["mrr@20"]

        if cur_sel > best_score + 1e-6:
            best_score = cur_sel
            best_epoch = epoch
            patience_left = int(cfg.training.early_stopping_patience)
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "model_kwargs": {
                        "vl_dim": stores["vl_ctx"].dim,
                        "siglip_dim": stores["siglip"].dim,
                        "text_dim": stores["text"].dim,
                        "embed_dim": cfg.model.embed_dim,
                        "num_heads": cfg.model.num_heads,
                        "dropout": cfg.model.dropout,
                        "reply_dropout": cfg.model.reply_dropout,
                        "temperature_init": cfg.model.temperature_init,
                        "temperature_min": cfg.model.temperature_min,
                        "temperature_max": cfg.model.temperature_max,
                        "use_pragmatic_head": use_prag,
                        "use_reply_centroid": cfg.model.use_reply_centroid,
                    },
                    "best_epoch": best_epoch,
                    "val_recall@20": val_m["recall@20"],
                    "val_mrr@20": val_m["mrr@20"],
                },
                ckpt_path,
            )
        else:
            patience_left -= 1

        if epoch == 1 or epoch % 5 == 0 or patience_left == 0:
            logger.info(
                "[%s] Epoch %02d/%02d loss=%.4f val_R@20=%.4f val_MRR@20=%.4f (best=%.4f@ep%02d)",
                fold_name,
                epoch,
                total_epochs,
                total_loss / max(1, n_steps),
                val_m["recall@20"],
                val_m["mrr@20"],
                best_score,
                best_epoch,
            )
        if patience_left <= 0:
            break

    # Load best checkpoint and extract full OOF score components
    best_ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(best_ckpt["model_state_dict"])
    s_dual_best, prag_probs_best, val_e_ctx = _predict_dual_and_prag(
        model, val_loader, catalog_tensors_dev, device=device, amp_dtype=amp_dtype, use_amp=use_amp
    )
    train_e_ctx = _encode_contexts_only(
        model, train_eval_loader, device=device, amp_dtype=amp_dtype, use_amp=use_amp
    )
    np.save(out_dir / "train_e_ctx.npy", train_e_ctx.astype(np.float16))

    s_prag_best = (
        compute_pragmatic_scores(prag_probs_best, meme_profiles)
        if (use_prag and prag_probs_best is not None)
        else np.zeros_like(s_dual_best)
    )

    if compute_c2c:
        train_ctx_vecs = compute_frozen_context_vectors(
            train_df, stores["vl_ctx"], stores["siglip"], stores["text"]
        )
        val_ctx_vecs = compute_frozen_context_vectors(
            val_df, stores["vl_ctx"], stores["siglip"], stores["text"]
        )
        train_tids = train_df["thread_id"].astype(str).tolist()
        val_tids = val_df["thread_id"].astype(str).tolist()
        train_mids = train_df["meme_id"].to_numpy(dtype=np.int64)
        s_c2c_best = compute_c2c_scores(
            query_ctx_vecs=val_ctx_vecs,
            query_thread_ids=val_tids,
            train_ctx_vecs=train_ctx_vecs,
            train_thread_ids=train_tids,
            train_meme_ids=train_mids,
            n_memes=len(catalog_df),
            top_k=cfg.scoring.c2c_top_k,
            knn_neighbors=cfg.scoring.c2c_knn_neighbors,
            knn_temp=cfg.scoring.c2c_knn_temp,
        )
        s_c2c_learned_best = compute_c2c_scores(
            query_ctx_vecs=val_e_ctx,
            query_thread_ids=val_tids,
            train_ctx_vecs=train_e_ctx,
            train_thread_ids=train_tids,
            train_meme_ids=train_mids,
            n_memes=len(catalog_df),
            top_k=cfg.scoring.c2c_top_k,
            knn_neighbors=cfg.scoring.c2c_knn_neighbors,
            knn_temp=cfg.scoring.c2c_knn_temp,
        )
        s_zeroshot_best = compute_zeroshot_vl_scores(
            val_df, catalog_df, stores["vl_ctx"], stores["vl_meme"], stores["siglip"]
        )
    else:
        s_c2c_best = np.zeros_like(s_dual_best)
        s_c2c_learned_best = np.zeros_like(s_dual_best)
        s_zeroshot_best = np.zeros_like(s_dual_best)

    # Save pre-zscored fold-local popularity row vector for leak-free OOF calibration
    pop_row = zscore_per_query(meme_profiles["log_pop"][None, :])[0]

    # Save OOF artifacts
    oof_payload: Dict[str, Any] = {
        "s_dual": s_dual_best.astype(np.float16),
        "s_prag": s_prag_best.astype(np.float16),
        "s_c2c": s_c2c_best.astype(np.float16),
        "s_c2c_learned": s_c2c_learned_best.astype(np.float16),
        "s_zeroshot": s_zeroshot_best.astype(np.float16),
        "z_pop_row": pop_row.astype(np.float32),
        "gt_meme_ids": gt_val_ids,
    }
    if prag_probs_best is not None:
        for k, arr in prag_probs_best.items():
            oof_payload[f"prag_prob_{k}"] = arr.astype(np.float16)
    np.savez_compressed(out_dir / "oof_components.npz", **oof_payload)

    # Evaluate Dual-only, Dual+Pragmatic, and Default-Full on this fold
    strat_dual = evaluate_stratified(
        rank_topk_dedup(s_dual_best, catalog_df, k=cfg.scoring.top_k),
        val_df,
        meme_profiles["thread_freq"],
    )
    strat_full_default = evaluate_stratified(
        rank_topk_dedup(
            fuse_scores(
                s_dual_best,
                s_prag_best if use_prag else None,
                s_c2c_best if compute_c2c else None,
                meme_profiles["log_pop"],
                cfg.scoring.default_weights,
                s_c2c_learned=s_c2c_learned_best if compute_c2c else None,
                s_zeroshot=s_zeroshot_best if compute_c2c else None,
            ),
            catalog_df,
            k=cfg.scoring.top_k,
        ),
        val_df,
        meme_profiles["thread_freq"],
    )
    fold_summary = {
        "fold_name": fold_name,
        "best_epoch": best_epoch,
        "use_pragmatic": use_prag,
        "dual_only": strat_dual,
        "full_default": strat_full_default,
    }
    save_json(fold_summary, out_dir / "fold_metrics.json")

    return {
        "fold_summary": fold_summary,
        "s_dual": s_dual_best,
        "s_prag": s_prag_best,
        "s_c2c": s_c2c_best,
        "s_c2c_learned": s_c2c_learned_best,
        "s_zeroshot": s_zeroshot_best,
        "train_e_ctx": train_e_ctx,
        "val_e_ctx": val_e_ctx,
        "z_pop_row": pop_row,
        "prag_probs": prag_probs_best,
        "meme_profiles": meme_profiles,
    }


def train_cv(
    occ_df: pd.DataFrame,
    catalog_df: pd.DataFrame,
    stores: Dict[str, EmbeddingStore],
    cfg: ViMemeConfig,
    variant_name: str = "M3_full_system",
    use_pragmatic_override: Optional[bool] = None,
) -> Dict[str, Any]:
    """Run 5-Fold thread-disjoint CV, stitch OOF scores, and calibrate fusion weights."""
    variant_dir = ensure_dir(Path(cfg.paths.checkpoints_dir) / variant_name)
    n_folds = int(cfg.n_folds)
    n_occ = len(occ_df)
    n_memes = len(catalog_df)

    oof_s_dual = np.zeros((n_occ, n_memes), dtype=np.float32)
    oof_s_prag = np.zeros((n_occ, n_memes), dtype=np.float32)
    oof_s_c2c = np.zeros((n_occ, n_memes), dtype=np.float32)
    oof_s_c2c_learned = np.zeros((n_occ, n_memes), dtype=np.float32)
    oof_s_zeroshot = np.zeros((n_occ, n_memes), dtype=np.float32)
    oof_z_pop = np.zeros((n_occ, n_memes), dtype=np.float32)
    oof_train_freq = np.zeros(n_occ, dtype=np.int32)
    oof_prag_probs: Dict[str, np.ndarray] = {}

    fold_summaries: List[Dict[str, Any]] = []

    for f in range(n_folds):
        val_mask = (occ_df["fold"] == f).to_numpy()
        val_indices = np.where(val_mask)[0]
        train_df = occ_df[~val_mask].reset_index(drop=True)
        val_df = occ_df[val_mask].reset_index(drop=True)

        res = train_single_fold(
            train_df=train_df,
            val_df=val_df,
            catalog_df=catalog_df,
            stores=stores,
            cfg=cfg,
            fold_name=f"{variant_name}/fold_{f}",
            save_dir=variant_dir / f"fold_{f}",
            use_pragmatic_override=use_pragmatic_override,
            compute_c2c=True,
        )
        fold_summaries.append(res["fold_summary"])
        oof_s_dual[val_indices] = res["s_dual"]
        oof_s_prag[val_indices] = res["s_prag"]
        oof_s_c2c[val_indices] = res["s_c2c"]
        oof_s_c2c_learned[val_indices] = res["s_c2c_learned"]
        oof_s_zeroshot[val_indices] = res["s_zeroshot"]
        oof_z_pop[val_indices] = res["z_pop_row"][None, :]

        # Record how often each GT meme appeared in its own training fold
        tr_freq = res["meme_profiles"]["thread_freq"]
        gt_val = val_df["meme_id"].to_numpy(dtype=np.int64)
        oof_train_freq[val_indices] = np.array([tr_freq[m] for m in gt_val], dtype=np.int32)

        if res["prag_probs"] is not None:
            for k, arr in res["prag_probs"].items():
                if k not in oof_prag_probs:
                    oof_prag_probs[k] = np.zeros((n_occ, arr.shape[1]), dtype=np.float32)
                oof_prag_probs[k][val_indices] = arr

    use_prag = (
        cfg.model.use_pragmatic_head
        if use_pragmatic_override is None
        else bool(use_pragmatic_override)
    )
    gt_all = occ_df["meme_id"].to_numpy(dtype=np.int64)

    # Evaluate M1 (dual only), M2 (dual + pragmatic), M3 (default & calibrated)
    top20_dual = rank_topk_dedup(oof_s_dual, catalog_df, k=cfg.scoring.top_k)
    oof_stratified_dual_only = _evaluate_oof_stratified(top20_dual, occ_df, oof_train_freq)
    oof_metrics_dual = oof_stratified_dual_only["all"]

    w_m2 = {"dual": 1.0, "prag": float(cfg.scoring.default_weights.get("prag", 0.25)) if use_prag else 0.0}
    top20_m2 = rank_topk_dedup(
        fuse_scores(oof_s_dual, oof_s_prag if use_prag else None, None, None, w_m2),
        catalog_df,
        k=cfg.scoring.top_k,
    )
    oof_stratified_m2 = _evaluate_oof_stratified(top20_m2, occ_df, oof_train_freq)
    oof_metrics_m2 = oof_stratified_m2["all"]

    seen_mask = oof_train_freq >= 1

    if cfg.scoring.calibrate_on_oof:
        calibrated_w = calibrate_fusion_weights(
            oof_s_dual=oof_s_dual,
            oof_s_prag=oof_s_prag if use_prag else None,
            oof_s_c2c=oof_s_c2c,
            oof_s_pop=oof_z_pop,
            gt_meme_ids=gt_all,
            init_weights=cfg.scoring.default_weights,
            oof_s_c2c_learned=oof_s_c2c_learned,
            oof_s_zeroshot=oof_s_zeroshot,
            seen_mask=seen_mask,
            use_prag=use_prag,
            use_c2c=True,
            use_c2c_learned=True,
            use_zeroshot=True,
            use_pop=True,
        )
    else:
        calibrated_w = dict(cfg.scoring.default_weights)
        if not use_prag:
            calibrated_w["prag"] = 0.0

    save_json(calibrated_w, variant_dir / "calibrated_weights.json")

    fused_oof = fuse_scores(
        s_dual=oof_s_dual,
        s_prag=oof_s_prag if use_prag else None,
        s_c2c=oof_s_c2c,
        log_pop=None,
        weights=calibrated_w,
        s_c2c_learned=oof_s_c2c_learned,
        s_zeroshot=oof_s_zeroshot,
    )
    pop_w = float(calibrated_w.get("pop", 0.0))
    if pop_w != 0.0:
        fused_oof = fused_oof + pop_w * oof_z_pop
    top20_full = rank_topk_dedup(fused_oof, catalog_df, k=cfg.scoring.top_k)

    # Stratified evaluation using per-query train-fold frequency
    oof_stratified = _evaluate_oof_stratified(top20_full, occ_df, oof_train_freq)

    cv_summary = {
        "variant": variant_name,
        "vl_model": cfg.features.vl_model,
        "vl_mrl_dim": cfg.features.vl_mrl_dim,
        "use_pragmatic": use_prag,
        "oof_dual_only": oof_metrics_dual,
        "oof_dual_pragmatic": oof_metrics_m2,
        "oof_calibrated_full": oof_stratified["all"],
        "oof_stratified_dual_only": oof_stratified_dual_only,
        "oof_stratified_m2": oof_stratified_m2,
        "oof_stratified": oof_stratified,
        "calibrated_weights": calibrated_w,
        "fold_summaries": fold_summaries,
    }
    save_json(cv_summary, variant_dir / "cv_summary.json")

    # Save compact OOF predictions & pragmatic probabilities for error analysis
    oof_save: Dict[str, Any] = {
        "top20_full": top20_full,
        "top20_dual": top20_dual,
        "top20_m2": top20_m2,
        "oof_train_freq": oof_train_freq,
    }
    for k, arr in oof_prag_probs.items():
        oof_save[f"prag_prob_{k}"] = arr.astype(np.float16)
    np.savez_compressed(variant_dir / "oof_predictions.npz", **oof_save)

    logger.info(
        "[%s] OOF Recall@20: Dual=%.4f | Dual+Prag=%.4f | Full(Calibrated)=%.4f (Seen=%.4f, EmptyText=%.4f)",
        variant_name,
        oof_metrics_dual["recall@20"],
        oof_metrics_m2["recall@20"],
        oof_stratified["all"]["recall@20"],
        oof_stratified["seen_in_train"]["recall@20"],
        oof_stratified["empty_text"]["recall@20"],
    )
    return cv_summary


def _evaluate_oof_stratified(
    top20_ids: np.ndarray,
    occ_df: pd.DataFrame,
    oof_train_freq: np.ndarray,
) -> Dict[str, Dict[str, float]]:
    gt_ids = occ_df["meme_id"].to_numpy(dtype=np.int64)
    has_root_txt = occ_df["has_root_text"].to_numpy(dtype=bool)
    has_parent_txt = occ_df["has_parent_text"].to_numpy(dtype=bool)
    empty_text = (~has_root_txt) & (~has_parent_txt)
    slices = {
        "all": np.ones(len(occ_df), dtype=bool),
        "seen_in_train": oof_train_freq >= 1,
        "head_ge10": oof_train_freq >= 10,
        "mid_2_to_9": (oof_train_freq >= 2) & (oof_train_freq <= 9),
        "tail_1": oof_train_freq == 1,
        "unseen_0": oof_train_freq == 0,
        "empty_text": empty_text,
        "with_text": ~empty_text,
    }
    return {name: evaluate_rankings(top20_ids[m], gt_ids[m]) for name, m in slices.items()}
