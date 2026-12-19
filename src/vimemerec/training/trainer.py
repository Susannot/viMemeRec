"""PyTorch training loop, 5-fold cross-validation orchestrator, and fold-ensemble inference."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from vimemerec.config import ViMemeConfig
from vimemerec.data.dataset import (
    ViMemeDataset,
    build_catalog_tensors,
    collate_vimeme_batch,
)
from vimemerec.data.schemas import STRUCT_FEAT_DIM
from vimemerec.data.splits import (
    MemeProfiles,
    fit_meme_profiles,
    load_meme_profiles,
    save_meme_profiles,
)
from vimemerec.eval.metrics import (
    evaluate_rankings,
    evaluate_stratified,
    evaluate_stratified_from_freqs,
)
from vimemerec.features.cache import EmbeddingStores
from vimemerec.models.dual_encoder import PragmaticDualEncoder
from vimemerec.models.encoding import (
    encode_contexts,
    move_batch_to_device,
    predict_dual_and_prag,
)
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
from vimemerec.utils.device import select_torch_dtype_and_device
from vimemerec.utils.io import ensure_dir, make_torch_generator, save_json, seed_everything
from vimemerec.utils.logging import get_logger

logger = get_logger(__name__)


def _extract_fold_oof(
    model: PragmaticDualEncoder,
    ckpt_path: Path,
    out_dir: Path,
    fold_name: str,
    best_epoch: int,
    use_prag: bool,
    compute_aux_channels: bool,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    catalog_df: pd.DataFrame,
    stores: EmbeddingStores,
    meme_profiles: MemeProfiles,
    train_eval_loader: DataLoader,
    val_loader: DataLoader,
    catalog_tensors_dev: Dict[str, torch.Tensor],
    gt_val_ids: np.ndarray,
    cfg: ViMemeConfig,
    device: torch.device,
    amp_dtype: torch.dtype,
    use_amp: bool,
) -> Dict[str, Any]:
    """Load best checkpoint, persist train embeddings/occ_ids & OOF score components."""
    best_ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(best_ckpt["model_state_dict"])
    s_dual_best, prag_probs_best, val_e_ctx = predict_dual_and_prag(
        model, val_loader, catalog_tensors_dev, device=device, amp_dtype=amp_dtype, use_amp=use_amp
    )
    train_e_ctx = encode_contexts(
        model, train_eval_loader, device=device, amp_dtype=amp_dtype, use_amp=use_amp
    )
    np.save(out_dir / "train_e_ctx.npy", train_e_ctx.astype(np.float16))
    np.save(out_dir / "train_occ_ids.npy", train_df["occ_id"].to_numpy(dtype=np.int64))

    s_prag_best = (
        compute_pragmatic_scores(prag_probs_best, meme_profiles)
        if (use_prag and prag_probs_best is not None)
        else np.zeros_like(s_dual_best)
    )

    if compute_aux_channels:
        train_ctx_vecs = compute_frozen_context_vectors(train_df, stores)
        val_ctx_vecs = compute_frozen_context_vectors(val_df, stores)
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
            knn_neighbors=cfg.scoring.c2c_knn_neighbors,
            knn_temp=cfg.scoring.c2c_knn_temp,
        )
        s_zeroshot_best = compute_zeroshot_vl_scores(val_df, catalog_df, stores)
    else:
        s_c2c_best = np.zeros_like(s_dual_best)
        s_c2c_learned_best = np.zeros_like(s_dual_best)
        s_zeroshot_best = np.zeros_like(s_dual_best)

    # Save pre-zscored fold-local popularity row vector for leak-free OOF calibration
    pop_row = zscore_per_query(meme_profiles.log_pop[None, :])[0]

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

    strat_m1 = evaluate_stratified(
        rank_topk_dedup(s_dual_best, catalog_df, k=cfg.scoring.top_k),
        val_df,
        meme_profiles.thread_freq,
    )
    strat_m3_default = evaluate_stratified(
        rank_topk_dedup(
            fuse_scores(
                {
                    "dual": s_dual_best,
                    "prag": s_prag_best if use_prag else None,
                    "c2c": s_c2c_best if compute_aux_channels else None,
                    "c2c_learned": s_c2c_learned_best if compute_aux_channels else None,
                    "zeroshot": s_zeroshot_best if compute_aux_channels else None,
                    "pop": meme_profiles.log_pop,
                },
                cfg.scoring.default_weights,
            ),
            catalog_df,
            k=cfg.scoring.top_k,
        ),
        val_df,
        meme_profiles.thread_freq,
    )
    fold_summary = {
        "fold_name": fold_name,
        "best_epoch": best_epoch,
        "use_pragmatic": use_prag,
        "m1_dual_only": strat_m1,
        "m3_default": strat_m3_default,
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


def train_single_fold(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    catalog_df: pd.DataFrame,
    stores: EmbeddingStores,
    cfg: ViMemeConfig,
    fold_name: str,
    save_dir: str | Path,
    use_pragmatic_override: Optional[bool] = None,
    compute_aux_channels: bool = True,
    fold_seed: Optional[int] = None,
) -> Dict[str, Any]:
    """Train PragmaticDualEncoder on a single leak-free fold and save best checkpoint + OOF scores."""
    out_dir = ensure_dir(save_dir)
    eff_seed = int(cfg.seed if fold_seed is None else fold_seed)
    seed_everything(eff_seed)

    use_prag = (
        cfg.model.use_pragmatic_head
        if use_pragmatic_override is None
        else bool(use_pragmatic_override)
    )

    # Fit meme empirical profiles strictly on train_df
    meme_profiles = fit_meme_profiles(
        train_df=train_df,
        catalog_df=catalog_df,
        text_store=stores.text,
        dirichlet_alpha=cfg.training.dirichlet_alpha,
        class_weight_power=cfg.training.pragmatic_class_weight_power,
    )
    save_meme_profiles(meme_profiles, out_dir / "meme_profiles.npz")

    catalog_tensors_cpu = build_catalog_tensors(
        catalog_df=catalog_df,
        stores=stores,
        meme_profiles=meme_profiles,
    )

    train_ds = ViMemeDataset(train_df, stores=stores, is_train=True)
    val_ds = ViMemeDataset(val_df, stores=stores, is_train=False)

    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.training.batch_size,
        shuffle=True,
        drop_last=False,
        num_workers=0,
        generator=make_torch_generator(eff_seed),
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

    model_kwargs: Dict[str, Any] = {
        "vl_dim": stores.vl_ctx.dim,
        "siglip_dim": stores.siglip.dim,
        "text_dim": stores.text.dim,
        "struct_dim": STRUCT_FEAT_DIM,
        "embed_dim": cfg.model.embed_dim,
        "num_heads": cfg.model.num_heads,
        "dropout": cfg.model.dropout,
        "reply_dropout": cfg.model.reply_dropout,
        "temperature_init": cfg.model.temperature_init,
        "temperature_min": cfg.model.temperature_min,
        "temperature_max": cfg.model.temperature_max,
        "use_pragmatic_head": use_prag,
        "use_reply_centroid": cfg.model.use_reply_centroid,
    }
    model = PragmaticDualEncoder(**model_kwargs).to(device)

    catalog_tensors_dev = move_batch_to_device(catalog_tensors_cpu, device)
    log_meme_priors = torch.from_numpy(meme_profiles.log_prior).to(device)
    class_weights_dev = {
        key: torch.from_numpy(arr).to(device=device, dtype=torch.float32)
        for key, arr in meme_profiles.class_weights_dict().items()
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

    val_weights = {
        "dual": 1.0,
        "prag": cfg.scoring.default_weights.get("prag", 0.25) if use_prag else 0.0,
        "pop": cfg.scoring.default_weights.get("pop", 0.40),
    }

    for epoch in range(1, total_epochs + 1):
        model.train()
        total_loss = 0.0
        n_steps = 0

        for batch in train_loader:
            batch_dev = move_batch_to_device(batch, device)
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

        s_dual_val, prag_probs_val, _ = predict_dual_and_prag(
            model, val_loader, catalog_tensors_dev, device=device, amp_dtype=amp_dtype, use_amp=use_amp
        )
        s_prag_val = (
            compute_pragmatic_scores(prag_probs_val, meme_profiles)
            if (use_prag and prag_probs_val is not None)
            else None
        )
        val_score_mat = fuse_scores(
            {"dual": s_dual_val, "prag": s_prag_val, "pop": meme_profiles.log_pop},
            val_weights,
        )
        top20_val = rank_topk_dedup(val_score_mat, catalog_df, k=cfg.scoring.top_k)
        val_m = evaluate_rankings(top20_val, gt_val_ids)
        cur_sel = val_m["recall@20"] + 0.01 * val_m["mrr@20"]

        if cur_sel > best_score + 1e-6:
            best_score = cur_sel
            best_epoch = epoch
            patience_left = int(cfg.training.early_stopping_patience)
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "model_kwargs": model_kwargs,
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

    return _extract_fold_oof(
        model=model,
        ckpt_path=ckpt_path,
        out_dir=out_dir,
        fold_name=fold_name,
        best_epoch=best_epoch,
        use_prag=use_prag,
        compute_aux_channels=compute_aux_channels,
        train_df=train_df,
        val_df=val_df,
        catalog_df=catalog_df,
        stores=stores,
        meme_profiles=meme_profiles,
        train_eval_loader=train_eval_loader,
        val_loader=val_loader,
        catalog_tensors_dev=catalog_tensors_dev,
        gt_val_ids=gt_val_ids,
        cfg=cfg,
        device=device,
        amp_dtype=amp_dtype,
        use_amp=use_amp,
    )


def train_cv(
    occ_df: pd.DataFrame,
    catalog_df: pd.DataFrame,
    stores: EmbeddingStores,
    cfg: ViMemeConfig,
    variant_name: str = "M3_full_system",
    use_pragmatic_override: Optional[bool] = None,
    checkpoints_root: Optional[str | Path] = None,
) -> Dict[str, Any]:
    """Run connected-component 5-Fold CV, stitch OOF scores, and calibrate fusion weights."""
    base_ckpt_dir = (
        Path(checkpoints_root) if checkpoints_root is not None else Path(cfg.paths.checkpoints_dir)
    )
    variant_dir = ensure_dir(base_ckpt_dir / variant_name)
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
            compute_aux_channels=True,
            fold_seed=int(cfg.seed) + f,
        )
        fold_summaries.append(res["fold_summary"])
        oof_s_dual[val_indices] = res["s_dual"]
        oof_s_prag[val_indices] = res["s_prag"]
        oof_s_c2c[val_indices] = res["s_c2c"]
        oof_s_c2c_learned[val_indices] = res["s_c2c_learned"]
        oof_s_zeroshot[val_indices] = res["s_zeroshot"]
        oof_z_pop[val_indices] = res["z_pop_row"][None, :]

        tr_freq = res["meme_profiles"].thread_freq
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

    top20_m1 = rank_topk_dedup(oof_s_dual, catalog_df, k=cfg.scoring.top_k)
    stratified_m1 = evaluate_stratified_from_freqs(top20_m1, occ_df, oof_train_freq)

    w_m2 = {
        "dual": 1.0,
        "prag": float(cfg.scoring.default_weights.get("prag", 0.25)) if use_prag else 0.0,
    }
    top20_m2 = rank_topk_dedup(
        fuse_scores({"dual": oof_s_dual, "prag": oof_s_prag if use_prag else None}, w_m2),
        catalog_df,
        k=cfg.scoring.top_k,
    )
    stratified_m2 = evaluate_stratified_from_freqs(top20_m2, occ_df, oof_train_freq)

    oof_channels: Dict[str, Optional[np.ndarray]] = {
        "dual": oof_s_dual,
        "prag": oof_s_prag if use_prag else None,
        "c2c": oof_s_c2c,
        "c2c_learned": oof_s_c2c_learned,
        "zeroshot": oof_s_zeroshot,
        "pop": oof_z_pop,
    }
    seen_mask = oof_train_freq >= 1

    if cfg.scoring.calibrate_on_oof:
        calibrated_w = calibrate_fusion_weights(
            oof_channels=oof_channels,
            gt_meme_ids=gt_all,
            init_weights=cfg.scoring.default_weights,
            seen_mask=seen_mask,
        )
    else:
        calibrated_w = dict(cfg.scoring.default_weights)
        if not use_prag:
            calibrated_w["prag"] = 0.0

    save_json(calibrated_w, variant_dir / "calibrated_weights.json")

    fused_oof = fuse_scores(oof_channels, calibrated_w)
    top20_m3 = rank_topk_dedup(fused_oof, catalog_df, k=cfg.scoring.top_k)
    stratified_m3 = evaluate_stratified_from_freqs(top20_m3, occ_df, oof_train_freq)

    cv_summary = {
        "variant": variant_name,
        "vl_model": cfg.features.vl_model,
        "vl_mrl_dim": cfg.features.vl_mrl_dim,
        "use_pragmatic": use_prag,
        "stratified_m1": stratified_m1,
        "stratified_m2": stratified_m2,
        "stratified_m3": stratified_m3,
        "calibrated_weights": calibrated_w,
        "fold_summaries": fold_summaries,
    }
    save_json(cv_summary, variant_dir / "cv_summary.json")

    oof_save: Dict[str, Any] = {
        "top20_m1": top20_m1,
        "top20_m2": top20_m2,
        "top20_m3": top20_m3,
        "oof_train_freq": oof_train_freq,
    }
    for k, arr in oof_prag_probs.items():
        oof_save[f"prag_prob_{k}"] = arr.astype(np.float16)
    np.savez_compressed(variant_dir / "oof_predictions.npz", **oof_save)

    logger.info(
        "[%s] OOF Recall@20: M1=%.4f | M2=%.4f | M3(Calibrated)=%.4f (Seen=%.4f, EmptyText=%.4f)",
        variant_name,
        stratified_m1["all"]["recall@20"],
        stratified_m2["all"]["recall@20"],
        stratified_m3["all"]["recall@20"],
        stratified_m3["seen_in_train"]["recall@20"],
        stratified_m3["empty_text"]["recall@20"],
    )
    return cv_summary


def verify_fold_checkpoints(
    fold_dirs: Sequence[Path],
    train_pool_df: pd.DataFrame,
    stores: EmbeddingStores,
    weights: Dict[str, float],
    expected_vl_dim: int,
) -> None:
    """Fail fast if checkpoints, model_kwargs, embedding dimensions, or train_occ_ids mismatch."""
    if not fold_dirs:
        raise FileNotFoundError("No fold checkpoints found. Run scripts/04_train_cv.py first.")

    use_c2c_learned = float(weights.get("c2c_learned", 0.0)) != 0.0
    for fdir in fold_dirs:
        fold_idx = int(fdir.name.split("_")[-1])
        ckpt_path = fdir / "best_model.pt"
        prof_path = fdir / "meme_profiles.npz"
        if not ckpt_path.is_file():
            raise FileNotFoundError(f"Missing checkpoint file: {ckpt_path}")
        if not prof_path.is_file():
            raise FileNotFoundError(f"Missing meme profiles file: {prof_path}")

        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        mk = ckpt.get("model_kwargs", {})
        ckpt_vl = int(mk.get("vl_dim", -1))
        ckpt_sig = int(mk.get("siglip_dim", -1))
        ckpt_txt = int(mk.get("text_dim", -1))
        ckpt_struct = int(mk.get("struct_dim", -1))

        if ckpt_vl != int(expected_vl_dim) or ckpt_vl != int(stores.vl_ctx.dim) or ckpt_vl != int(stores.vl_meme.dim):
            raise RuntimeError(
                f"VL dim mismatch in {ckpt_path}: ckpt={ckpt_vl}, expected={expected_vl_dim}, "
                f"vl_ctx={stores.vl_ctx.dim}, vl_meme={stores.vl_meme.dim}"
            )
        if ckpt_sig != int(stores.siglip.dim):
            raise RuntimeError(
                f"SigLIP dim mismatch in {ckpt_path}: ckpt={ckpt_sig}, store={stores.siglip.dim}"
            )
        if ckpt_txt != int(stores.text.dim):
            raise RuntimeError(
                f"Text dim mismatch in {ckpt_path}: ckpt={ckpt_txt}, store={stores.text.dim}"
            )
        if ckpt_struct != STRUCT_FEAT_DIM:
            raise RuntimeError(
                f"struct_dim mismatch in {ckpt_path}: ckpt={ckpt_struct}, expected={STRUCT_FEAT_DIM}. "
                "Re-run scripts/04_train_cv.py with the v2.1 schema."
            )

        if use_c2c_learned:
            emb_path = fdir / "train_e_ctx.npy"
            occ_ids_path = fdir / "train_occ_ids.npy"
            if not emb_path.is_file():
                raise FileNotFoundError(f"Missing learned C2C cache: {emb_path}")
            if not occ_ids_path.is_file():
                raise FileNotFoundError(
                    f"Missing train_occ_ids.npy in {fdir}. Re-run scripts/04_train_cv.py to regenerate fold caches."
                )
            expected_occ_ids = train_pool_df.loc[train_pool_df["fold"] != fold_idx, "occ_id"].to_numpy(dtype=np.int64)
            saved_occ_ids = np.load(occ_ids_path)
            if not np.array_equal(saved_occ_ids, expected_occ_ids):
                raise RuntimeError(
                    f"Split mismatch in {fdir}: saved train_occ_ids.npy does not match current occurrences_a.parquet "
                    f"for fold != {fold_idx}. Re-run scripts/04_train_cv.py."
                )
            emb_rows = np.load(emb_path, mmap_mode="r").shape[0]
            if emb_rows != len(expected_occ_ids):
                raise RuntimeError(
                    f"Row mismatch in {emb_path}: {emb_rows} vectors vs {len(expected_occ_ids)} expected train rows."
                )


def score_fold_ensemble(
    query_df: pd.DataFrame,
    train_pool_df: pd.DataFrame,
    catalog_df: pd.DataFrame,
    stores: EmbeddingStores,
    fold_dirs: Sequence[Path],
    weights: Dict[str, float],
    cfg: ViMemeConfig,
) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
    """Run verified multi-fold ensemble scoring on query_df without touching global caches."""
    verify_fold_checkpoints(
        fold_dirs=fold_dirs,
        train_pool_df=train_pool_df,
        stores=stores,
        weights=weights,
        expected_vl_dim=stores.vl_ctx.dim,
    )

    query_ds = ViMemeDataset(query_df, stores=stores, is_train=False)
    query_loader = DataLoader(
        query_ds,
        batch_size=max(128, min(512, max(1, len(query_ds)))),
        shuffle=False,
        num_workers=0,
        collate_fn=collate_vimeme_batch,
    )

    use_c2c = float(weights.get("c2c", 0.0)) != 0.0
    use_c2c_learned = float(weights.get("c2c_learned", 0.0)) != 0.0
    use_zeroshot = float(weights.get("zeroshot", 0.0)) != 0.0

    query_frozen_vecs = compute_frozen_context_vectors(query_df, stores) if use_c2c else None
    pool_frozen_vecs = compute_frozen_context_vectors(train_pool_df, stores) if use_c2c else None
    s_zeroshot = compute_zeroshot_vl_scores(query_df, catalog_df, stores) if use_zeroshot else None

    device_str, amp_dtype = select_torch_dtype_and_device()
    device = torch.device(device_str)
    use_amp = device.type == "cuda"

    n_q = len(query_df)
    n_memes = len(catalog_df)
    n_folds = float(len(fold_dirs))
    ensemble_scores = np.zeros((n_q, n_memes), dtype=np.float32)
    ensemble_prag_probs: Dict[str, np.ndarray] = {}
    query_tids = query_df["thread_id"].astype(str).tolist()

    for fdir in fold_dirs:
        fold_idx = int(fdir.name.split("_")[-1])
        ckpt = torch.load(fdir / "best_model.pt", map_location=device, weights_only=False)
        model = PragmaticDualEncoder(**ckpt["model_kwargs"]).to(device)
        model.load_state_dict(ckpt["model_state_dict"])

        meme_profiles = load_meme_profiles(fdir / "meme_profiles.npz")
        catalog_tensors = move_batch_to_device(
            build_catalog_tensors(catalog_df, stores, meme_profiles),
            device,
        )

        s_dual, p_dict, query_e_ctx = predict_dual_and_prag(
            model,
            query_loader,
            catalog_tensors,
            device=device,
            amp_dtype=amp_dtype,
            use_amp=use_amp,
        )
        if p_dict is not None:
            s_prag = compute_pragmatic_scores(p_dict, meme_profiles)
            for k, arr in p_dict.items():
                if k not in ensemble_prag_probs:
                    ensemble_prag_probs[k] = np.zeros_like(arr, dtype=np.float32)
                ensemble_prag_probs[k] += arr / n_folds
        else:
            s_prag = None

        train_mask = (train_pool_df["fold"] != fold_idx).to_numpy()
        train_tids_fold = train_pool_df.loc[train_mask, "thread_id"].astype(str).tolist()
        train_mids_fold = train_pool_df.loc[train_mask, "meme_id"].to_numpy(dtype=np.int64)

        if use_c2c and query_frozen_vecs is not None and pool_frozen_vecs is not None:
            s_c2c = compute_c2c_scores(
                query_ctx_vecs=query_frozen_vecs,
                query_thread_ids=query_tids,
                train_ctx_vecs=pool_frozen_vecs[train_mask],
                train_thread_ids=train_tids_fold,
                train_meme_ids=train_mids_fold,
                n_memes=n_memes,
                knn_neighbors=cfg.scoring.c2c_knn_neighbors,
                knn_temp=cfg.scoring.c2c_knn_temp,
            )
        else:
            s_c2c = None

        if use_c2c_learned:
            train_e_ctx = np.load(fdir / "train_e_ctx.npy").astype(np.float32)
            s_c2c_learned = compute_c2c_scores(
                query_ctx_vecs=query_e_ctx,
                query_thread_ids=query_tids,
                train_ctx_vecs=train_e_ctx,
                train_thread_ids=train_tids_fold,
                train_meme_ids=train_mids_fold,
                n_memes=n_memes,
                knn_neighbors=cfg.scoring.c2c_knn_neighbors,
                knn_temp=cfg.scoring.c2c_knn_temp,
            )
        else:
            s_c2c_learned = None

        fold_fused = fuse_scores(
            {
                "dual": s_dual,
                "prag": s_prag,
                "c2c": s_c2c,
                "c2c_learned": s_c2c_learned,
                "zeroshot": s_zeroshot,
                "pop": meme_profiles.log_pop,
            },
            weights,
        )
        ensemble_scores += fold_fused / n_folds

    return ensemble_scores, ensemble_prag_probs
