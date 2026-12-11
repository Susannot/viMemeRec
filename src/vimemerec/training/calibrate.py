"""Out-of-fold uncapped 6-channel coordinate calibration for multi-channel score fusion weights."""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np
import torch

from vimemerec.models.scoring import zscore_per_query
from vimemerec.utils.logging import get_logger

logger = get_logger(__name__)


def _fast_recall_mrr_at_20(
    score_tensor: torch.Tensor,
    gt_tensor: torch.Tensor,
    seen_mask_t: Optional[torch.Tensor] = None,
    k: int = 20,
) -> Tuple[float, float, float, float]:
    with torch.inference_mode():
        top_ids = torch.topk(score_tensor, k=k, dim=1).indices
        matches = top_ids == gt_tensor.unsqueeze(1)
        hit = matches.any(dim=1).float()
        all_r20 = float(hit.mean().item())
        pos = torch.argmax(matches.int(), dim=1).float() + 1.0
        mrr_vec = torch.where(hit > 0, 1.0 / pos, torch.zeros_like(pos))
        all_mrr = float(mrr_vec.mean().item())

        if seen_mask_t is not None and bool(seen_mask_t.any().item()):
            seen_r20 = float(hit[seen_mask_t].mean().item())
            seen_mrr = float(mrr_vec[seen_mask_t].mean().item())
        else:
            seen_r20, seen_mrr = all_r20, all_mrr
    return all_r20, all_mrr, seen_r20, seen_mrr


def calibrate_fusion_weights(
    oof_s_dual: np.ndarray,
    oof_s_prag: Optional[np.ndarray],
    oof_s_c2c: Optional[np.ndarray],
    oof_s_pop: Optional[np.ndarray],
    gt_meme_ids: np.ndarray,
    init_weights: Dict[str, float],
    oof_s_c2c_learned: Optional[np.ndarray] = None,
    oof_s_zeroshot: Optional[np.ndarray] = None,
    seen_mask: Optional[np.ndarray] = None,
    use_prag: bool = True,
    use_c2c: bool = True,
    use_c2c_learned: bool = True,
    use_zeroshot: bool = True,
    use_pop: bool = True,
) -> Dict[str, float]:
    """Optimize 6-channel fusion weights with uncapped grid (0..4) on OOF Recall@20."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    valid = gt_meme_ids >= 0
    z_dual = torch.from_numpy(zscore_per_query(oof_s_dual[valid])).to(device)
    z_prag = (
        torch.from_numpy(zscore_per_query(oof_s_prag[valid])).to(device)
        if use_prag and oof_s_prag is not None
        else None
    )
    z_c2c = (
        torch.from_numpy(zscore_per_query(oof_s_c2c[valid])).to(device)
        if use_c2c and oof_s_c2c is not None
        else None
    )
    z_c2c_l = (
        torch.from_numpy(zscore_per_query(oof_s_c2c_learned[valid])).to(device)
        if use_c2c_learned and oof_s_c2c_learned is not None
        else None
    )
    z_zs = (
        torch.from_numpy(zscore_per_query(oof_s_zeroshot[valid])).to(device)
        if use_zeroshot and oof_s_zeroshot is not None
        else None
    )
    z_pop = (
        torch.from_numpy(zscore_per_query(oof_s_pop[valid])).to(device)
        if use_pop and oof_s_pop is not None
        else None
    )
    gt_t = torch.from_numpy(gt_meme_ids[valid].astype(np.int64)).to(device)

    seen_t: Optional[torch.Tensor] = None
    has_mixed_seen = False
    if seen_mask is not None:
        sm_valid = seen_mask[valid]
        if bool(sm_valid.any()) and not bool(sm_valid.all()):
            seen_t = torch.from_numpy(sm_valid.astype(bool)).to(device)
            has_mixed_seen = True

    best_w = {
        "dual": 1.0,
        "prag": float(init_weights.get("prag", 0.25)) if z_prag is not None else 0.0,
        "c2c": float(init_weights.get("c2c", 1.0)) if z_c2c is not None else 0.0,
        "c2c_learned": float(init_weights.get("c2c_learned", 0.50)) if z_c2c_l is not None else 0.0,
        "zeroshot": float(init_weights.get("zeroshot", 0.25)) if z_zs is not None else 0.0,
        "pop": float(init_weights.get("pop", 0.40)) if z_pop is not None else 0.0,
    }

    channels = [
        ("prag", z_prag),
        ("c2c", z_c2c),
        ("c2c_learned", z_c2c_l),
        ("zeroshot", z_zs),
        ("pop", z_pop),
    ]

    def eval_weights(w: Dict[str, float]) -> Tuple[float, float, float, float]:
        score = w["dual"] * z_dual
        for k, tensor in channels:
            if tensor is not None and w[k] != 0.0:
                score = score + w[k] * tensor
        all_r20, all_mrr, seen_r20, seen_mrr = _fast_recall_mrr_at_20(score, gt_t, seen_t, k=20)
        if has_mixed_seen:
            obj = 0.85 * seen_r20 + 0.15 * all_r20 + 0.05 * seen_mrr
        else:
            obj = all_r20 + 0.05 * all_mrr
        return obj, all_r20, seen_r20, seen_mrr

    best_obj, best_r20, best_seen_r20, best_mrr = eval_weights(best_w)
    logger.info(
        "[Calibrate] Initial weights=%s -> OOF All_R@20=%.4f, Seen_R@20=%.4f, MRR@20=%.4f",
        best_w,
        best_r20,
        best_seen_r20,
        best_mrr,
    )

    coarse_grid = [0.0, 0.05, 0.10, 0.20, 0.35, 0.50, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0]
    active_keys = [k for k, tensor in channels if tensor is not None]

    # 3-pass coordinate search (coarse -> medium -> fine)
    for _pass in range(3):
        for key in active_keys:
            cur_val = best_w[key]
            if _pass == 0:
                candidates = coarse_grid
            elif _pass == 1:
                candidates = sorted(
                    {
                        round(max(0.0, cur_val + delta), 3)
                        for delta in (-0.30, -0.15, -0.08, 0.0, 0.08, 0.15, 0.30)
                    }
                )
            else:
                candidates = sorted(
                    {
                        round(max(0.0, cur_val + delta), 3)
                        for delta in (-0.06, -0.03, -0.01, 0.0, 0.01, 0.03, 0.06)
                    }
                )
            for cand_v in candidates:
                trial = dict(best_w)
                trial[key] = float(cand_v)
                obj, all_r20, seen_r20, mrr = eval_weights(trial)
                if obj > best_obj + 1e-6:
                    best_obj, best_r20, best_seen_r20, best_mrr = obj, all_r20, seen_r20, mrr
                    best_w = trial

    logger.info(
        "[Calibrate] Tuned weights=%s -> OOF All_R@20=%.4f, Seen_R@20=%.4f, MRR@20=%.4f",
        best_w,
        best_r20,
        best_seen_r20,
        best_mrr,
    )
    return best_w
