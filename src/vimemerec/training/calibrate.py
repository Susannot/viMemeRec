"""Out-of-fold coordinate & Powell calibration for multi-channel score fusion weights."""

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
    k: int = 20,
) -> Tuple[float, float]:
    with torch.inference_mode():
        top_ids = torch.topk(score_tensor, k=k, dim=1).indices
        matches = top_ids == gt_tensor.unsqueeze(1)
        hit = matches.any(dim=1).float()
        recall20 = float(hit.mean().item())
        # Rank position (1..20) where match occurs
        pos = torch.argmax(matches.int(), dim=1).float() + 1.0
        mrr20 = float(torch.where(hit > 0, 1.0 / pos, torch.zeros_like(pos)).mean().item())
    return recall20, mrr20


def calibrate_fusion_weights(
    oof_s_dual: np.ndarray,
    oof_s_prag: Optional[np.ndarray],
    oof_s_c2c: Optional[np.ndarray],
    oof_s_pop: Optional[np.ndarray],
    gt_meme_ids: np.ndarray,
    init_weights: Dict[str, float],
    use_prag: bool = True,
    use_c2c: bool = True,
    use_pop: bool = True,
) -> Dict[str, float]:
    """Optimize (w_prag, w_c2c, w_pop) with w_dual=1.0 on OOF Recall@20 (MRR@20 tie-break)."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Filter out any rows with invalid GT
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
    z_pop = (
        torch.from_numpy(zscore_per_query(oof_s_pop[valid])).to(device)
        if use_pop and oof_s_pop is not None
        else None
    )
    gt_t = torch.from_numpy(gt_meme_ids[valid].astype(np.int64)).to(device)

    best_w = {
        "dual": 1.0,
        "prag": float(init_weights.get("prag", 0.25)) if z_prag is not None else 0.0,
        "c2c": float(init_weights.get("c2c", 0.35)) if z_c2c is not None else 0.0,
        "pop": float(init_weights.get("pop", 0.20)) if z_pop is not None else 0.0,
    }

    def eval_weights(w: Dict[str, float]) -> Tuple[float, float, float]:
        score = w["dual"] * z_dual
        if z_prag is not None and w["prag"] != 0.0:
            score = score + w["prag"] * z_prag
        if z_c2c is not None and w["c2c"] != 0.0:
            score = score + w["c2c"] * z_c2c
        if z_pop is not None and w["pop"] != 0.0:
            score = score + w["pop"] * z_pop
        r20, mrr = _fast_recall_mrr_at_20(score, gt_t, k=20)
        return r20 + 0.05 * mrr, r20, mrr

    best_obj, best_r20, best_mrr = eval_weights(best_w)
    logger.info(
        "[Calibrate] Initial weights=%s -> OOF Recall@20=%.4f, MRR@20=%.4f",
        best_w,
        best_r20,
        best_mrr,
    )

    coarse_grid = [0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.35, 0.50, 0.70, 1.00]
    active_keys = [
        k
        for k, tensor in [("prag", z_prag), ("c2c", z_c2c), ("pop", z_pop)]
        if tensor is not None
    ]

    # Coordinate sweep (2 passes: coarse grid, then local fine refinement)
    for _pass in range(2):
        improved = False
        for key in active_keys:
            cur_val = best_w[key]
            if _pass == 0:
                candidates = coarse_grid
            else:
                candidates = sorted(
                    {
                        round(max(0.0, cur_val + delta), 3)
                        for delta in (-0.08, -0.05, -0.02, 0.0, 0.02, 0.05, 0.08)
                    }
                )
            for cand_v in candidates:
                trial = dict(best_w)
                trial[key] = float(cand_v)
                obj, r20, mrr = eval_weights(trial)
                if obj > best_obj + 1e-6:
                    best_obj, best_r20, best_mrr = obj, r20, mrr
                    best_w = trial
                    improved = True
        if _pass == 0 and not improved:
            continue

    logger.info(
        "[Calibrate] Tuned weights=%s -> OOF Recall@20=%.4f, MRR@20=%.4f",
        best_w,
        best_r20,
        best_mrr,
    )
    return best_w
