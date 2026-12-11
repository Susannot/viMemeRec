"""Full-catalog multi-positive InfoNCE and class-balanced confidence-weighted pragmatic losses."""

from __future__ import annotations

from typing import Dict, List, Optional

import torch
import torch.nn.functional as F


def full_catalog_multipos_infonce(
    logits: torch.Tensor,
    target_meme_ids: torch.Tensor,
    multi_pos_list: Optional[List[List[int]]] = None,
    log_meme_priors: Optional[torch.Tensor] = None,
    logit_adjust_tau: float = 0.0,
) -> torch.Tensor:
    """Compute full-catalog N_memes-way contrastive cross-entropy with multi-positive masking.

    All computations are cast to float32 to prevent fp16 underflow/NaN.
    """
    adj = logits.float()
    if logit_adjust_tau > 0.0 and log_meme_priors is not None:
        adj = adj + float(logit_adjust_tau) * log_meme_priors.float().unsqueeze(0)

    if multi_pos_list is not None:
        adj = adj.clone()
        targets_cpu = target_meme_ids.detach().tolist()
        for row_idx, (gt_id, pos_ids) in enumerate(zip(targets_cpu, multi_pos_list)):
            if len(pos_ids) > 1:
                others = [pid for pid in pos_ids if pid != gt_id and pid >= 0]
                if others:
                    adj[row_idx, others] = -1e9

    return F.cross_entropy(adj, target_meme_ids)


def _soft_cross_entropy(
    logits: torch.Tensor,
    target_probs: torch.Tensor,
    weights: torch.Tensor,
    class_weight: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    log_probs = F.log_softmax(logits.float(), dim=-1)
    tp = target_probs.float()
    if class_weight is not None:
        tp = tp * class_weight.float().unsqueeze(0)
    per_sample = -(tp * log_probs).sum(dim=-1)
    denom = weights.float().sum().clamp(min=1e-6)
    return (per_sample * weights.float()).sum() / denom


def pragmatic_soft_ce_loss(
    pragmatic_logits: Dict[str, torch.Tensor],
    batch: Dict[str, torch.Tensor],
    ctx_req_scale: float = 0.5,
    class_weights: Optional[Dict[str, torch.Tensor]] = None,
) -> torch.Tensor:
    """Class-balanced, confidence-weighted soft cross-entropy over target, stance, function, and ctx_req."""
    w = batch["sample_weight"]
    cw = class_weights or {}
    loss_t = _soft_cross_entropy(
        pragmatic_logits["target"], batch["target_probs"], w, class_weight=cw.get("target")
    )
    loss_s = _soft_cross_entropy(
        pragmatic_logits["stance"], batch["stance_probs"], w, class_weight=cw.get("stance")
    )
    loss_f = _soft_cross_entropy(
        pragmatic_logits["function"], batch["function_probs"], w, class_weight=cw.get("function")
    )

    creq_w = w * batch["has_ctx_req"]
    if float(creq_w.sum().item()) > 0.0:
        loss_c = _soft_cross_entropy(
            pragmatic_logits["ctx_req"],
            batch["ctx_req_probs"],
            creq_w,
            class_weight=cw.get("ctx_req"),
        )
    else:
        loss_c = pragmatic_logits["target"].new_zeros(())
    return loss_t + loss_s + loss_f + float(ctx_req_scale) * loss_c
