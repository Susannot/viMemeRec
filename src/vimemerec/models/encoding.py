"""Shared batched inference helpers for PragmaticDualEncoder evaluation and test prediction."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from vimemerec.models.dual_encoder import PragmaticDualEncoder


def move_batch_to_device(batch: Dict[str, Any], device: torch.device) -> Dict[str, Any]:
    return {
        k: v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v
        for k, v in batch.items()
    }


def predict_dual_and_prag(
    model: PragmaticDualEncoder,
    loader: DataLoader,
    catalog_tensors_dev: Dict[str, torch.Tensor],
    device: torch.device,
    amp_dtype: torch.dtype,
    use_amp: bool,
) -> Tuple[np.ndarray, Optional[Dict[str, np.ndarray]], np.ndarray]:
    """Compute dual-encoder logits, optional pragmatic probabilities, and context embeddings."""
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
        for batch in loader:
            batch_dev = move_batch_to_device(batch, device)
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


def encode_contexts(
    model: PragmaticDualEncoder,
    loader: DataLoader,
    device: torch.device,
    amp_dtype: torch.dtype,
    use_amp: bool,
) -> np.ndarray:
    """Encode context batches into L2-normalized dual-encoder context embeddings."""
    model.eval()
    all_e_ctx: List[np.ndarray] = []
    with torch.inference_mode():
        for batch in loader:
            batch_dev = move_batch_to_device(batch, device)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                ctx_out = model.encode_context(batch_dev)
            all_e_ctx.append(ctx_out["e_ctx"].float().cpu().numpy())
    return np.concatenate(all_e_ctx, axis=0).astype(np.float32)
