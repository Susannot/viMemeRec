"""Frozen SigLIP2 image feature extraction with atomic resume."""

from __future__ import annotations

import gc
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from tqdm import tqdm

from vimemerec.config import model_slug
from vimemerec.features.image_utils import load_rgb_image, select_torch_dtype_and_device
from vimemerec.utils.io import ensure_dir, load_json, save_json
from vimemerec.utils.logging import get_logger

logger = get_logger(__name__)


def siglip_cache_paths(cache_dir: str | Path, model_name: str) -> Tuple[Path, Path]:
    slug = model_slug(model_name)
    cdir = Path(cache_dir)
    return cdir / f"siglip2_{slug}.npy", cdir / f"siglip2_{slug}_index.json"


def _save_cache_atomic(npy_path: Path, idx_path: Path, vecs: np.ndarray, idx: Dict[str, int]) -> None:
    ensure_dir(npy_path.parent)
    tmp_npy = npy_path.with_suffix(".tmp.npy")
    np.save(tmp_npy, vecs.astype(np.float16))
    tmp_npy.replace(npy_path)
    save_json(idx, idx_path)


def extract_siglip2_embeddings(
    items: Sequence[Dict[str, Any]],
    byte_loader: Callable[[Dict[str, Any]], bytes],
    cache_dir: str | Path,
    model_name: str = "google/siglip2-so400m-patch14-384",
    batch_size: int = 64,
    checkpoint_every: int = 1000,
    limit: Optional[int] = None,
) -> Tuple[Path, Path]:
    """Extract and atomically cache L2-normalized SigLIP2 embeddings keyed by sha256."""
    npy_path, idx_path = siglip_cache_paths(cache_dir, model_name)
    existing_vecs: Optional[np.ndarray] = None
    key_to_idx: Dict[str, int] = {}
    if npy_path.exists() and idx_path.exists():
        vecs = np.load(npy_path)
        idx = {str(k): int(v) for k, v in load_json(idx_path).items()}
        if len(vecs) == len(idx):
            existing_vecs = vecs
            key_to_idx = idx

    unique_items: List[Dict[str, Any]] = []
    seen: set[str] = set()
    for it in items:
        s = str(it["sha256"])
        if s not in seen:
            seen.add(s)
            unique_items.append(it)
    if limit is not None and limit > 0:
        unique_items = unique_items[:limit]

    pending = [it for it in unique_items if str(it["sha256"]) not in key_to_idx]
    logger.info(
        "[SigLIP2] total=%d, cached=%d, pending=%d (model=%s)",
        len(unique_items),
        len(unique_items) - len(pending),
        len(pending),
        model_name,
    )
    if not pending:
        return npy_path, idx_path

    from transformers import AutoModel, AutoProcessor

    device, dtype = select_torch_dtype_and_device()
    processor = AutoProcessor.from_pretrained(model_name)
    try:
        model = AutoModel.from_pretrained(model_name, dtype=dtype).to(device)
    except TypeError:
        model = AutoModel.from_pretrained(model_name, torch_dtype=dtype).to(device)
    model.eval()

    chunks: List[np.ndarray] = [existing_vecs] if existing_vecs is not None and len(existing_vecs) > 0 else []
    new_since_ckpt = 0

    try:
        for start in tqdm(range(0, len(pending), batch_size), desc="SigLIP2", unit="batch"):
            batch_items = pending[start : start + batch_size]
            pil_batch = [load_rgb_image(byte_loader(it)) for it in batch_items]
            inputs = processor(images=pil_batch, return_tensors="pt").to(device)
            if device == "cuda":
                inputs = {
                    k: v.to(dtype=dtype) if v.is_floating_point() else v
                    for k, v in inputs.items()
                }
            with torch.inference_mode():
                feats = model.get_image_features(**inputs)
                if not isinstance(feats, torch.Tensor):
                    feats = getattr(feats, "pooler_output", feats[0])
                feats = feats.float()
                feats = feats / feats.norm(dim=-1, keepdim=True).clamp(min=1e-8)
                emb = feats.cpu().numpy().astype(np.float16)

            base_idx = sum(len(c) for c in chunks)
            for offset, it in enumerate(batch_items):
                key_to_idx[str(it["sha256"])] = base_idx + offset
            chunks.append(emb)
            new_since_ckpt += len(batch_items)

            if new_since_ckpt >= checkpoint_every:
                merged = np.concatenate(chunks, axis=0)
                _save_cache_atomic(npy_path, idx_path, merged, key_to_idx)
                chunks = [merged]
                new_since_ckpt = 0

        if new_since_ckpt > 0 or not npy_path.exists():
            merged = np.concatenate(chunks, axis=0)
            _save_cache_atomic(npy_path, idx_path, merged, key_to_idx)
    finally:
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    logger.info("[SigLIP2] Finished caching %d embeddings -> %s", len(key_to_idx), npy_path)
    return npy_path, idx_path
