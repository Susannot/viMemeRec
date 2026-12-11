"""Frozen Vietnamese text embedding extraction (BAAI/bge-m3) cached by text SHA-256."""

from __future__ import annotations

import gc
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import torch

from vimemerec.config import model_slug
from vimemerec.data.schemas import normalize_text
from vimemerec.features.image_utils import select_torch_dtype_and_device
from vimemerec.utils.io import ensure_dir, load_json, save_json, sha256_text
from vimemerec.utils.logging import get_logger

logger = get_logger(__name__)


def text_cache_paths(cache_dir: str | Path, model_name: str) -> Tuple[Path, Path]:
    slug = model_slug(model_name)
    cdir = Path(cache_dir)
    return cdir / f"text_{slug}.npy", cdir / f"text_{slug}_index.json"


def extract_text_embeddings(
    texts: Iterable[str],
    cache_dir: str | Path,
    model_name: str = "BAAI/bge-m3",
    batch_size: int = 128,
) -> Tuple[Path, Path]:
    """Encode unique non-empty normalized texts via BGE-M3 and cache as fp16 .npy."""
    npy_path, idx_path = text_cache_paths(cache_dir, model_name)
    existing_vecs: Optional[np.ndarray] = None
    key_to_idx: Dict[str, int] = {}
    if npy_path.exists() and idx_path.exists():
        vecs = np.load(npy_path)
        idx = {str(k): int(v) for k, v in load_json(idx_path).items()}
        if len(vecs) == len(idx):
            existing_vecs = vecs
            key_to_idx = idx

    sha_to_text: Dict[str, str] = {}
    for raw in texts:
        norm = normalize_text(raw)
        if not norm:
            continue
        h = sha256_text(norm)
        if h not in key_to_idx and h not in sha_to_text:
            sha_to_text[h] = norm

    pending_shas = sorted(sha_to_text.keys())
    logger.info(
        "[Text:%s] cached=%d, pending=%d",
        model_name,
        len(key_to_idx),
        len(pending_shas),
    )
    if not pending_shas:
        return npy_path, idx_path

    from sentence_transformers import SentenceTransformer

    device, dtype = select_torch_dtype_and_device()
    try:
        model = SentenceTransformer(
            model_name,
            device=device,
            model_kwargs={"dtype": dtype} if device == "cuda" else {},
        )
    except TypeError:
        model = SentenceTransformer(model_name, device=device)

    pending_texts = [sha_to_text[h] for h in pending_shas]
    try:
        emb = model.encode(
            pending_texts,
            batch_size=batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=True,
        ).astype(np.float16)
    finally:
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    base_idx = len(existing_vecs) if existing_vecs is not None else 0
    for offset, h in enumerate(pending_shas):
        key_to_idx[h] = base_idx + offset

    merged = (
        np.concatenate([existing_vecs, emb], axis=0)
        if existing_vecs is not None and len(existing_vecs) > 0
        else emb
    )
    ensure_dir(npy_path.parent)
    tmp_npy = npy_path.with_suffix(".tmp.npy")
    np.save(tmp_npy, merged.astype(np.float16))
    tmp_npy.replace(npy_path)
    save_json(key_to_idx, idx_path)

    logger.info("[Text] Finished caching %d unique texts -> %s", len(key_to_idx), npy_path)
    return npy_path, idx_path
