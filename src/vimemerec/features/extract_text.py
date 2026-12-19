"""Frozen Vietnamese text embedding extraction (BAAI/bge-m3) cached by text SHA-256."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterable, Optional, Tuple

import numpy as np

from vimemerec.data.schemas import normalize_text
from vimemerec.features.cache import (
    load_embedding_cache,
    release_gpu_memory,
    save_embedding_cache_atomic,
    text_cache_paths,
)
from vimemerec.utils.device import select_torch_dtype_and_device
from vimemerec.utils.io import sha256_text
from vimemerec.utils.logging import get_logger

logger = get_logger(__name__)


def extract_text_embeddings(
    texts: Iterable[str],
    cache_dir: str | Path,
    model_name: str = "BAAI/bge-m3",
    batch_size: int = 128,
    exclude_keys: Optional[set[str]] = None,
) -> Tuple[Path, Path]:
    """Encode unique non-empty normalized texts via BGE-M3 and cache as fp16 .npy."""
    npy_path, idx_path = text_cache_paths(cache_dir, model_name)
    existing_vecs, key_to_idx = load_embedding_cache(npy_path, idx_path)
    excluded = exclude_keys or set()

    sha_to_text: Dict[str, str] = {}
    for raw in texts:
        norm = normalize_text(raw)
        if not norm:
            continue
        h = sha256_text(norm)
        if h not in key_to_idx and h not in excluded and h not in sha_to_text:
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
        try:
            model = SentenceTransformer(
                model_name,
                device=device,
                model_kwargs={"torch_dtype": dtype} if device == "cuda" else {},
            )
        except Exception:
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
        model = None
        release_gpu_memory()

    base_idx = len(existing_vecs) if existing_vecs is not None else 0
    for offset, h in enumerate(pending_shas):
        key_to_idx[h] = base_idx + offset

    merged = (
        np.concatenate([existing_vecs, emb], axis=0)
        if existing_vecs is not None and len(existing_vecs) > 0
        else emb
    )
    save_embedding_cache_atomic(npy_path, idx_path, merged, key_to_idx)

    logger.info("[Text] Finished caching %d unique texts -> %s", len(key_to_idx), npy_path)
    return npy_path, idx_path
