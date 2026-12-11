"""Shared embedding cache paths, atomic persistence, HuggingFace dtype loading, and store utilities."""

from __future__ import annotations

import gc
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from vimemerec.config import ViMemeConfig, model_slug
from vimemerec.data.dataset import EmbeddingStore
from vimemerec.utils.io import ensure_dir, load_json, save_json


def vl_cache_paths(
    cache_dir: str | Path,
    model_name: str,
    role_tag: str,
    mrl_dim: int,
) -> Tuple[Path, Path]:
    slug = model_slug(model_name)
    stem = f"vl_{slug}_{role_tag}_d{mrl_dim}"
    cdir = Path(cache_dir)
    return cdir / f"{stem}.npy", cdir / f"{stem}_index.json"


def siglip_cache_paths(cache_dir: str | Path, model_name: str) -> Tuple[Path, Path]:
    slug = model_slug(model_name)
    cdir = Path(cache_dir)
    return cdir / f"siglip2_{slug}.npy", cdir / f"siglip2_{slug}_index.json"


def text_cache_paths(cache_dir: str | Path, model_name: str) -> Tuple[Path, Path]:
    slug = model_slug(model_name)
    cdir = Path(cache_dir)
    return cdir / f"text_{slug}.npy", cdir / f"text_{slug}_index.json"


def load_embedding_cache(
    npy_path: Path,
    idx_path: Path,
) -> Tuple[Optional[np.ndarray], Dict[str, int]]:
    if npy_path.exists() and idx_path.exists():
        vecs = np.load(npy_path)
        idx = {str(k): int(v) for k, v in load_json(idx_path).items()}
        if len(idx) == len(vecs):
            return vecs, idx
    return None, {}


def save_embedding_cache_atomic(
    npy_path: Path,
    idx_path: Path,
    vecs: np.ndarray,
    idx: Dict[str, int],
) -> None:
    ensure_dir(npy_path.parent)
    tmp_npy = npy_path.with_suffix(".tmp.npy")
    np.save(tmp_npy, vecs.astype(np.float16))
    tmp_npy.replace(npy_path)
    save_json(idx, idx_path)


def dedup_media_items(
    items: Sequence[Dict[str, Any]],
    limit: Optional[int] = None,
) -> List[Dict[str, Any]]:
    unique_items: List[Dict[str, Any]] = []
    seen_shas: set[str] = set()
    for it in items:
        s = str(it["sha256"])
        if s not in seen_shas:
            seen_shas.add(s)
            unique_items.append(it)
    if limit is not None and limit > 0:
        return unique_items[:limit]
    return unique_items


def release_gpu_memory() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def from_pretrained_with_dtype(
    model_cls: Any,
    model_name: str,
    dtype: Any,
    **kwargs: Any,
) -> Any:
    """Load HF model with `dtype` (transformers v5+) or fallback `torch_dtype` (legacy)."""
    try:
        return model_cls.from_pretrained(model_name, dtype=dtype, **kwargs)
    except TypeError:
        return model_cls.from_pretrained(model_name, torch_dtype=dtype, **kwargs)


def load_embedding_stores(cfg: ViMemeConfig) -> Dict[str, EmbeddingStore]:
    """Load cached VL (context & meme), SigLIP2, and BGE-M3 embedding stores."""
    cdir = Path(cfg.paths.cache_dir)
    vl_ctx_npy, vl_ctx_idx = vl_cache_paths(
        cdir, cfg.features.vl_model, "context", cfg.features.vl_mrl_dim
    )
    vl_meme_npy, vl_meme_idx = vl_cache_paths(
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
