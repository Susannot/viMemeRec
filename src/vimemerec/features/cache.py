"""Shared embedding cache paths, crash-resilient atomic I/O, batched extraction, and EmbeddingStores."""

from __future__ import annotations

import gc
import json
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from tqdm import tqdm

from vimemerec.config import ViMemeConfig, model_slug
from vimemerec.utils.io import ensure_dir, load_json
from vimemerec.utils.logging import get_logger

if TYPE_CHECKING:
    from vimemerec.data.dataset import EmbeddingStore

logger = get_logger(__name__)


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
    """Load cached `.npy` + `_index.json` with automatic slice recovery if interrupted mid-flush."""
    if not (npy_path.exists() and idx_path.exists()):
        return None, {}
    vecs = np.load(npy_path)
    idx = {str(k): int(v) for k, v in load_json(idx_path).items()}
    if len(idx) == len(vecs):
        return vecs, idx
    if len(vecs) > len(idx) and len(idx) > 0 and max(idx.values()) < len(idx):
        logger.warning(
            "Recovering interrupted cache %s (%d vectors vs %d index entries); slicing to %d.",
            npy_path.name,
            len(vecs),
            len(idx),
            len(idx),
        )
        return vecs[: len(idx)], idx
    logger.warning(
        "Cache mismatch at %s (%d vectors vs %d index entries); rebuilding.",
        npy_path,
        len(vecs),
        len(idx),
    )
    return None, {}


def save_embedding_cache_atomic(
    npy_path: Path,
    idx_path: Path,
    vecs: np.ndarray,
    idx: Dict[str, int],
) -> None:
    """Write both temp `.npy` and temp `_index.json` first, then atomically swap them back-to-back."""
    ensure_dir(npy_path.parent)
    tmp_npy = npy_path.with_suffix(".tmp.npy")
    tmp_idx = idx_path.with_suffix(".json.tmp")
    np.save(tmp_npy, vecs.astype(np.float16))
    with tmp_idx.open("w", encoding="utf-8") as f:
        json.dump(idx, f, ensure_ascii=False, indent=2)
    tmp_npy.replace(npy_path)
    tmp_idx.replace(idx_path)


def dedup_media_items(
    items: Sequence[Dict[str, Any]],
    limit: Optional[int] = None,
    exclude_keys: Optional[set[str]] = None,
) -> List[Dict[str, Any]]:
    unique_items: List[Dict[str, Any]] = []
    seen_shas: set[str] = set()
    excluded = exclude_keys or set()
    for it in items:
        s = str(it["sha256"])
        if s not in seen_shas and s not in excluded:
            seen_shas.add(s)
            unique_items.append(it)
    if limit is not None and limit > 0:
        return unique_items[:limit]
    return unique_items


def run_batched_extraction(
    pending: Sequence[Dict[str, Any]],
    batch_size: int,
    desc: str,
    encode_batch_fn: Callable[[Sequence[Dict[str, Any]]], np.ndarray],
    existing_vecs: Optional[np.ndarray],
    key_to_idx: Dict[str, int],
    npy_path: Path,
    idx_path: Path,
    checkpoint_every: int,
    default_dim: int,
) -> None:
    """Run chunked embedding extraction with periodic atomic Drive checkpointing."""
    chunks: List[np.ndarray] = (
        [existing_vecs] if existing_vecs is not None and len(existing_vecs) > 0 else []
    )
    new_since_ckpt = 0

    for start in tqdm(range(0, len(pending), batch_size), desc=desc, unit="batch"):
        batch_items = pending[start : start + batch_size]
        emb = encode_batch_fn(batch_items)

        base_idx = sum(len(c) for c in chunks)
        for offset, it in enumerate(batch_items):
            key_to_idx[str(it["sha256"])] = base_idx + offset
        chunks.append(emb)
        new_since_ckpt += len(batch_items)

        if new_since_ckpt >= checkpoint_every:
            merged = np.concatenate(chunks, axis=0)
            save_embedding_cache_atomic(npy_path, idx_path, merged, key_to_idx)
            chunks = [merged]
            new_since_ckpt = 0

    if new_since_ckpt > 0 or not npy_path.exists():
        merged = (
            np.concatenate(chunks, axis=0)
            if chunks
            else np.zeros((0, default_dim), dtype=np.float16)
        )
        save_embedding_cache_atomic(npy_path, idx_path, merged, key_to_idx)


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


@dataclass
class EmbeddingStores:
    """Typed bundle of cached multimodal embedding stores."""

    vl_ctx: "EmbeddingStore"
    vl_meme: "EmbeddingStore"
    siglip: "EmbeddingStore"
    text: "EmbeddingStore"

    def with_test_overlays(
        self,
        vl_ctx_ext: Optional["EmbeddingStore"] = None,
        siglip_ext: Optional["EmbeddingStore"] = None,
        text_ext: Optional["EmbeddingStore"] = None,
    ) -> "EmbeddingStores":
        """Overlay unseen Exam-Day test embeddings in RAM without mutating main Drive cache."""
        return EmbeddingStores(
            vl_ctx=self.vl_ctx.merge_overlay(vl_ctx_ext) if vl_ctx_ext is not None else self.vl_ctx,
            vl_meme=self.vl_meme,
            siglip=self.siglip.merge_overlay(siglip_ext) if siglip_ext is not None else self.siglip,
            text=self.text.merge_overlay(text_ext) if text_ext is not None else self.text,
        )


def load_embedding_stores(cfg: ViMemeConfig) -> EmbeddingStores:
    """Load cached VL (context & meme), SigLIP2, and BGE-M3 embedding stores."""
    from vimemerec.data.dataset import EmbeddingStore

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
    return EmbeddingStores(vl_ctx=vl_ctx, vl_meme=vl_meme, siglip=siglip, text=text)
