"""Frozen VLM multimodal embedding extraction (Qwen3-VL-Embedding-8B/2B) with atomic Drive resume."""

from __future__ import annotations

import gc
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from tqdm import tqdm

from vimemerec.config import model_slug
from vimemerec.features.image_utils import (
    get_gpu_vram_gb,
    load_rgb_image,
    recommended_vl_batch_size,
    select_torch_dtype_and_device,
)
from vimemerec.utils.io import ensure_dir, load_json, save_json
from vimemerec.utils.logging import get_logger

logger = get_logger(__name__)


def _vl_cache_paths(
    cache_dir: str | Path,
    model_name: str,
    role_tag: str,
    mrl_dim: int,
) -> Tuple[Path, Path]:
    slug = model_slug(model_name)
    stem = f"vl_{slug}_{role_tag}_d{mrl_dim}"
    cdir = Path(cache_dir)
    return cdir / f"{stem}.npy", cdir / f"{stem}_index.json"


def _load_existing_cache(npy_path: Path, idx_path: Path) -> Tuple[Optional[np.ndarray], Dict[str, int]]:
    if npy_path.exists() and idx_path.exists():
        vecs = np.load(npy_path)
        idx = {str(k): int(v) for k, v in load_json(idx_path).items()}
        if len(idx) == len(vecs):
            return vecs, idx
    return None, {}


def _save_cache_atomic(npy_path: Path, idx_path: Path, vecs: np.ndarray, idx: Dict[str, int]) -> None:
    ensure_dir(npy_path.parent)
    tmp_npy = npy_path.with_suffix(".tmp.npy")
    np.save(tmp_npy, vecs.astype(np.float16))
    tmp_npy.replace(npy_path)
    save_json(idx, idx_path)


def _l2_normalize_truncate(arr: np.ndarray, mrl_dim: int) -> np.ndarray:
    arr = np.asarray(arr, dtype=np.float32)
    if mrl_dim > 0 and arr.shape[1] > mrl_dim:
        arr = arr[:, :mrl_dim]
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms = np.maximum(norms, 1e-8)
    return (arr / norms).astype(np.float16)


def _load_vl_backend(model_name: str, device: str, dtype: Any, mrl_dim: int):
    """Load SentenceTransformer multimodal backend with clean fallback to raw transformers."""
    try:
        from sentence_transformers import SentenceTransformer

        kwargs: Dict[str, Any] = {
            "device": device,
            "trust_remote_code": True,
        }
        model_kwargs: Dict[str, Any] = {"dtype": dtype, "attn_implementation": "sdpa"}
        try:
            st_model = SentenceTransformer(
                model_name,
                model_kwargs=model_kwargs,
                truncate_dim=mrl_dim if mrl_dim > 0 else None,
                **kwargs,
            )
        except TypeError:
            # Older transformers/sentence-transformers uses torch_dtype or lacks truncate_dim
            model_kwargs_legacy = {"torch_dtype": dtype}
            try:
                st_model = SentenceTransformer(
                    model_name,
                    model_kwargs=model_kwargs_legacy,
                    **kwargs,
                )
            except Exception:
                st_model = SentenceTransformer(model_name, device=device, trust_remote_code=True)
        logger.info("Loaded %s via SentenceTransformer (dtype=%s)", model_name, dtype)
        return ("sentence_transformers", st_model)
    except Exception as st_err:
        logger.warning(
            "SentenceTransformer backend failed for %s (%s); falling back to AutoProcessor + AutoModel",
            model_name,
            st_err,
        )

    import transformers
    from transformers import AutoProcessor

    processor = AutoProcessor.from_pretrained(model_name, trust_remote_code=True)
    model_cls = getattr(transformers, "AutoModelForMultimodalLM", None)
    if model_cls is None:
        model_cls = getattr(transformers, "AutoModelForImageTextToText", transformers.AutoModel)
    try:
        model = model_cls.from_pretrained(
            model_name,
            dtype=dtype,
            trust_remote_code=True,
        ).to(device)
    except TypeError:
        model = model_cls.from_pretrained(
            model_name,
            torch_dtype=dtype,
            trust_remote_code=True,
        ).to(device)
    model.eval()
    logger.info("Loaded %s via transformers fallback (%s)", model_name, model_cls.__name__)
    return ("transformers", (processor, model))


def _encode_batch_st(
    st_model: Any,
    pil_batch: List[Any],
    prompt: str,
    mrl_dim: int,
) -> np.ndarray:
    try:
        vecs = st_model.encode(
            pil_batch,
            prompt=prompt,
            batch_size=len(pil_batch),
            normalize_embeddings=False,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
    except Exception:
        # Structured multimodal dict fallback for SentenceTransformer v5.4+
        structured = [{"image": img, "text": prompt} for img in pil_batch]
        try:
            vecs = st_model.encode(
                structured,
                batch_size=len(pil_batch),
                normalize_embeddings=False,
                convert_to_numpy=True,
                show_progress_bar=False,
            )
        except Exception:
            msgs = [
                [{"role": "user", "content": [{"type": "image", "image": img}, {"type": "text", "text": prompt}]}]
                for img in pil_batch
            ]
            vecs = st_model.encode(
                msgs,
                batch_size=len(pil_batch),
                normalize_embeddings=False,
                convert_to_numpy=True,
                show_progress_bar=False,
            )
    return _l2_normalize_truncate(np.asarray(vecs), mrl_dim)


def _encode_batch_transformers(
    processor: Any,
    model: Any,
    pil_batch: List[Any],
    prompt: str,
    mrl_dim: int,
    device: str,
) -> np.ndarray:
    conversations = [
        [
            {"role": "system", "content": [{"type": "text", "text": prompt}]},
            {"role": "user", "content": [{"type": "image", "image": img}]},
        ]
        for img in pil_batch
    ]
    texts = [
        processor.apply_chat_template(conv, tokenize=False, add_generation_prompt=True)
        for conv in conversations
    ]
    if hasattr(processor, "tokenizer") and getattr(processor.tokenizer, "padding_side", None) != "left":
        processor.tokenizer.padding_side = "left"
    inputs = processor(
        text=texts,
        images=pil_batch,
        padding=True,
        return_tensors="pt",
    ).to(device)
    with torch.inference_mode():
        outputs = model(**inputs, output_hidden_states=True, return_dict=True)
        if hasattr(outputs, "hidden_states") and outputs.hidden_states is not None:
            hidden = outputs.hidden_states[-1]
        else:
            hidden = outputs.last_hidden_state
        # Left-padded sequence: last non-padding token is at index -1
        attn = inputs.get("attention_mask")
        if attn is not None and getattr(processor.tokenizer, "padding_side", "left") == "right":
            last_idx = attn.sum(dim=1) - 1
            pooled = hidden[torch.arange(hidden.size(0), device=hidden.device), last_idx]
        else:
            pooled = hidden[:, -1, :]
    return _l2_normalize_truncate(pooled.float().cpu().numpy(), mrl_dim)


def extract_vl_embeddings(
    items: Sequence[Dict[str, Any]],
    byte_loader: Callable[[Dict[str, Any]], bytes],
    cache_dir: str | Path,
    model_name: str,
    mrl_dim: int = 2048,
    max_image_size: int = 384,
    prompt: str = "Represent this image for retrieval.",
    role_tag: str = "context",
    batch_size: Optional[int] = None,
    checkpoint_every: int = 500,
    limit: Optional[int] = None,
) -> Tuple[Path, Path]:
    """Extract and atomically cache VLM embeddings keyed by item['sha256']."""
    npy_path, idx_path = _vl_cache_paths(cache_dir, model_name, role_tag, mrl_dim)
    existing_vecs, key_to_idx = _load_existing_cache(npy_path, idx_path)

    # Deduplicate input items by sha256 while preserving deterministic order
    unique_items: List[Dict[str, Any]] = []
    seen_shas: set[str] = set()
    for it in items:
        s = str(it["sha256"])
        if s not in seen_shas:
            seen_shas.add(s)
            unique_items.append(it)

    if limit is not None and limit > 0:
        unique_items = unique_items[:limit]

    pending = [it for it in unique_items if str(it["sha256"]) not in key_to_idx]
    logger.info(
        "[VL:%s] total=%d, cached=%d, pending=%d (model=%s, mrl_dim=%d)",
        role_tag,
        len(unique_items),
        len(unique_items) - len(pending),
        len(pending),
        model_name,
        mrl_dim,
    )
    if not pending:
        return npy_path, idx_path

    device, dtype = select_torch_dtype_and_device()
    vram_gb = get_gpu_vram_gb()
    bs = int(batch_size) if batch_size is not None else recommended_vl_batch_size(vram_gb, model_name)
    if device == "cuda" and dtype == torch.float16 and "8b" in model_name.lower():
        logger.warning(
            "Running 8B model in float16 on %.1f GB GPU (T4 fallback). "
            "L4/A100 with bfloat16 is recommended if OOM or numerical issues occur.",
            vram_gb,
        )

    backend_type, backend_obj = _load_vl_backend(model_name, device=device, dtype=dtype, mrl_dim=mrl_dim)

    chunks: List[np.ndarray] = [existing_vecs] if existing_vecs is not None and len(existing_vecs) > 0 else []
    new_since_ckpt = 0

    try:
        for start in tqdm(range(0, len(pending), bs), desc=f"VL[{role_tag}]", unit="batch"):
            batch_items = pending[start : start + bs]
            pil_batch = [
                load_rgb_image(byte_loader(it), max_size=max_image_size)
                for it in batch_items
            ]
            if backend_type == "sentence_transformers":
                emb = _encode_batch_st(backend_obj, pil_batch, prompt=prompt, mrl_dim=mrl_dim)
            else:
                proc, mdl = backend_obj
                emb = _encode_batch_transformers(
                    proc, mdl, pil_batch, prompt=prompt, mrl_dim=mrl_dim, device=device
                )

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
            merged = np.concatenate(chunks, axis=0) if chunks else np.zeros((0, mrl_dim), dtype=np.float16)
            _save_cache_atomic(npy_path, idx_path, merged, key_to_idx)
    finally:
        del backend_obj
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    logger.info("[VL:%s] Finished caching %d embeddings -> %s", role_tag, len(key_to_idx), npy_path)
    return npy_path, idx_path
