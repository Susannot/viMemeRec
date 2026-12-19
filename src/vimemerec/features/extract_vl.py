"""Frozen VLM multimodal embedding extraction (Qwen3-VL-Embedding-8B/2B) with atomic Drive resume."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from vimemerec.features.cache import (
    dedup_media_items,
    from_pretrained_with_dtype,
    load_embedding_cache,
    release_gpu_memory,
    run_batched_extraction,
    vl_cache_paths,
)
from vimemerec.features.image_utils import load_rgb_image
from vimemerec.utils.device import (
    get_gpu_vram_gb,
    recommended_vl_batch_size,
    select_torch_dtype_and_device,
)
from vimemerec.utils.logging import get_logger

logger = get_logger(__name__)


def _l2_normalize_truncate(arr: np.ndarray, mrl_dim: int) -> np.ndarray:
    arr = np.asarray(arr, dtype=np.float32)
    if mrl_dim > 0 and arr.shape[1] > mrl_dim:
        arr = arr[:, :mrl_dim]
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms = np.maximum(norms, 1e-8)
    return (arr / norms).astype(np.float16)


def _load_vl_backend(model_name: str, device: str, dtype: Any, mrl_dim: int):
    """Load SentenceTransformer multimodal backend with VRAM-safe fallback to raw transformers."""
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
            # Older transformers/sentence-transformers uses torch_dtype or lacks truncate_dim.
            # Never fall back to bare float32 without dtype on 8B models (would OOM 16-24 GB GPUs).
            st_model = SentenceTransformer(
                model_name,
                model_kwargs={"torch_dtype": dtype},
                **kwargs,
            )
        logger.info("Loaded %s via SentenceTransformer (dtype=%s)", model_name, dtype)
        return ("sentence_transformers", st_model)
    except Exception as st_err:
        release_gpu_memory()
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
    model = from_pretrained_with_dtype(
        model_cls,
        model_name,
        dtype,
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
    strategies: List[Tuple[Any, Dict[str, Any]]] = [
        (pil_batch, {"prompt": prompt}),
        ([{"image": img, "text": prompt} for img in pil_batch], {}),
        (
            [
                [{"role": "user", "content": [{"type": "image", "image": img}, {"type": "text", "text": prompt}]}]
                for img in pil_batch
            ],
            {},
        ),
    ]
    last_err: Optional[Exception] = None
    vecs: Any = None
    for inputs, extra_kwargs in strategies:
        try:
            vecs = st_model.encode(
                inputs,
                batch_size=len(pil_batch),
                normalize_embeddings=False,
                convert_to_numpy=True,
                show_progress_bar=False,
                **extra_kwargs,
            )
            break
        except Exception as err:
            last_err = err
    if vecs is None:
        assert last_err is not None
        raise last_err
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
    exclude_keys: Optional[set[str]] = None,
) -> Tuple[Path, Path]:
    """Extract and atomically cache VLM embeddings keyed by item['sha256']."""
    npy_path, idx_path = vl_cache_paths(cache_dir, model_name, role_tag, mrl_dim)
    existing_vecs, key_to_idx = load_embedding_cache(npy_path, idx_path)

    unique_items = dedup_media_items(items, limit=limit, exclude_keys=exclude_keys)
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

    def _encode_chunk(batch_items: Sequence[Dict[str, Any]]) -> np.ndarray:
        pil_batch = [load_rgb_image(byte_loader(it), max_size=max_image_size) for it in batch_items]
        if backend_type == "sentence_transformers":
            return _encode_batch_st(backend_obj, pil_batch, prompt=prompt, mrl_dim=mrl_dim)
        return _encode_batch_transformers(
            backend_obj[0], backend_obj[1], pil_batch, prompt=prompt, mrl_dim=mrl_dim, device=device
        )

    try:
        run_batched_extraction(
            pending=pending,
            batch_size=bs,
            desc=f"VL[{role_tag}]",
            encode_batch_fn=_encode_chunk,
            existing_vecs=existing_vecs,
            key_to_idx=key_to_idx,
            npy_path=npy_path,
            idx_path=idx_path,
            checkpoint_every=checkpoint_every,
            default_dim=mrl_dim,
        )
    finally:
        backend_obj = None
        release_gpu_memory()

    logger.info("[VL:%s] Finished caching %d embeddings -> %s", role_tag, len(key_to_idx), npy_path)
    return npy_path, idx_path
