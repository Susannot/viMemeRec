"""CUDA/CPU device selection, VRAM inspection, and VLM batch-size heuristics."""

from __future__ import annotations

from typing import Any, Tuple


def select_torch_dtype_and_device() -> Tuple[str, Any]:
    """Select CUDA/CPU device and optimal dtype (bfloat16 on L4/A100/G4, float16 on T4)."""
    import torch

    if not torch.cuda.is_available():
        return "cpu", torch.float32
    if hasattr(torch.cuda, "is_bf16_supported") and torch.cuda.is_bf16_supported():
        return "cuda", torch.bfloat16
    return "cuda", torch.float16


def get_gpu_vram_gb() -> float:
    """Return GPU total VRAM in GB, or 0.0 on CPU."""
    import torch

    if not torch.cuda.is_available():
        return 0.0
    props = torch.cuda.get_device_properties(0)
    return float(props.total_memory) / (1024.0 ** 3)


def recommended_vl_batch_size(vram_gb: float, model_name: str) -> int:
    """Choose safe batch size for Qwen3-VL-Embedding based on GPU memory and model size."""
    is_large = "8b" in model_name.lower() or "7b" in model_name.lower()
    if vram_gb <= 0.0:
        return 2 if is_large else 4
    if is_large:
        if vram_gb >= 36.0:
            return 16  # A100 40/80GB, G4 96GB
        if vram_gb >= 20.0:
            return 4   # L4 24GB
        return 2       # T4 16GB fallback
    if vram_gb >= 20.0:
        return 32
    return 16
