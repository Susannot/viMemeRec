"""Safe image loading, visual metadata inspection, and Colab GPU hardware selection."""

from __future__ import annotations

import io
import math
from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union

from PIL import Image

from vimemerec.data.schemas import normalize_ext
from vimemerec.utils.logging import get_logger

logger = get_logger(__name__)


def load_rgb_image(
    data_or_path: Union[bytes, str, Path, Image.Image],
    max_size: Optional[int] = None,
    min_size: int = 64,
    max_aspect_ratio: float = 20.0,
) -> Image.Image:
    """Open image safely, composite alpha onto white, resize, and pad tiny/extreme-aspect images."""
    try:
        if isinstance(data_or_path, Image.Image):
            img = data_or_path
        elif isinstance(data_or_path, (bytes, bytearray)):
            img = Image.open(io.BytesIO(data_or_path))
        else:
            img = Image.open(Path(data_or_path))

        # Extract first frame for animated GIF/WEBP
        if getattr(img, "is_animated", False):
            try:
                img.seek(0)
            except Exception:
                pass

        # Composite transparent regions onto white background so stickers don't turn black
        has_transparency = (
            img.mode in ("RGBA", "LA", "PA")
            or (img.mode == "P" and "transparency" in img.info)
            or ("transparency" in img.info)
        )
        if has_transparency:
            rgba = img.convert("RGBA")
            bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
            bg.paste(rgba, mask=rgba.split()[3])
            rgb = bg.convert("RGB")
        else:
            rgb = img.convert("RGB")
    except Exception as err:
        logger.warning("Failed to decode image (%s); returning %dx%d blank placeholder.", err, min_size, min_size)
        return Image.new("RGB", (min_size, min_size), (255, 255, 255))

    if max_size is not None and max_size > 0 and max(rgb.size) > max_size:
        rgb.thumbnail((max_size, max_size), Image.Resampling.BICUBIC)

    w, h = rgb.size
    target_w = max(w, min_size, int(math.ceil(h / max_aspect_ratio)))
    target_h = max(h, min_size, int(math.ceil(w / max_aspect_ratio)))
    if target_w != w or target_h != h:
        canvas = Image.new("RGB", (target_w, target_h), (255, 255, 255))
        canvas.paste(rgb, ((target_w - w) // 2, (target_h - h) // 2))
        rgb = canvas
    return rgb


def inspect_image_bytes(data: bytes, ext: str) -> Dict[str, Any]:
    """Extract lightweight visual metadata and sprite-sheet heuristic from image bytes."""
    norm_ext = normalize_ext(ext)
    width = 0
    height = 0
    is_gif = norm_ext == ".gif"
    has_alpha = False
    is_sprite_like = False

    try:
        with Image.open(io.BytesIO(data)) as img:
            width, height = img.size
            is_gif = is_gif or bool(getattr(img, "is_animated", False))
            has_alpha = img.mode in ("RGBA", "LA", "PA") or (
                img.mode == "P" and "transparency" in img.info
            )
            if norm_ext == ".png" and has_alpha and width >= 128 and height >= 128:
                # Detect transparent sticker sprite-sheets (common Facebook 3x3 / 4x3 grids)
                rgba = img.convert("RGBA")
                alpha = rgba.getchannel("A")
                # Sample down to 64x64 to quickly check grid-like transparent gutters
                small_a = alpha.resize((64, 64), Image.Resampling.NEAREST)
                raw_a = list(small_a.getdata())
                transparent_ratio = sum(1 for a in raw_a if a < 16) / float(len(raw_a))
                if transparent_ratio >= 0.15:
                    # Check whether middle horizontal/vertical bands contain clear transparent gutters
                    rows_empty = sum(
                        1
                        for r in range(8, 56)
                        if all(raw_a[r * 64 + c] < 16 for c in range(64))
                    )
                    cols_empty = sum(
                        1
                        for c in range(8, 56)
                        if all(raw_a[r * 64 + c] < 16 for r in range(64))
                    )
                    is_sprite_like = (rows_empty >= 2 and cols_empty >= 2) or (
                        transparent_ratio >= 0.30 and max(width, height) >= 240
                    )
    except Exception:
        pass

    aspect_ratio = float(width) / float(max(height, 1)) if width > 0 else 1.0
    return {
        "width": int(width),
        "height": int(height),
        "aspect_ratio": float(aspect_ratio),
        "ext": norm_ext,
        "is_gif": bool(is_gif),
        "has_alpha": bool(has_alpha),
        "is_sprite_like": bool(is_sprite_like),
    }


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
    else:
        if vram_gb >= 20.0:
            return 32
        return 16
