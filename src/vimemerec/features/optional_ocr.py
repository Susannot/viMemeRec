"""Optional extension hook for OCR / VLM caption extraction (ablation plugin).

Usage:
    This module is intentionally decoupled from the core Dual-Encoder so you can run
    an optional OCR/caption ablation without changing model training code.
    Extracted texts are cached as JSONL keyed by image sha256 (`{"sha256": ..., "ocr_text": ...}`),
    and can then be encoded via `extract_text_embeddings` or appended to context/meme text fields.
"""

from __future__ import annotations

import gc
import json
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence

import torch
from tqdm import tqdm

from vimemerec.features.image_utils import load_rgb_image, select_torch_dtype_and_device
from vimemerec.utils.io import ensure_dir
from vimemerec.utils.logging import get_logger

logger = get_logger(__name__)


def load_optional_ocr_cache(cache_path: str | Path) -> Dict[str, str]:
    p = Path(cache_path)
    if not p.exists():
        return {}
    out: Dict[str, str] = {}
    with p.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            out[str(row["sha256"])] = str(row.get("ocr_text", ""))
    return out


def extract_optional_ocr(
    items: Sequence[Dict[str, Any]],
    byte_loader: Callable[[Dict[str, Any]], bytes],
    cache_dir: str | Path,
    backend: str = "qwen25vl",
    model_name: str = "Qwen/Qwen2.5-VL-3B-Instruct",
    max_new_tokens: int = 96,
    limit: Optional[int] = None,
) -> Path:
    """Extract optional OCR + brief Vietnamese meme description keyed by image sha256."""
    out_path = ensure_dir(cache_dir) / f"optional_ocr_{backend}.jsonl"
    existing = load_optional_ocr_cache(out_path)

    unique_items: List[Dict[str, Any]] = []
    seen: set[str] = set()
    for it in items:
        s = str(it["sha256"])
        if s not in seen:
            seen.add(s)
            unique_items.append(it)
    if limit is not None and limit > 0:
        unique_items = unique_items[:limit]

    pending = [it for it in unique_items if str(it["sha256"]) not in existing]
    logger.info("[OptionalOCR:%s] cached=%d, pending=%d", backend, len(existing), len(pending))
    if not pending:
        return out_path

    if backend == "paddleocr":
        try:
            from paddleocr import PaddleOCR
            import numpy as np
        except ImportError as err:
            raise ImportError(
                "paddleocr is not installed. Run `pip install paddleocr paddlepaddle` first."
            ) from err

        ocr = PaddleOCR(use_angle_cls=True, lang="vi", show_log=False)
        with out_path.open("a", encoding="utf-8") as f:
            for it in tqdm(pending, desc="PaddleOCR"):
                pil_img = load_rgb_image(byte_loader(it), max_size=768)
                res = ocr.ocr(np.array(pil_img), cls=True)
                lines: List[str] = []
                for block in res or []:
                    for entry in block or []:
                        if len(entry) >= 2 and entry[1]:
                            lines.append(str(entry[1][0]))
                rec = {"sha256": str(it["sha256"]), "ocr_text": " ".join(lines).strip()}
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        return out_path

    if backend != "qwen25vl":
        raise ValueError(f"Unsupported optional OCR backend: {backend!r}")

    from transformers import AutoModelForImageTextToText, AutoProcessor

    device, dtype = select_torch_dtype_and_device()
    processor = AutoProcessor.from_pretrained(model_name)
    try:
        model = AutoModelForImageTextToText.from_pretrained(model_name, dtype=dtype).to(device)
    except TypeError:
        model = AutoModelForImageTextToText.from_pretrained(model_name, torch_dtype=dtype).to(device)
    model.eval()

    prompt = (
        "Read all Vietnamese/English text visible in this image verbatim, "
        "then briefly describe the emotion or reaction in Vietnamese (max 25 words)."
    )

    try:
        with out_path.open("a", encoding="utf-8") as f:
            for it in tqdm(pending, desc="Qwen2.5-VL OCR"):
                pil_img = load_rgb_image(byte_loader(it), max_size=512)
                messages = [
                    {
                        "role": "user",
                        "content": [
                            {"type": "image", "image": pil_img},
                            {"type": "text", "text": prompt},
                        ],
                    }
                ]
                text_in = processor.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True
                )
                inputs = processor(text=[text_in], images=[pil_img], return_tensors="pt").to(device)
                with torch.inference_mode():
                    gen_ids = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
                trimmed = gen_ids[:, inputs["input_ids"].shape[1] :]
                out_text = processor.batch_decode(trimmed, skip_special_tokens=True)[0].strip()
                rec = {"sha256": str(it["sha256"]), "ocr_text": out_text}
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    finally:
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return out_path
