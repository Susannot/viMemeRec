"""Schemas, label vocabularies, text/OCR normalization, and context structural helpers."""

from __future__ import annotations

import math
import re
import unicodedata
from typing import Any, Dict, List, Optional, Sequence

from vimemerec.utils.io import sha256_text

TARGET_LABELS: List[str] = [
    "entity_in_context",
    "post_author",
    "parent_author",
    "general_audience",
    "unclear",
]

STANCE_LABELS: List[str] = [
    "neutral",
    "mock",
    "support",
    "oppose",
    "unclear",
]

FUNCTION_LABELS: List[str] = [
    "humor",
    "reaction",
    "mockery",
    "agreement",
    "disagreement",
    "other",
    "information",
    "advice",
    "unclear",
]

CTX_REQ_LABELS: List[str] = [
    "root_needed",
    "full_thread_needed",
    "image_only",
    "parent_needed",
    "unclear",
]

TARGET_TO_IDX = {lbl: idx for idx, lbl in enumerate(TARGET_LABELS)}
STANCE_TO_IDX = {lbl: idx for idx, lbl in enumerate(STANCE_LABELS)}
FUNCTION_TO_IDX = {lbl: idx for idx, lbl in enumerate(FUNCTION_LABELS)}
CTX_REQ_TO_IDX = {lbl: idx for idx, lbl in enumerate(CTX_REQ_LABELS)}

EXT_VOCAB: List[str] = [".jpg", ".png", ".gif", ".webp"]
EXT_TO_IDX = {ext: idx for idx, ext in enumerate(EXT_VOCAB)}

STRUCT_FEAT_DIM: int = 8

_WHITESPACE_RE = re.compile(r"\s+")


def normalize_text(text: Optional[str]) -> str:
    """Apply NFC Unicode normalization and collapse redundant whitespace."""
    if text is None:
        return ""
    norm = unicodedata.normalize("NFC", str(text))
    norm = _WHITESPACE_RE.sub(" ", norm).strip()
    return norm


def extract_text_field(val: Any) -> str:
    """Safely extract text from string, None, NaN, list of strings, or nested dict."""
    if val is None:
        return ""
    if isinstance(val, float) and math.isnan(val):
        return ""
    if isinstance(val, dict):
        for k in ("text", "content", "caption", "value"):
            inner = val.get(k)
            if inner is not None:
                return extract_text_field(inner)
        return ""
    if isinstance(val, (list, tuple)):
        parts = [extract_text_field(x) for x in val]
        return normalize_text(" ".join(p for p in parts if p))
    return normalize_text(str(val))


def merge_text_and_ocr(text: str, ocr_text: str) -> str:
    """Append optional OCR text to context text without duplicating already-present substrings."""
    clean_txt = normalize_text(text)
    clean_ocr = normalize_text(ocr_text)
    if not clean_ocr:
        return clean_txt
    if not clean_txt:
        return f"[OCR] {clean_ocr}"
    if clean_ocr.lower() in clean_txt.lower():
        return clean_txt
    return f"{clean_txt} [OCR] {clean_ocr}"


def normalize_ext(ext: str) -> str:
    lower = ext.lower().strip()
    if lower == ".jpeg":
        return ".jpg"
    return lower if lower in EXT_TO_IDX else ".jpg"


def build_thread_id(
    root_text: str,
    root_img_shas: Sequence[str] | str,
    parent_text: str = "",
    parent_img_shas: Sequence[str] | str = (),
    fallback_id: str = "",
) -> str:
    """Build deterministic thread identifier without colliding root-less contexts into one thread."""
    r_list = [root_img_shas] if isinstance(root_img_shas, str) else list(root_img_shas)
    p_list = [parent_img_shas] if isinstance(parent_img_shas, str) else list(parent_img_shas)
    r_valid = [s for s in r_list if s]
    p_valid = [s for s in p_list if s]

    if r_valid:
        return f"img:{r_valid[0]}"
    if root_text:
        return f"txt:{sha256_text(root_text)}"
    if p_valid:
        return f"pimg:{p_valid[0]}"
    if parent_text:
        return f"ptxt:{sha256_text(parent_text)}"
    return f"singleton:{fallback_id or '0'}"


def parse_thread_depth(raw_depth: Any, is_reply_to_root: bool) -> float:
    """Parse explicit thread_depth if valid, else infer 1.0 (direct reply to root) or 2.0 (nested)."""
    if raw_depth is not None and raw_depth != "":
        try:
            val = float(raw_depth)
            if not math.isnan(val) and val >= 0.0:
                return val
        except (TypeError, ValueError):
            pass
    return 1.0 if is_reply_to_root else 2.0


def compute_context_flags(
    root_text: str,
    root_img_shas: Sequence[str],
    parent_text: str,
    parent_img_shas: Sequence[str],
    raw_thread_depth: Any = None,
) -> Dict[str, Any]:
    """Compute canonical query-safe structural flags shared across preprocess and inference."""
    r_valid = [s for s in root_img_shas if s]
    p_valid = [s for s in parent_img_shas if s]
    has_root_text = len(root_text) > 0
    has_root_img = len(r_valid) > 0
    has_parent_text = len(parent_text) > 0
    has_parent_img = len(p_valid) > 0

    same_content = (root_text == parent_text) and (tuple(r_valid) == tuple(p_valid))
    if raw_thread_depth is not None and raw_thread_depth != "":
        depth = parse_thread_depth(raw_thread_depth, same_content)
        is_reply_to_root = same_content or (depth <= 1.0)
    else:
        is_reply_to_root = same_content
        depth = 1.0 if is_reply_to_root else 2.0

    return {
        "has_root_text": has_root_text,
        "has_root_img": has_root_img,
        "has_parent_text": has_parent_text,
        "has_parent_img": has_parent_img,
        "is_reply_to_root": is_reply_to_root,
        "root_len": len(root_text),
        "parent_len": len(parent_text),
        "thread_depth": float(depth),
    }
