"""Schemas, label vocabularies, and text normalization helpers."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from typing import List, Optional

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

_WHITESPACE_RE = re.compile(r"\s+")


def normalize_text(text: Optional[str]) -> str:
    """Apply NFC Unicode normalization and collapse redundant whitespace."""
    if text is None:
        return ""
    norm = unicodedata.normalize("NFC", str(text))
    norm = _WHITESPACE_RE.sub(" ", norm).strip()
    return norm


def normalize_ext(ext: str) -> str:
    lower = ext.lower().strip()
    if lower == ".jpeg":
        return ".jpg"
    return lower if lower in EXT_TO_IDX else ".jpg"


def build_thread_id(root_text: str, root_img_sha: str) -> str:
    """Build deterministic thread identifier from root image SHA-256 or root text SHA-256."""
    if root_img_sha:
        return f"img:{root_img_sha}"
    return f"txt:{sha256_text(root_text)}"


@dataclass
class QueryContext:
    """Query-safe representation of a conversation context (never contains reply or labels)."""

    query_id: str
    root_text: str = ""
    root_images: List[str] = field(default_factory=list)
    parent_text: str = ""
    parent_images: List[str] = field(default_factory=list)
    root_img_sha: str = ""
    parent_img_sha: str = ""
    thread_id: str = ""
