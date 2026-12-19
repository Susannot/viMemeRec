"""I/O helpers, deterministic seeding, SHA-256 hashing, and unified zip/directory media reader."""

from __future__ import annotations

import hashlib
import json
import random
import zipfile
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

_MANIFEST_FILENAMES = (
    "contexts.jsonl",
    "test_contexts.jsonl",
    "test.jsonl",
    "contexts.json",
    "test_contexts.json",
    "test.json",
    "contexts.csv",
    "test_contexts.csv",
    "test.csv",
    "contexts.parquet",
    "test_contexts.parquet",
    "test.parquet",
)


def _is_ignored_archive_entry(name: str) -> bool:
    norm = name.replace("\\", "/")
    if norm.endswith("/") or norm.startswith("__MACOSX/") or "/__MACOSX/" in norm:
        return True
    base = norm.rsplit("/", 1)[-1]
    return base.startswith("._") or base == ".DS_Store"


def seed_everything(seed: int = 42) -> None:
    """Seed Python, NumPy, and PyTorch RNGs and enable deterministic CuDNN kernels."""
    random.seed(seed)
    try:
        import numpy as np

        np.random.seed(seed)
    except ImportError:
        pass
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        if hasattr(torch.backends, "cudnn"):
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
    except ImportError:
        pass


def make_torch_generator(seed: int) -> Any:
    """Create a seeded `torch.Generator` for deterministic DataLoader shuffling."""
    import torch

    gen = torch.Generator()
    gen.manual_seed(int(seed))
    return gen


def ensure_dir(path: str | Path) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: str | Path, chunk_size: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def save_json(obj: Any, path: str | Path, indent: int = 2) -> None:
    out = Path(path)
    ensure_dir(out.parent)
    tmp = out.with_suffix(out.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=indent)
    tmp.replace(out)


def load_json(path: str | Path) -> Any:
    with Path(path).open("r", encoding="utf-8") as f:
        return json.load(f)


class MediaReader:
    """Transparent reader for datasets packaged as a .zip archive or extracted directory."""

    def __init__(self, source_path: str | Path, allow_subdir_unwrap: bool = True):
        self.source_path = Path(source_path)
        if not self.source_path.exists():
            raise FileNotFoundError(f"Dataset path does not exist: {self.source_path}")

        self._allow_subdir_unwrap = bool(allow_subdir_unwrap)
        self._zip: Optional[zipfile.ZipFile] = None
        self._dir_root: Optional[Path] = None
        self._zip_names: Dict[str, str] = {}
        self._dir_basenames: Optional[Dict[str, Optional[Path]]] = None
        self.prefix: str = ""

        if self.source_path.is_file() and self.source_path.suffix.lower() == ".zip":
            self._zip = zipfile.ZipFile(self.source_path, "r")
            names = [n for n in self._zip.namelist() if not _is_ignored_archive_entry(n)]
            self.prefix = self._detect_zip_prefix(names)
            basename_counts: Dict[str, int] = {}
            basename_first: Dict[str, str] = {}
            for full_name in names:
                rel = (
                    full_name[len(self.prefix) :]
                    if self.prefix and full_name.startswith(self.prefix)
                    else full_name
                )
                rel_norm = rel.lstrip("/")
                self._zip_names[rel_norm] = full_name
                self._zip_names[full_name] = full_name
                base = rel_norm.rsplit("/", 1)[-1]
                basename_counts[base] = basename_counts.get(base, 0) + 1
                basename_first.setdefault(base, full_name)
            for base, cnt in basename_counts.items():
                if cnt == 1:
                    self._zip_names[f"__base__/{base}"] = basename_first[base]
        elif self.source_path.is_dir():
            self._dir_root = (
                self._detect_dir_root(self.source_path)
                if self._allow_subdir_unwrap
                else self.source_path
            )
        else:
            raise ValueError(
                f"Unsupported dataset source (expected .zip or directory): {self.source_path}"
            )

    @staticmethod
    def _detect_zip_prefix(names: List[str]) -> str:
        for candidate in names:
            base = candidate.rsplit("/", 1)[-1]
            if base in _MANIFEST_FILENAMES:
                if "/" in candidate:
                    return candidate.rsplit("/", 1)[0] + "/"
                return ""
        top_dirs = {n.split("/", 1)[0] for n in names if "/" in n}
        if len(top_dirs) == 1 and all("/" in n for n in names):
            return next(iter(top_dirs)) + "/"
        return ""

    @staticmethod
    def _detect_dir_root(root: Path) -> Path:
        for fname in _MANIFEST_FILENAMES:
            if (root / fname).is_file():
                return root
        # Only unwrap when the directory contains a single extracted wrapper folder
        visible_entries = [
            p for p in root.iterdir() if not p.name.startswith(".") and p.name != "__MACOSX"
        ]
        if len(visible_entries) == 1 and visible_entries[0].is_dir():
            sub = visible_entries[0]
            for fname in _MANIFEST_FILENAMES:
                if (sub / fname).is_file():
                    return sub
        return root

    def _get_dir_basename_map(self) -> Dict[str, Optional[Path]]:
        if self._dir_basenames is None:
            assert self._dir_root is not None
            mapping: Dict[str, Optional[Path]] = {}
            for p in self._dir_root.rglob("*"):
                if not p.is_file():
                    continue
                rel_str = str(p.relative_to(self._dir_root)).replace("\\", "/")
                if _is_ignored_archive_entry(rel_str):
                    continue
                base = p.name
                if base not in mapping:
                    mapping[base] = p
                else:
                    # Mark ambiguous basename so fallback never guesses wrong file
                    mapping[base] = None
            self._dir_basenames = mapping
        return self._dir_basenames

    def _resolve_zip_key(self, relpath: str) -> Optional[str]:
        norm = relpath.replace("\\", "/").lstrip("./")
        if norm in self._zip_names:
            return self._zip_names[norm]
        if f"media/{norm}" in self._zip_names:
            return self._zip_names[f"media/{norm}"]
        base = norm.rsplit("/", 1)[-1]
        return self._zip_names.get(f"__base__/{base}")

    def _resolve_dir_path(self, relpath: str) -> Optional[Path]:
        assert self._dir_root is not None
        norm = relpath.replace("\\", "/").lstrip("./")
        cand = self._dir_root / norm
        if cand.is_file():
            return cand
        base = Path(norm).name
        cand_media = self._dir_root / "media" / base
        if cand_media.is_file():
            return cand_media
        if not self._allow_subdir_unwrap:
            return None
        return self._get_dir_basename_map().get(base)

    def has_file(self, relpath: str) -> bool:
        if self._zip is not None:
            return self._resolve_zip_key(relpath) is not None
        return self._resolve_dir_path(relpath) is not None

    def read_bytes(self, relpath: str) -> bytes:
        if self._zip is not None:
            key = self._resolve_zip_key(relpath)
            if key is None:
                raise FileNotFoundError(f"File {relpath!r} not found in {self.source_path}")
            return self._zip.read(key)
        p = self._resolve_dir_path(relpath)
        if p is None:
            raise FileNotFoundError(f"File {relpath!r} not found in {self.source_path}")
        return p.read_bytes()

    def read_text(self, relpath: str, encoding: str = "utf-8") -> str:
        return self.read_bytes(relpath).decode(encoding)

    def read_jsonl(self, relpath: str) -> List[Dict[str, Any]]:
        raw = self.read_text(relpath)
        return [json.loads(line) for line in raw.splitlines() if line.strip()]

    def find_first_existing(self, candidates: Iterable[str]) -> Optional[str]:
        for c in candidates:
            if self.has_file(c):
                return c
        return None

    def list_files(self) -> List[str]:
        if self._zip is not None:
            out = []
            for full_name in self._zip.namelist():
                if _is_ignored_archive_entry(full_name):
                    continue
                rel = (
                    full_name[len(self.prefix) :]
                    if self.prefix and full_name.startswith(self.prefix)
                    else full_name
                )
                out.append(rel.lstrip("/"))
            return sorted(out)
        assert self._dir_root is not None
        out_dir_files = []
        for p in self._dir_root.rglob("*"):
            if not p.is_file():
                continue
            rel_str = str(p.relative_to(self._dir_root)).replace("\\", "/")
            if not _is_ignored_archive_entry(rel_str):
                out_dir_files.append(rel_str)
        return sorted(out_dir_files)

    def close(self) -> None:
        if self._zip is not None:
            self._zip.close()
            self._zip = None

    def __enter__(self) -> "MediaReader":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()
