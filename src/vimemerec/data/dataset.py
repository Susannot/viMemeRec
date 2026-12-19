"""Embedding store, multi-image lookup helpers, and PyTorch Dataset for Dual-Encoder training."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from vimemerec.data.schemas import EXT_TO_IDX, EXT_VOCAB
from vimemerec.data.splits import MemeProfiles, extract_row_sha_lists
from vimemerec.features.cache import EmbeddingStores, load_embedding_cache
from vimemerec.utils.io import sha256_text


class EmbeddingStore:
    """Fast in-RAM lookup store for cached L2-normalized fp16 embeddings keyed by SHA-256."""

    def __init__(
        self,
        npy_path: str | Path,
        index_path: str | Path,
        default_dim: int = 0,
        _vectors: Optional[np.ndarray] = None,
        _key_to_idx: Optional[Dict[str, int]] = None,
    ):
        self.npy_path = Path(npy_path)
        self.index_path = Path(index_path)
        if _vectors is not None and _key_to_idx is not None:
            self.vectors = _vectors
            self.key_to_idx = _key_to_idx
            self.dim = int(self.vectors.shape[1]) if self.vectors.ndim == 2 and len(self.vectors) > 0 else int(default_dim)
            return

        arr, idx = load_embedding_cache(self.npy_path, self.index_path)
        if arr is not None:
            self.vectors = np.asarray(arr, dtype=np.float32)
            self.key_to_idx = idx
            self.dim = (
                int(self.vectors.shape[1])
                if self.vectors.ndim == 2 and len(self.vectors) > 0
                else int(default_dim)
            )
        else:
            self.vectors = np.zeros((0, default_dim), dtype=np.float32)
            self.key_to_idx = {}
            self.dim = int(default_dim)

    def merge_overlay(self, overlay: "EmbeddingStore") -> "EmbeddingStore":
        """Return a new in-memory EmbeddingStore combining base vectors with unseen overlay keys."""
        if len(overlay.key_to_idx) == 0:
            return self
        new_keys = [k for k in overlay.key_to_idx if k not in self.key_to_idx]
        if not new_keys:
            return self
        extra_vecs = np.stack([overlay.vectors[overlay.key_to_idx[k]] for k in new_keys], axis=0).astype(
            np.float32
        )
        merged_vecs = (
            np.concatenate([self.vectors, extra_vecs], axis=0)
            if len(self.vectors) > 0
            else extra_vecs
        )
        merged_idx = dict(self.key_to_idx)
        base = len(self.vectors)
        for offset, k in enumerate(new_keys):
            merged_idx[k] = base + offset
        return EmbeddingStore(
            self.npy_path,
            self.index_path,
            default_dim=self.dim,
            _vectors=merged_vecs,
            _key_to_idx=merged_idx,
        )

    def get_by_key(self, key: Optional[str]) -> Tuple[np.ndarray, float]:
        if key and key in self.key_to_idx:
            idx = self.key_to_idx[key]
            return self.vectors[idx], 1.0
        return np.zeros(self.dim, dtype=np.float32), 0.0

    def batch_lookup_keys(self, keys: Sequence[Optional[str]]) -> Tuple[np.ndarray, np.ndarray]:
        n = len(keys)
        out = np.zeros((n, self.dim), dtype=np.float32)
        mask = np.zeros(n, dtype=np.float32)
        for i, k in enumerate(keys):
            if k and k in self.key_to_idx:
                out[i] = self.vectors[self.key_to_idx[k]]
                mask[i] = 1.0
        return out, mask

    def batch_lookup_multi_keys(self, key_lists: Sequence[Sequence[str]]) -> Tuple[np.ndarray, np.ndarray]:
        """Mean-pool and L2-normalize embeddings across all valid image SHAs per row."""
        n = len(key_lists)
        out = np.zeros((n, self.dim), dtype=np.float32)
        mask = np.zeros(n, dtype=np.float32)
        for i, keys in enumerate(key_lists):
            found = [self.vectors[self.key_to_idx[k]] for k in keys if k and k in self.key_to_idx]
            if not found:
                continue
            mask[i] = 1.0
            if len(found) == 1:
                out[i] = found[0]
            else:
                avg = np.mean(found, axis=0)
                norm = max(float(np.linalg.norm(avg)), 1e-8)
                out[i] = (avg / norm).astype(np.float32)
        return out, mask


def lookup_context_modalities(
    df: pd.DataFrame,
    stores: EmbeddingStores,
) -> Dict[str, np.ndarray]:
    """Shared query-safe context modality lookup across root/parent multi-image & text stores."""
    root_img_lists = extract_row_sha_lists(df, "root_img_shas", "root_img_sha")
    parent_img_lists = extract_row_sha_lists(df, "parent_img_shas", "parent_img_sha")
    root_text_shas = [
        sha256_text(str(t)) if str(t or "").strip() else ""
        for t in df["root_text"].tolist()
    ]
    parent_text_shas = [
        sha256_text(str(t)) if str(t or "").strip() else ""
        for t in df["parent_text"].tolist()
    ]

    root_vl, m_rvl = stores.vl_ctx.batch_lookup_multi_keys(root_img_lists)
    root_sig, m_rsig = stores.siglip.batch_lookup_multi_keys(root_img_lists)
    root_txt, m_rtxt = stores.text.batch_lookup_keys(root_text_shas)

    parent_vl, m_pvl = stores.vl_ctx.batch_lookup_multi_keys(parent_img_lists)
    parent_sig, m_psig = stores.siglip.batch_lookup_multi_keys(parent_img_lists)
    parent_txt, m_ptxt = stores.text.batch_lookup_keys(parent_text_shas)

    modality_mask = np.stack([m_rvl, m_rsig, m_rtxt, m_pvl, m_psig, m_ptxt], axis=1).astype(np.float32)
    return {
        "root_vl": root_vl,
        "root_siglip": root_sig,
        "root_txt": root_txt,
        "parent_vl": parent_vl,
        "parent_siglip": parent_sig,
        "parent_txt": parent_txt,
        "modality_mask": modality_mask,
    }


def build_context_tensors_from_df(
    df: pd.DataFrame,
    stores: EmbeddingStores,
) -> Dict[str, torch.Tensor]:
    """Pre-gather all query-safe context tensors (NEVER reads reply or labels)."""
    looked = lookup_context_modalities(df, stores)
    is_rep_root = df["is_reply_to_root"].to_numpy(dtype=np.float32)
    if "thread_depth" in df.columns:
        raw_depth = df["thread_depth"].to_numpy(dtype=np.float32)
    else:
        raw_depth = np.where(is_rep_root > 0.5, 1.0, 2.0).astype(np.float32)

    struct_feat = np.stack(
        [
            df["has_root_text"].to_numpy(dtype=np.float32),
            df["has_root_img"].to_numpy(dtype=np.float32),
            df["has_parent_text"].to_numpy(dtype=np.float32),
            df["has_parent_img"].to_numpy(dtype=np.float32),
            is_rep_root,
            np.log1p(df["root_len"].to_numpy(dtype=np.float32)) / 5.0,
            np.log1p(df["parent_len"].to_numpy(dtype=np.float32)) / 5.0,
            np.log1p(np.maximum(raw_depth, 0.0)) / 3.0,
        ],
        axis=1,
    ).astype(np.float32)

    return {
        "root_vl": torch.from_numpy(looked["root_vl"]),
        "root_siglip": torch.from_numpy(looked["root_siglip"]),
        "root_txt": torch.from_numpy(looked["root_txt"]),
        "parent_vl": torch.from_numpy(looked["parent_vl"]),
        "parent_siglip": torch.from_numpy(looked["parent_siglip"]),
        "parent_txt": torch.from_numpy(looked["parent_txt"]),
        "modality_mask": torch.from_numpy(looked["modality_mask"]),
        "struct_feat": torch.from_numpy(struct_feat),
    }


def build_catalog_tensors(
    catalog_df: pd.DataFrame,
    stores: EmbeddingStores,
    meme_profiles: MemeProfiles,
) -> Dict[str, torch.Tensor]:
    """Assemble candidate meme feature tensors for all N_memes in catalog order (0..N-1)."""
    ordered = catalog_df.sort_values("meme_id").reset_index(drop=True)
    shas = ordered["sha256"].astype(str).tolist()
    meme_vl, _ = stores.vl_meme.batch_lookup_keys(shas)
    meme_siglip, _ = stores.siglip.batch_lookup_keys(shas)

    n = len(ordered)
    ext_onehot = np.zeros((n, len(EXT_VOCAB)), dtype=np.float32)
    for i, ext in enumerate(ordered["ext"].astype(str).tolist()):
        ext_onehot[i, EXT_TO_IDX.get(ext, 0)] = 1.0

    w = ordered["width"].to_numpy(dtype=np.float32)
    h = ordered["height"].to_numpy(dtype=np.float32)
    ar = np.clip(ordered["aspect_ratio"].to_numpy(dtype=np.float32), 0.2, 5.0)
    sprite = ordered["is_sprite_like"].to_numpy(dtype=np.float32)

    visual_meta = np.concatenate(
        [
            ext_onehot,
            np.stack(
                [
                    np.log1p(np.maximum(w, 0.0)) / 8.0,
                    np.log1p(np.maximum(h, 0.0)) / 8.0,
                    ar / 5.0,
                    sprite,
                ],
                axis=1,
            ),
        ],
        axis=1,
    ).astype(np.float32)

    return {
        "meme_vl": torch.from_numpy(meme_vl),
        "meme_siglip": torch.from_numpy(meme_siglip),
        "meme_reply": torch.from_numpy(meme_profiles.reply_centroid.astype(np.float32)),
        "has_reply": torch.from_numpy(meme_profiles.has_reply.astype(np.float32)),
        "visual_meta": torch.from_numpy(visual_meta),
    }


class ViMemeDataset(Dataset):
    """Pre-cached occurrence dataset for Dual-Encoder training or evaluation."""

    def __init__(
        self,
        df: pd.DataFrame,
        stores: EmbeddingStores,
        is_train: bool = True,
    ):
        self.ctx_tensors = build_context_tensors_from_df(df, stores=stores)
        self.n = len(df)
        self.is_train = is_train

        if "meme_id" in df.columns:
            self.meme_ids = torch.from_numpy(df["meme_id"].to_numpy(dtype=np.int64))
        elif "gt_meme_id" in df.columns:
            self.meme_ids = torch.from_numpy(df["gt_meme_id"].to_numpy(dtype=np.int64))
        else:
            self.meme_ids = torch.full((self.n,), -1, dtype=torch.int64)

        if is_train:
            # Build multi-positive sets strictly within this split's dataframe (zero val leakage!)
            ctx_to_memes: Dict[str, set[int]] = defaultdict(set)
            ctx_keys = df["context_key"].astype(str).tolist()
            mids = self.meme_ids.tolist()
            for ck, mid in zip(ctx_keys, mids):
                if mid >= 0:
                    ctx_to_memes[ck].add(int(mid))
            self.multi_pos_list: List[List[int]] = [
                sorted(ctx_to_memes[ck]) for ck in ctx_keys
            ]

            self.target_probs = torch.from_numpy(np.vstack(df["target_probs"].to_numpy()).astype(np.float32))
            self.stance_probs = torch.from_numpy(np.vstack(df["stance_probs"].to_numpy()).astype(np.float32))
            self.function_probs = torch.from_numpy(np.vstack(df["function_probs"].to_numpy()).astype(np.float32))
            self.ctx_req_probs = torch.from_numpy(np.vstack(df["ctx_req_probs"].to_numpy()).astype(np.float32))
            self.has_ctx_req = torch.from_numpy(df["has_ctx_req_label"].to_numpy(dtype=np.float32))
            self.sample_weight = torch.from_numpy(df["sample_weight"].to_numpy(dtype=np.float32))
        else:
            self.multi_pos_list = [[] for _ in range(self.n)]
            self.target_probs = None
            self.stance_probs = None
            self.function_probs = None
            self.ctx_req_probs = None
            self.has_ctx_req = None
            self.sample_weight = None

    def __len__(self) -> int:
        return self.n

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        item: Dict[str, Any] = {
            "root_vl": self.ctx_tensors["root_vl"][idx],
            "root_siglip": self.ctx_tensors["root_siglip"][idx],
            "root_txt": self.ctx_tensors["root_txt"][idx],
            "parent_vl": self.ctx_tensors["parent_vl"][idx],
            "parent_siglip": self.ctx_tensors["parent_siglip"][idx],
            "parent_txt": self.ctx_tensors["parent_txt"][idx],
            "modality_mask": self.ctx_tensors["modality_mask"][idx],
            "struct_feat": self.ctx_tensors["struct_feat"][idx],
            "meme_id": self.meme_ids[idx],
        }
        if self.is_train:
            assert self.target_probs is not None
            assert self.stance_probs is not None
            assert self.function_probs is not None
            assert self.ctx_req_probs is not None
            assert self.has_ctx_req is not None
            assert self.sample_weight is not None
            item["multi_pos_ids"] = self.multi_pos_list[idx]
            item["target_probs"] = self.target_probs[idx]
            item["stance_probs"] = self.stance_probs[idx]
            item["function_probs"] = self.function_probs[idx]
            item["ctx_req_probs"] = self.ctx_req_probs[idx]
            item["has_ctx_req"] = self.has_ctx_req[idx]
            item["sample_weight"] = self.sample_weight[idx]
        return item


def collate_vimeme_batch(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    tensor_keys = [k for k, v in batch[0].items() if isinstance(v, torch.Tensor)]
    for k in tensor_keys:
        out[k] = torch.stack([b[k] for b in batch], dim=0)
    if "multi_pos_ids" in batch[0]:
        out["multi_pos_ids"] = [b["multi_pos_ids"] for b in batch]
    return out
