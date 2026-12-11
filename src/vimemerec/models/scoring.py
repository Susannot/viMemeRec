"""Multi-channel scoring (s_dual, s_prag, s_c2c, s_pop), z-score fusion, and SHA-256 deduplicated Top-K."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch

from vimemerec.data.dataset import EmbeddingStore
from vimemerec.utils.io import sha256_text


def _l2_norm_rows(arr: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms = np.maximum(norms, 1e-8)
    return (arr / norms).astype(np.float32)


def compute_frozen_context_vectors(
    df: pd.DataFrame,
    vl_ctx_store: EmbeddingStore,
    siglip_store: EmbeddingStore,
    text_store: EmbeddingStore,
    vl_weight: float = 1.0,
    siglip_weight: float = 0.6,
    text_weight: float = 0.8,
) -> np.ndarray:
    """Build L2-normalized concatenated frozen context representation for B1/B2/s_c2c.

    If parent equals root, parent slots are still weighted gently or merged cleanly.
    """
    root_img_shas = [str(x or "") for x in df["root_img_sha"].tolist()]
    parent_img_shas = [str(x or "") for x in df["parent_img_sha"].tolist()]
    root_txt_shas = [
        sha256_text(str(t)) if str(t or "").strip() else ""
        for t in df["root_text"].tolist()
    ]
    parent_txt_shas = [
        sha256_text(str(t)) if str(t or "").strip() else ""
        for t in df["parent_text"].tolist()
    ]

    r_vl, _ = vl_ctx_store.batch_lookup_keys(root_img_shas)
    p_vl, _ = vl_ctx_store.batch_lookup_keys(parent_img_shas)
    r_sig, _ = siglip_store.batch_lookup_keys(root_img_shas)
    p_sig, _ = siglip_store.batch_lookup_keys(parent_img_shas)
    r_txt, _ = text_store.batch_lookup_keys(root_txt_shas)
    p_txt, _ = text_store.batch_lookup_keys(parent_txt_shas)

    # Combine root and parent per modality before concatenating across modalities
    vl_comb = _l2_norm_rows(r_vl + 0.7 * p_vl) * float(vl_weight)
    sig_comb = _l2_norm_rows(r_sig + 0.7 * p_sig) * float(siglip_weight)
    txt_comb = _l2_norm_rows(r_txt + 0.85 * p_txt) * float(text_weight)

    # Zero out completely missing modalities so they don't dilute active ones
    has_vl = ((np.linalg.norm(r_vl, axis=1) + np.linalg.norm(p_vl, axis=1)) > 0)[:, None]
    has_sig = ((np.linalg.norm(r_sig, axis=1) + np.linalg.norm(p_sig, axis=1)) > 0)[:, None]
    has_txt = ((np.linalg.norm(r_txt, axis=1) + np.linalg.norm(p_txt, axis=1)) > 0)[:, None]

    concat = np.concatenate(
        [vl_comb * has_vl, sig_comb * has_sig, txt_comb * has_txt],
        axis=1,
    ).astype(np.float32)
    return _l2_norm_rows(concat)


def compute_zeroshot_vl_scores(
    df: pd.DataFrame,
    catalog_df: pd.DataFrame,
    vl_ctx_store: EmbeddingStore,
    vl_meme_store: EmbeddingStore,
    siglip_store: EmbeddingStore,
    vl_weight: float = 0.7,
    siglip_weight: float = 0.3,
) -> np.ndarray:
    """Zero-shot multimodal similarity (B1 baseline) in shared VL & SigLIP2 spaces."""
    ordered = catalog_df.sort_values("meme_id").reset_index(drop=True)
    meme_shas = ordered["sha256"].astype(str).tolist()
    meme_vl, _ = vl_meme_store.batch_lookup_keys(meme_shas)
    meme_sig, _ = siglip_store.batch_lookup_keys(meme_shas)

    root_shas = [str(x or "") for x in df["root_img_sha"].tolist()]
    parent_shas = [str(x or "") for x in df["parent_img_sha"].tolist()]

    r_vl, _ = vl_ctx_store.batch_lookup_keys(root_shas)
    p_vl, _ = vl_ctx_store.batch_lookup_keys(parent_shas)
    q_vl = _l2_norm_rows(r_vl + 0.7 * p_vl)

    r_sig, _ = siglip_store.batch_lookup_keys(root_shas)
    p_sig, _ = siglip_store.batch_lookup_keys(parent_shas)
    q_sig = _l2_norm_rows(r_sig + 0.7 * p_sig)

    s_vl = q_vl @ meme_vl.T
    s_sig = q_sig @ meme_sig.T
    return (vl_weight * s_vl + siglip_weight * s_sig).astype(np.float32)


def compute_c2c_scores(
    query_ctx_vecs: np.ndarray,
    query_thread_ids: Sequence[str],
    train_ctx_vecs: np.ndarray,
    train_thread_ids: Sequence[str],
    train_meme_ids: np.ndarray,
    n_memes: int,
    top_k: int = 3,
    chunk_size: int = 256,
) -> np.ndarray:
    """Exact leave-one-thread-out Context-to-Context kNN score [N_queries, N_memes].

    For each query and candidate meme M, aggregates the top-k highest cosine similarities
    among historical training occurrences of M in DIFFERENT threads.
    """
    n_q = len(query_ctx_vecs)
    if n_q == 0 or len(train_ctx_vecs) == 0:
        return np.zeros((n_q, n_memes), dtype=np.float32)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Sort training items by meme_id for contiguous slice top-k on Bucket B (> top_k occs)
    train_mids_np = np.asarray(train_meme_ids, dtype=np.int64)
    order = np.argsort(train_mids_np, kind="stable")
    sorted_mids = train_mids_np[order]
    sorted_t_vecs = torch.from_numpy(train_ctx_vecs[order].astype(np.float32)).to(device)
    sorted_t_threads = [str(train_thread_ids[i]) for i in order]

    # Pre-encode unique thread strings as integer IDs for fast vectorized same-thread masking
    all_threads = sorted(set(str(x) for x in query_thread_ids) | set(sorted_t_threads))
    t_to_int = {t: i for i, t in enumerate(all_threads)}
    q_tid_int = torch.tensor([t_to_int[str(x)] for x in query_thread_ids], dtype=torch.int64, device=device)
    tr_tid_int = torch.tensor([t_to_int[x] for x in sorted_t_threads], dtype=torch.int64, device=device)

    # Identify meme boundaries in sorted array
    counts = np.bincount(sorted_mids, minlength=n_memes)
    starts = np.zeros(n_memes, dtype=np.int64)
    starts[1:] = np.cumsum(counts[:-1])

    small_mask_cols = np.where((counts > 0) & (counts <= top_k))[0]
    large_memes = np.where(counts > top_k)[0]

    # Map every column in Bucket A (counts <= top_k)
    small_col_indices: List[int] = []
    small_col_mids: List[int] = []
    for mid in small_mask_cols:
        s, e = int(starts[mid]), int(starts[mid] + counts[mid])
        for c in range(s, e):
            small_col_indices.append(c)
            small_col_mids.append(int(mid))

    small_col_idx_t = torch.tensor(small_col_indices, dtype=torch.int64, device=device)
    small_col_mid_t = torch.tensor(small_col_mids, dtype=torch.int64, device=device)

    q_tensor = torch.from_numpy(query_ctx_vecs.astype(np.float32)).to(device)
    out_scores = np.zeros((n_q, n_memes), dtype=np.float32)

    with torch.inference_mode():
        for start in range(0, n_q, chunk_size):
            end = min(n_q, start + chunk_size)
            q_chunk = q_tensor[start:end]
            qb = end - start

            sim = torch.matmul(q_chunk, sorted_t_vecs.t())  # [qb, Nt]
            same_thread = q_tid_int[start:end].unsqueeze(1) == tr_tid_int.unsqueeze(0)
            valid = (~same_thread) & (sim > 0.0)
            sim_pos = torch.where(valid, sim, torch.zeros_like(sim))

            chunk_scores = torch.zeros((qb, n_memes), dtype=torch.float32, device=device)

            # Bucket A: exact mean over valid occurrences (since total occurrences <= top_k)
            if len(small_col_idx_t) > 0:
                s_vals = sim_pos[:, small_col_idx_t]
                v_vals = valid[:, small_col_idx_t].float()
                sum_vals = torch.zeros((qb, n_memes), dtype=torch.float32, device=device)
                cnt_vals = torch.zeros((qb, n_memes), dtype=torch.float32, device=device)
                sum_vals.index_add_(1, small_col_mid_t, s_vals)
                cnt_vals.index_add_(1, small_col_mid_t, v_vals)
                chunk_scores[:, small_mask_cols] = sum_vals[:, small_mask_cols] / cnt_vals[:, small_mask_cols].clamp(min=1.0)

            # Bucket B: exact top-k mean for memes with > top_k occurrences
            for mid in large_memes:
                s = int(starts[mid])
                e = s + int(counts[mid])
                vals = sim_pos[:, s:e]
                v_cnt = valid[:, s:e].float().sum(dim=1).clamp(min=1.0, max=float(top_k))
                top_vals = vals.topk(k=top_k, dim=1).values
                chunk_scores[:, mid] = top_vals.sum(dim=1) / v_cnt

            out_scores[start:end] = chunk_scores.cpu().numpy()

    return out_scores


def compute_pragmatic_scores(
    prag_probs: Dict[str, np.ndarray],
    meme_profiles: Dict[str, np.ndarray],
) -> np.ndarray:
    """Compute pragmatic compatibility score [N_q, N_memes] across Target, Stance, and Function."""
    s_t = prag_probs["target"] @ meme_profiles["prag_target"].T
    s_s = prag_probs["stance"] @ meme_profiles["prag_stance"].T
    s_f = prag_probs["function"] @ meme_profiles["prag_function"].T
    return ((s_t + s_s + s_f) / 3.0).astype(np.float32)


def zscore_per_query(mat: np.ndarray) -> np.ndarray:
    """Standardize each query row to mean=0, std=1 so channels fuse cleanly across folds."""
    if mat.size == 0:
        return mat.astype(np.float32)
    mean = mat.mean(axis=1, keepdims=True)
    std = mat.std(axis=1, keepdims=True)
    return ((mat - mean) / np.maximum(std, 1e-6)).astype(np.float32)


def fuse_scores(
    s_dual: np.ndarray,
    s_prag: Optional[np.ndarray],
    s_c2c: Optional[np.ndarray],
    log_pop: Optional[np.ndarray],
    weights: Dict[str, float],
) -> np.ndarray:
    """Combine normalized scoring channels into final ranking score matrix [N_q, N_memes]."""
    total = float(weights.get("dual", 1.0)) * zscore_per_query(s_dual)
    w_prag = float(weights.get("prag", 0.0))
    if s_prag is not None and w_prag != 0.0:
        total = total + w_prag * zscore_per_query(s_prag)
    w_c2c = float(weights.get("c2c", 0.0))
    if s_c2c is not None and w_c2c != 0.0:
        total = total + w_c2c * zscore_per_query(s_c2c)
    w_pop = float(weights.get("pop", 0.0))
    if log_pop is not None and w_pop != 0.0:
        pop_mat = np.broadcast_to(log_pop[None, :], total.shape)
        total = total + w_pop * zscore_per_query(pop_mat)
    return total.astype(np.float32)


def rank_topk_dedup(
    scores: np.ndarray,
    catalog_df: pd.DataFrame,
    k: int = 20,
) -> np.ndarray:
    """Select Top-K unique meme_ids per query enforcing unique sha256 and unique filename."""
    ordered = catalog_df.sort_values("meme_id").reset_index(drop=True)
    shas = ordered["sha256"].astype(str).tolist()
    names = ordered["meme_filename"].astype(str).tolist()

    n_q = scores.shape[0]
    out = np.zeros((n_q, k), dtype=np.int64)
    # Sort descending (stable for deterministic ties)
    sorted_indices = np.argsort(-scores, axis=1, kind="mergesort")
    for i in range(n_q):
        chosen: List[int] = []
        seen_shas: set[str] = set()
        seen_names: set[str] = set()
        for mid in sorted_indices[i]:
            mid_int = int(mid)
            s = shas[mid_int]
            fn = names[mid_int]
            if s in seen_shas or fn in seen_names:
                continue
            seen_shas.add(s)
            seen_names.add(fn)
            chosen.append(mid_int)
            if len(chosen) == k:
                break
        if len(chosen) < k:
            raise RuntimeError(f"Catalog has fewer than {k} unique memes ({len(chosen)})!")
        out[i] = chosen
    return out
