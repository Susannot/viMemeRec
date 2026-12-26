"""Multi-channel scoring (s_dual, s_prag PMI, softmax-kNN s_c2c, s_zeroshot, s_pop) & SHA-256 dedup."""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch

from vimemerec.data.dataset import lookup_context_modalities
from vimemerec.data.splits import MemeProfiles
from vimemerec.features.cache import EmbeddingStores
from vimemerec.utils.io import sha256_text


def _l2_norm_rows(arr: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms = np.maximum(norms, 1e-8)
    return (arr / norms).astype(np.float32)


def compute_frozen_context_vectors(
    df: pd.DataFrame,
    stores: EmbeddingStores,
    vl_weight: float = 1.0,
    siglip_weight: float = 0.6,
    text_weight: float = 0.8,
) -> np.ndarray:
    """Build L2-normalized concatenated frozen context representation for B1/B2/s_c2c."""
    looked = lookup_context_modalities(df, stores)
    r_vl, p_vl = looked["root_vl"], looked["parent_vl"]
    r_sig, p_sig = looked["root_siglip"], looked["parent_siglip"]
    r_txt, p_txt = looked["root_txt"], looked["parent_txt"]

    vl_comb = _l2_norm_rows(r_vl + 0.7 * p_vl) * float(vl_weight)
    sig_comb = _l2_norm_rows(r_sig + 0.7 * p_sig) * float(siglip_weight)
    txt_comb = _l2_norm_rows(r_txt + 0.85 * p_txt) * float(text_weight)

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
    stores: EmbeddingStores,
    vl_weight: float = 0.7,
    siglip_weight: float = 0.3,
) -> np.ndarray:
    """Zero-shot multimodal similarity (B1 baseline & s_zeroshot channel) in VL + SigLIP2 spaces."""
    ordered = catalog_df.sort_values("meme_id").reset_index(drop=True)
    meme_shas = ordered["sha256"].astype(str).tolist()
    meme_vl, _ = stores.vl_meme.batch_lookup_keys(meme_shas)
    meme_sig, _ = stores.siglip.batch_lookup_keys(meme_shas)

    looked = lookup_context_modalities(df, stores)
    q_vl = _l2_norm_rows(looked["root_vl"] + 0.7 * looked["parent_vl"])
    q_sig = _l2_norm_rows(looked["root_siglip"] + 0.7 * looked["parent_siglip"])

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
    knn_neighbors: int = 100,
    knn_temp: float = 0.07,
    max_sim_weight: float = 0.15,
    chunk_size: int = 256,
) -> np.ndarray:
    """Vectorized Leave-One-Thread-Out Softmax-Weighted Top-K Neighbor Voting + Max-Sim Tie-Breaker.

    Finds the top `knn_neighbors` most similar historical contexts in DIFFERENT threads,
    aggregates softmax(sim / knn_temp) probability mass per meme_id (compressed via log1p),
    and adds a gentle dense per-meme max-similarity tie-breaker so tail memes keep smooth ordering.
    """
    n_q = len(query_ctx_vecs)
    n_tr = len(train_ctx_vecs)
    if n_q == 0 or n_tr == 0:
        return np.zeros((n_q, n_memes), dtype=np.float32)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tr_vecs_t = torch.from_numpy(np.asarray(train_ctx_vecs, dtype=np.float32)).to(device)
    tr_mids_t = torch.from_numpy(np.asarray(train_meme_ids, dtype=np.int64)).to(device)
    q_vecs_t = torch.from_numpy(np.asarray(query_ctx_vecs, dtype=np.float32)).to(device)

    all_threads = sorted(set(str(x) for x in query_thread_ids) | set(str(x) for x in train_thread_ids))
    t_to_int = {t: i for i, t in enumerate(all_threads)}
    q_tid_int = torch.tensor([t_to_int[str(x)] for x in query_thread_ids], dtype=torch.int64, device=device)
    tr_tid_int = torch.tensor([t_to_int[str(x)] for x in train_thread_ids], dtype=torch.int64, device=device)

    eff_k = min(int(knn_neighbors), n_tr)
    out_scores = np.zeros((n_q, n_memes), dtype=np.float32)

    with torch.inference_mode():
        for start in range(0, n_q, chunk_size):
            end = min(n_q, start + chunk_size)
            q_chunk = q_vecs_t[start:end]
            qb = end - start

            sim = torch.matmul(q_chunk, tr_vecs_t.t())  # [qb, n_tr]
            same_thread = q_tid_int[start:end].unsqueeze(1) == tr_tid_int.unsqueeze(0)
            sim_masked = sim.masked_fill(same_thread, -1e9)

            # 1. Softmax-weighted vote across top-K nearest neighbors
            top_vals, top_idx = torch.topk(sim_masked, k=eff_k, dim=1)
            top_valid = top_vals > -1e8
            top_logits = torch.where(
                top_valid,
                top_vals / float(knn_temp),
                torch.full_like(top_vals, -1e9),
            )
            weights = torch.softmax(top_logits, dim=1) * top_valid.float()
            top_mids = tr_mids_t[top_idx]

            votes = torch.zeros((qb, n_memes), dtype=torch.float32, device=device)
            votes.scatter_add_(1, top_mids, weights)
            votes = torch.log1p(votes * 10.0)

            # 2. Dense max-similarity tie-breaker per meme (for memes outside top-K neighbors)
            sim_nonneg = torch.where((~same_thread) & (sim > 0.0), sim, torch.zeros_like(sim))
            max_sim = torch.zeros((qb, n_memes), dtype=torch.float32, device=device)
            mids_expand = tr_mids_t.unsqueeze(0).expand(qb, -1)
            max_sim.scatter_reduce_(1, mids_expand, sim_nonneg, reduce="amax", include_self=True)

            chunk_scores = votes + float(max_sim_weight) * max_sim
            out_scores[start:end] = chunk_scores.cpu().numpy()

    return out_scores


def compute_pragmatic_scores(
    prag_probs: Dict[str, np.ndarray],
    meme_profiles: MemeProfiles,
) -> np.ndarray:
    """Compute PMI / log-lift pragmatic compatibility [N_q, N_memes] across Target, Stance, Function."""
    dims = ("target", "stance", "function")
    eps = 1e-4

    acc: Optional[np.ndarray] = None
    for dim in dims:
        prof = meme_profiles.prag_matrix(dim)
        prior = meme_profiles.prag_prior(dim)[None, :]
        mat = np.log((prof + eps) / (prior + eps))
        term = prag_probs[dim] @ mat.T
        acc = term if acc is None else (acc + term)
    assert acc is not None
    return (acc / float(len(dims))).astype(np.float32)


def zscore_per_query(mat: np.ndarray) -> np.ndarray:
    """Standardize each query row to mean=0, std=1 so channels fuse cleanly across folds."""
    if mat.size == 0:
        return mat.astype(np.float32)
    mean = mat.mean(axis=1, keepdims=True)
    std = mat.std(axis=1, keepdims=True)
    return ((mat - mean) / np.maximum(std, 1e-6)).astype(np.float32)


def compute_reply_match_scores(
    query_df: pd.DataFrame,
    train_pool_df: pd.DataFrame,
    n_memes: int,
    stores: EmbeddingStores,
    knn_neighbors: int = 60,
    knn_temp: float = 0.07,
    max_sim_weight: float = 0.25,
    gate_low: float = 0.50,
    gate_high: float = 0.75,
) -> Tuple[np.ndarray, np.ndarray]:
    """Gated BGE-M3 reply_text matching (reply-to-reply softmax kNN + meme reply centroid)."""
    n_q = len(query_df)
    zeros = np.zeros((n_q, n_memes), dtype=np.float32)
    zeros_gate = np.zeros(n_q, dtype=np.float32)
    if n_q == 0 or "query_reply_text" not in query_df.columns or "reply_text" not in train_pool_df.columns:
        return zeros, zeros_gate

    q_shas = [
        sha256_text(str(t or "").strip()) if str(t or "").strip() else ""
        for t in query_df["query_reply_text"].tolist()
    ]
    q_vecs, q_mask = stores.text.batch_lookup_keys(q_shas)
    if float(q_mask.sum()) <= 0.0:
        return zeros, zeros_gate
    q_vecs = _l2_norm_rows(q_vecs) * q_mask[:, None]

    tr_vecs_list: List[np.ndarray] = []
    tr_mids_list: List[int] = []
    tr_tids_list: List[str] = []
    for rep_raw, mid_raw, tid_raw in zip(
        train_pool_df["reply_text"].tolist(),
        train_pool_df["meme_id"].tolist(),
        train_pool_df["thread_id"].tolist(),
    ):
        rep = str(rep_raw or "").strip()
        if not rep:
            continue
        vec, present = stores.text.get_by_key(sha256_text(rep))
        if present > 0.0:
            tr_vecs_list.append(vec)
            tr_mids_list.append(int(mid_raw))
            tr_tids_list.append(str(tid_raw))
    if not tr_vecs_list:
        return zeros, zeros_gate

    tr_vecs = _l2_norm_rows(np.stack(tr_vecs_list, axis=0))
    tr_mids = np.asarray(tr_mids_list, dtype=np.int64)

    raw_sim = q_vecs @ tr_vecs.T
    top1_sim = raw_sim.max(axis=1)
    gates = np.clip((top1_sim - float(gate_low)) / max(float(gate_high - gate_low), 1e-6), 0.0, 1.0)
    gates = (gates * q_mask).astype(np.float32)

    s_rep_knn = compute_c2c_scores(
        query_ctx_vecs=q_vecs,
        query_thread_ids=query_df["thread_id"].astype(str).tolist(),
        train_ctx_vecs=tr_vecs,
        train_thread_ids=tr_tids_list,
        train_meme_ids=tr_mids,
        n_memes=n_memes,
        knn_neighbors=knn_neighbors,
        knn_temp=knn_temp,
        max_sim_weight=max_sim_weight,
    )

    cent_sum = np.zeros((n_memes, tr_vecs.shape[1]), dtype=np.float32)
    cent_cnt = np.zeros(n_memes, dtype=np.float32)
    np.add.at(cent_sum, tr_mids, tr_vecs)
    np.add.at(cent_cnt, tr_mids, 1.0)
    valid = cent_cnt > 0.0
    centroids = np.zeros_like(cent_sum)
    if np.any(valid):
        centroids[valid] = _l2_norm_rows(cent_sum[valid] / cent_cnt[valid, None])
    s_rep_cent = (q_vecs @ centroids.T).astype(np.float32)

    s_comb = 0.65 * zscore_per_query(s_rep_knn) + 0.35 * zscore_per_query(s_rep_cent)
    s_gated = (s_comb * gates[:, None]).astype(np.float32)
    return s_gated, gates


def fuse_scores(
    channels: Dict[str, Optional[np.ndarray]],
    weights: Dict[str, float],
) -> np.ndarray:
    """Combine normalized scoring channels into final ranking score matrix [N_q, N_memes]."""
    s_dual = channels.get("dual")
    if s_dual is None:
        raise ValueError("fuse_scores requires channels['dual'] to be present.")

    shape = s_dual.shape
    total = np.zeros(shape, dtype=np.float32)
    for key, arr in channels.items():
        if arr is None:
            continue
        w = float(weights.get(key, 1.0 if key == "dual" else 0.0))
        if w == 0.0:
            continue
        mat = np.broadcast_to(arr[None, :], shape) if arr.ndim == 1 else arr
        total = total + w * zscore_per_query(mat)
    return total.astype(np.float32)


def rank_topk_dedup(
    scores: np.ndarray,
    catalog_df: pd.DataFrame,
    k: int = 20,
    include_media_prefix: bool = False,
) -> np.ndarray:
    """Select Top-K unique meme_ids per query enforcing unique sha256 and unique submission identifier."""
    ordered = catalog_df.sort_values("meme_id").reset_index(drop=True)
    col_key = "meme_relpath" if include_media_prefix else "meme_filename"
    shas = ordered["sha256"].astype(str).tolist()
    names = ordered[col_key].astype(str).tolist()

    n_q = scores.shape[0]
    out = np.zeros((n_q, k), dtype=np.int64)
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
