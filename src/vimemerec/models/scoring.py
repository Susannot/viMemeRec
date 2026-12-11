"""Multi-channel scoring (s_dual, s_prag PMI, softmax-kNN s_c2c, s_zeroshot, s_pop) & SHA-256 dedup."""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence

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
    """Build L2-normalized concatenated frozen context representation for B1/B2/s_c2c."""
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
    vl_ctx_store: EmbeddingStore,
    vl_meme_store: EmbeddingStore,
    siglip_store: EmbeddingStore,
    vl_weight: float = 0.7,
    siglip_weight: float = 0.3,
) -> np.ndarray:
    """Zero-shot multimodal similarity (B1 baseline & s_zeroshot channel) in VL + SigLIP2 spaces."""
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
    del top_k  # retained in signature for backward compatibility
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
    meme_profiles: Dict[str, np.ndarray],
) -> np.ndarray:
    """Compute PMI / log-lift pragmatic compatibility [N_q, N_memes] across Target, Stance, Function."""
    if (
        "prag_prior_target" in meme_profiles
        and "prag_prior_stance" in meme_profiles
        and "prag_prior_function" in meme_profiles
    ):
        eps = 1e-4
        lift_t = np.log(
            (meme_profiles["prag_target"] + eps) / (meme_profiles["prag_prior_target"][None, :] + eps)
        )
        lift_s = np.log(
            (meme_profiles["prag_stance"] + eps) / (meme_profiles["prag_prior_stance"][None, :] + eps)
        )
        lift_f = np.log(
            (meme_profiles["prag_function"] + eps) / (meme_profiles["prag_prior_function"][None, :] + eps)
        )
        s_t = prag_probs["target"] @ lift_t.T
        s_s = prag_probs["stance"] @ lift_s.T
        s_f = prag_probs["function"] @ lift_f.T
        return ((s_t + s_s + s_f) / 3.0).astype(np.float32)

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
    s_c2c_learned: Optional[np.ndarray] = None,
    s_zeroshot: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Combine normalized scoring channels into final ranking score matrix [N_q, N_memes]."""
    total = float(weights.get("dual", 1.0)) * zscore_per_query(s_dual)
    w_prag = float(weights.get("prag", 0.0))
    if s_prag is not None and w_prag != 0.0:
        total = total + w_prag * zscore_per_query(s_prag)
    w_c2c = float(weights.get("c2c", 0.0))
    if s_c2c is not None and w_c2c != 0.0:
        total = total + w_c2c * zscore_per_query(s_c2c)
    w_c2c_l = float(weights.get("c2c_learned", 0.0))
    if s_c2c_learned is not None and w_c2c_l != 0.0:
        total = total + w_c2c_l * zscore_per_query(s_c2c_learned)
    w_zs = float(weights.get("zeroshot", 0.0))
    if s_zeroshot is not None and w_zs != 0.0:
        total = total + w_zs * zscore_per_query(s_zeroshot)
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
