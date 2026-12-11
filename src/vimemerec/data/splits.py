"""Leak-free thread-disjoint 5-fold splits, clean context_B exclusion, and fold-local meme profiling."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from vimemerec.data.schemas import (
    CTX_REQ_LABELS,
    FUNCTION_LABELS,
    STANCE_LABELS,
    TARGET_LABELS,
)
from vimemerec.utils.io import save_json, sha256_text
from vimemerec.utils.logging import get_logger

logger = get_logger(__name__)


def _assert_zero_thread_overlap(
    df_train: pd.DataFrame,
    df_val: pd.DataFrame,
    split_name: str,
) -> None:
    train_threads = set(df_train["thread_id"].astype(str))
    val_threads = set(df_val["thread_id"].astype(str))
    overlap_threads = train_threads & val_threads
    if overlap_threads:
        raise AssertionError(
            f"[{split_name}] Thread leakage detected: {len(overlap_threads)} shared thread_ids!"
        )

    train_imgs = {s for s in df_train["root_img_sha"].astype(str) if s}
    val_imgs = {s for s in df_val["root_img_sha"].astype(str) if s}
    overlap_imgs = train_imgs & val_imgs
    if overlap_imgs:
        raise AssertionError(
            f"[{split_name}] Root image leakage detected: {len(overlap_imgs)} shared root_img_shas!"
        )


def build_and_save_splits(
    processed_dir: str | Path,
    n_folds: int = 5,
    seed: int = 42,
) -> Dict[str, Any]:
    """Assign thread-disjoint 5-fold CV labels and clean-for-B mask to occurrences_a.parquet."""
    pdir = Path(processed_dir)
    occ_df = pd.read_parquet(pdir / "occurrences_a.parquet")
    b_path = pdir / "queries_b.parquet"
    b_df = pd.read_parquet(b_path) if b_path.exists() else None

    # Deterministically shuffle thread IDs before GroupKFold so fold sizes are evenly balanced
    unique_threads = sorted(occ_df["thread_id"].unique().tolist())
    rng = np.random.default_rng(seed)
    perm_threads = rng.permutation(unique_threads)
    thread_to_rank = {tid: idx for idx, tid in enumerate(perm_threads)}
    groups = occ_df["thread_id"].map(thread_to_rank).to_numpy()

    gkf = GroupKFold(n_splits=n_folds)
    folds = np.full(len(occ_df), -1, dtype=np.int32)
    for fold_idx, (_, val_idx) in enumerate(gkf.split(occ_df, groups=groups)):
        folds[val_idx] = fold_idx

    assert (folds >= 0).all(), "Every occurrence must be assigned a fold!"
    occ_df["fold"] = folds

    fold_stats: List[Dict[str, Any]] = []
    for f in range(n_folds):
        tr = occ_df[occ_df["fold"] != f]
        va = occ_df[occ_df["fold"] == f]
        _assert_zero_thread_overlap(tr, va, f"fold_{f}")
        train_memes = set(tr["meme_id"].tolist())
        seen_in_train_ratio = float(va["meme_id"].isin(train_memes).mean())
        fold_stats.append(
            {
                "fold": f,
                "train_occs": int(len(tr)),
                "val_occs": int(len(va)),
                "val_threads": int(va["thread_id"].nunique()),
                "seen_in_train_meme_ratio": round(seen_in_train_ratio, 4),
            }
        )

    # Secondary clean context_B mask (zero overlap on thread_id OR root_img_sha)
    if b_df is not None and len(b_df) > 0:
        b_threads = set(b_df["thread_id"].astype(str))
        b_root_imgs = {s for s in b_df["root_img_sha"].astype(str) if s}
        is_clean = ~(
            occ_df["thread_id"].astype(str).isin(b_threads)
            | occ_df["root_img_sha"].astype(str).isin(b_root_imgs)
        )
        occ_df["is_clean_for_b"] = is_clean.to_numpy(dtype=bool)
        clean_train_df = occ_df[occ_df["is_clean_for_b"]]
        _assert_zero_thread_overlap(clean_train_df, b_df, "clean_for_context_b")
        clean_for_b_count = int(len(clean_train_df))
        excluded_for_b_count = int(len(occ_df) - clean_for_b_count)
    else:
        occ_df["is_clean_for_b"] = True
        clean_for_b_count = int(len(occ_df))
        excluded_for_b_count = 0

    occ_df.to_parquet(pdir / "occurrences_a.parquet", index=False)

    summary = {
        "n_folds": n_folds,
        "seed": seed,
        "total_occs": int(len(occ_df)),
        "fold_stats": fold_stats,
        "clean_for_b_train_occs": clean_for_b_count,
        "excluded_overlap_with_b_occs": excluded_for_b_count,
    }
    save_json(summary, pdir / "splits_summary.json")
    logger.info("Built %d thread-disjoint folds and clean_for_b (%d train occs, %d excluded)",
                n_folds, clean_for_b_count, excluded_for_b_count)
    return summary


def _compute_class_weights(prior: np.ndarray, power: float = 0.5) -> np.ndarray:
    if power <= 0.0:
        return np.ones_like(prior, dtype=np.float32)
    w = (1.0 / np.maximum(prior, 1e-3)) ** float(power)
    w = w / np.maximum(float(w.mean()), 1e-8)
    return np.clip(w, 0.3, 4.0).astype(np.float32)


def fit_meme_profiles(
    train_df: pd.DataFrame,
    catalog_df: pd.DataFrame,
    text_store: Any,
    dirichlet_alpha: float = 2.0,
    class_weight_power: float = 0.5,
) -> Dict[str, Any]:
    """Compute meme empirical profiles strictly from train_df (zero validation leakage)."""
    n_memes = len(catalog_df)
    n_t = len(TARGET_LABELS)
    n_s = len(STANCE_LABELS)
    n_f = len(FUNCTION_LABELS)
    n_c = len(CTX_REQ_LABELS)
    text_dim = int(text_store.dim)

    thread_sets: List[set[str]] = [set() for _ in range(n_memes)]
    occ_freq = np.zeros(n_memes, dtype=np.int32)

    t_counts = np.zeros((n_memes, n_t), dtype=np.float64)
    s_counts = np.zeros((n_memes, n_s), dtype=np.float64)
    f_counts = np.zeros((n_memes, n_f), dtype=np.float64)

    t_global = np.zeros(n_t, dtype=np.float64)
    s_global = np.zeros(n_s, dtype=np.float64)
    f_global = np.zeros(n_f, dtype=np.float64)
    c_global = np.zeros(n_c, dtype=np.float64)

    reply_sums = np.zeros((n_memes, text_dim), dtype=np.float64)
    reply_counts = np.zeros(n_memes, dtype=np.float64)

    meme_ids = train_df["meme_id"].to_numpy(dtype=np.int64)
    thread_ids = train_df["thread_id"].astype(str).tolist()
    weights = train_df["sample_weight"].to_numpy(dtype=np.float64)
    t_probs = np.vstack(train_df["target_probs"].to_numpy())
    s_probs = np.vstack(train_df["stance_probs"].to_numpy())
    f_probs = np.vstack(train_df["function_probs"].to_numpy())
    c_probs = np.vstack(train_df["ctx_req_probs"].to_numpy())
    has_creq = train_df["has_ctx_req_label"].to_numpy(dtype=bool)
    replies = train_df["reply_text"].astype(str).tolist()

    for i in range(len(train_df)):
        mid = int(meme_ids[i])
        w = float(weights[i])
        thread_sets[mid].add(thread_ids[i])
        occ_freq[mid] += 1

        t_counts[mid] += w * t_probs[i]
        s_counts[mid] += w * s_probs[i]
        f_counts[mid] += w * f_probs[i]

        t_global += w * t_probs[i]
        s_global += w * s_probs[i]
        f_global += w * f_probs[i]
        if has_creq[i]:
            c_global += w * c_probs[i]

        rep = replies[i].strip()
        if rep:
            vec, present = text_store.get_by_key(sha256_text(rep))
            if present > 0.0:
                reply_sums[mid] += vec.astype(np.float64)
                reply_counts[mid] += 1.0

    thread_freq = np.array([len(s) for s in thread_sets], dtype=np.int32)
    log_pop = np.log1p(thread_freq.astype(np.float32))
    probs_prior = (occ_freq.astype(np.float64) + 1.0) / float(occ_freq.sum() + n_memes)
    log_prior = np.log(probs_prior).astype(np.float32)

    t_prior = (t_global / max(float(t_global.sum()), 1e-8)).astype(np.float32)
    s_prior = (s_global / max(float(s_global.sum()), 1e-8)).astype(np.float32)
    f_prior = (f_global / max(float(f_global.sum()), 1e-8)).astype(np.float32)
    if float(c_global.sum()) > 0.0:
        c_prior = (c_global / float(c_global.sum())).astype(np.float32)
    else:
        c_prior = np.full(n_c, 1.0 / float(n_c), dtype=np.float32)

    prag_target = (t_counts + dirichlet_alpha * t_prior[None, :])
    prag_target = (prag_target / prag_target.sum(axis=1, keepdims=True)).astype(np.float32)

    prag_stance = (s_counts + dirichlet_alpha * s_prior[None, :])
    prag_stance = (prag_stance / prag_stance.sum(axis=1, keepdims=True)).astype(np.float32)

    prag_function = (f_counts + dirichlet_alpha * f_prior[None, :])
    prag_function = (prag_function / prag_function.sum(axis=1, keepdims=True)).astype(np.float32)

    reply_centroid = np.zeros((n_memes, text_dim), dtype=np.float32)
    has_reply = (reply_counts > 0).astype(np.float32)
    valid_reply_idx = np.where(reply_counts > 0)[0]
    if len(valid_reply_idx) > 0:
        means = reply_sums[valid_reply_idx] / reply_counts[valid_reply_idx, None]
        norms = np.linalg.norm(means, axis=1, keepdims=True)
        norms = np.maximum(norms, 1e-8)
        reply_centroid[valid_reply_idx] = (means / norms).astype(np.float32)

    return {
        "thread_freq": thread_freq,
        "occ_freq": occ_freq,
        "log_pop": log_pop,
        "log_prior": log_prior,
        "prag_target": prag_target,
        "prag_stance": prag_stance,
        "prag_function": prag_function,
        "prag_prior_target": t_prior,
        "prag_prior_stance": s_prior,
        "prag_prior_function": f_prior,
        "prag_prior_ctx_req": c_prior,
        "class_weight_target": _compute_class_weights(t_prior, power=class_weight_power),
        "class_weight_stance": _compute_class_weights(s_prior, power=class_weight_power),
        "class_weight_function": _compute_class_weights(f_prior, power=class_weight_power),
        "class_weight_ctx_req": _compute_class_weights(c_prior, power=class_weight_power),
        "reply_centroid": reply_centroid,
        "has_reply": has_reply,
    }


def save_meme_profiles(profiles: Dict[str, Any], path: str | Path) -> None:
    np.savez_compressed(path, **profiles)


def load_meme_profiles(path: str | Path) -> Dict[str, np.ndarray]:
    with np.load(path) as data:
        return {k: data[k] for k in data.files}
