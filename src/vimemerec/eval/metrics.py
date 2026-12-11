"""Ranking metrics (Recall@K, MRR@20, NDCG@20) and stratified evaluation slices."""

from __future__ import annotations

from typing import Dict, Sequence

import numpy as np
import pandas as pd


def evaluate_rankings(
    top_k_meme_ids: np.ndarray,
    gt_meme_ids: np.ndarray,
    ks: Sequence[int] = (1, 5, 10, 20),
) -> Dict[str, float]:
    """Compute Recall@K (Hit Rate@K), MRR@20, and NDCG@20 for single-GT meme recommendation."""
    n = len(gt_meme_ids)
    if n == 0:
        out: Dict[str, float] = {"count": 0}
        for k in ks:
            out[f"recall@{k}"] = 0.0
        out["mrr@20"] = 0.0
        out["ndcg@20"] = 0.0
        return out

    max_k = top_k_meme_ids.shape[1]
    ranks = np.full(n, -1, dtype=np.int32)
    for i in range(n):
        gt = int(gt_meme_ids[i])
        if gt < 0:
            continue
        row = top_k_meme_ids[i]
        matches = np.where(row == gt)[0]
        if len(matches) > 0:
            ranks[i] = int(matches[0]) + 1  # 1-indexed rank

    metrics: Dict[str, float] = {"count": int(n)}
    for k in ks:
        eff_k = min(k, max_k)
        hits = (ranks > 0) & (ranks <= eff_k)
        metrics[f"recall@{k}"] = float(np.mean(hits))

    valid_20 = (ranks > 0) & (ranks <= min(20, max_k))
    mrr_vals = np.where(valid_20, 1.0 / np.maximum(ranks, 1), 0.0)
    ndcg_vals = np.where(valid_20, 1.0 / np.log2(np.maximum(ranks, 1) + 1.0), 0.0)
    metrics["mrr@20"] = float(np.mean(mrr_vals))
    metrics["ndcg@20"] = float(np.mean(ndcg_vals))
    return metrics


def _get_gt_meme_ids(df: pd.DataFrame) -> np.ndarray:
    if "meme_id" in df.columns:
        return df["meme_id"].to_numpy(dtype=np.int64)
    if "gt_meme_id" in df.columns:
        return df["gt_meme_id"].to_numpy(dtype=np.int64)
    raise KeyError("Expected 'meme_id' or 'gt_meme_id' column in validation dataframe.")


def evaluate_stratified_from_freqs(
    top_k_meme_ids: np.ndarray,
    df: pd.DataFrame,
    gt_freqs: np.ndarray,
) -> Dict[str, Dict[str, float]]:
    """Compute overall and stratified metrics using per-row train-fold GT meme frequencies."""
    gt_ids = _get_gt_meme_ids(df)
    has_root_txt = df["has_root_text"].to_numpy(dtype=bool)
    has_parent_txt = df["has_parent_text"].to_numpy(dtype=bool)
    empty_text = (~has_root_txt) & (~has_parent_txt)
    with_text = ~empty_text

    slices = {
        "all": np.ones(len(df), dtype=bool),
        "seen_in_train": gt_freqs >= 1,
        "head_ge10": gt_freqs >= 10,
        "mid_2_to_9": (gt_freqs >= 2) & (gt_freqs <= 9),
        "tail_1": gt_freqs == 1,
        "unseen_0": gt_freqs == 0,
        "empty_text": empty_text,
        "with_text": with_text,
    }
    return {name: evaluate_rankings(top_k_meme_ids[mask], gt_ids[mask]) for name, mask in slices.items()}


def evaluate_stratified(
    top_k_meme_ids: np.ndarray,
    val_df: pd.DataFrame,
    train_thread_freq: np.ndarray,
) -> Dict[str, Dict[str, float]]:
    """Compute overall and stratified metrics (Seen, Head/Mid/Tail, Empty-Text vs With-Text)."""
    gt_ids = _get_gt_meme_ids(val_df)
    gt_freqs = np.array(
        [int(train_thread_freq[mid]) if 0 <= mid < len(train_thread_freq) else 0 for mid in gt_ids],
        dtype=np.int32,
    )
    return evaluate_stratified_from_freqs(top_k_meme_ids, val_df, gt_freqs)
