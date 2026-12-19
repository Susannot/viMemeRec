"""Version-independent connected-component k-fold splits, clean context_B exclusion, and MemeProfiles."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd

from vimemerec.data.schemas import (
    CTX_REQ_LABELS,
    FUNCTION_LABELS,
    STANCE_LABELS,
    TARGET_LABELS,
)
from vimemerec.utils.io import save_json, sha256_text
from vimemerec.utils.logging import get_logger

logger = get_logger(__name__)


def extract_row_sha_lists(
    df: pd.DataFrame,
    list_col: str,
    fallback_single_col: str,
) -> List[List[str]]:
    """Extract per-row list of non-empty image SHA-256 strings from DataFrame columns."""
    if list_col in df.columns:
        out: List[List[str]] = []
        for val in df[list_col].tolist():
            if val is None:
                out.append([])
            elif isinstance(val, (list, tuple, np.ndarray)):
                out.append([str(x).strip() for x in val if x is not None and str(x).strip()])
            elif isinstance(val, str) and val.strip():
                out.append([val.strip()])
            else:
                out.append([])
        return out
    if fallback_single_col in df.columns:
        return [[str(x).strip()] if x and str(x).strip() else [] for x in df[fallback_single_col].tolist()]
    return [[] for _ in range(len(df))]


def _collect_all_context_img_shas(df: pd.DataFrame) -> set[str]:
    shas: set[str] = set()
    for lst in extract_row_sha_lists(df, "root_img_shas", "root_img_sha"):
        shas.update(lst)
    for lst in extract_row_sha_lists(df, "parent_img_shas", "parent_img_sha"):
        shas.update(lst)
    return shas


def _assert_zero_overlap(
    df_train: pd.DataFrame,
    df_val: pd.DataFrame,
    split_name: str,
    check_parent_text: bool = False,
) -> None:
    """Assert zero overlap on thread_id, all root/parent context images, and non-empty root_text."""
    train_threads = set(df_train["thread_id"].astype(str))
    val_threads = set(df_val["thread_id"].astype(str))
    overlap_threads = train_threads & val_threads
    if overlap_threads:
        raise AssertionError(
            f"[{split_name}] Thread leakage detected: {len(overlap_threads)} shared thread_ids!"
        )

    train_imgs = _collect_all_context_img_shas(df_train)
    val_imgs = _collect_all_context_img_shas(df_val)
    overlap_imgs = train_imgs & val_imgs
    if overlap_imgs:
        raise AssertionError(
            f"[{split_name}] Context image leakage detected: {len(overlap_imgs)} shared image SHAs!"
        )

    train_rtxt = {t for t in df_train["root_text"].astype(str) if t.strip()}
    val_rtxt = {t for t in df_val["root_text"].astype(str) if t.strip()}
    overlap_rtxt = train_rtxt & val_rtxt
    if overlap_rtxt:
        raise AssertionError(
            f"[{split_name}] Root text leakage detected: {len(overlap_rtxt)} shared root_texts!"
        )

    if check_parent_text:
        train_ptxt = {
            t for t in (df_train["root_text"].astype(str).tolist() + df_train["parent_text"].astype(str).tolist())
            if t.strip()
        }
        val_ptxt = {
            t for t in (df_val["root_text"].astype(str).tolist() + df_val["parent_text"].astype(str).tolist())
            if t.strip()
        }
        overlap_ptxt = train_ptxt & val_ptxt
        if overlap_ptxt:
            raise AssertionError(
                f"[{split_name}] Text leakage with context_B detected: {len(overlap_ptxt)} shared texts!"
            )


def _compute_connected_components(df: pd.DataFrame) -> Tuple[List[int], Dict[int, List[int]]]:
    """Group rows by Union-Find over thread_id, all root/parent image SHAs, and non-empty root_text."""
    n = len(df)
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb

    tids = df["thread_id"].astype(str).tolist()
    r_texts = df["root_text"].astype(str).tolist()
    p_texts = df["parent_text"].astype(str).tolist()
    r_shas_list = extract_row_sha_lists(df, "root_img_shas", "root_img_sha")
    p_shas_list = extract_row_sha_lists(df, "parent_img_shas", "parent_img_sha")

    anchor_owner: Dict[str, int] = {}
    for i in range(n):
        anchors: List[str] = [f"tid:{tids[i]}"]
        for s in r_shas_list[i]:
            anchors.append(f"img:{s}")
        for s in p_shas_list[i]:
            anchors.append(f"img:{s}")
        if r_texts[i].strip():
            anchors.append(f"rtxt:{sha256_text(r_texts[i])}")
        elif not r_shas_list[i] and p_texts[i].strip():
            anchors.append(f"ptxt_rootless:{sha256_text(p_texts[i])}")

        for anchor in anchors:
            prev = anchor_owner.get(anchor)
            if prev is not None:
                union(i, prev)
            else:
                anchor_owner[anchor] = i

    roots = [find(i) for i in range(n)]
    comp_members: Dict[int, List[int]] = defaultdict(list)
    for idx, r in enumerate(roots):
        comp_members[r].append(idx)
    return roots, comp_members


def assign_connected_folds(
    df: pd.DataFrame,
    n_folds: int = 5,
    seed: int = 42,
) -> np.ndarray:
    """Assign deterministic, library-version-independent connected-component folds via SHA-256."""
    if len(df) == 0:
        return np.zeros(0, dtype=np.int32)

    _, comp_members = _compute_connected_components(df)
    tids = df["thread_id"].astype(str).tolist()

    # Build deterministic component descriptors keyed by canonical smallest thread_id
    comps: List[Tuple[str, int, str, List[int]]] = []
    for members in comp_members.values():
        canonical_key = min(tids[m] for m in members)
        tie_hash = sha256_text(f"{seed}:{canonical_key}")
        comps.append((canonical_key, len(members), tie_hash, members))

    # Largest-first greedy load-balancing with deterministic SHA-256 tie-breaking
    comps.sort(key=lambda item: (-item[1], item[2]))
    fold_totals = [0] * int(n_folds)
    folds = np.full(len(df), -1, dtype=np.int32)

    for canonical_key, size, _, members in comps:
        best_fold = min(
            range(int(n_folds)),
            key=lambda f: (fold_totals[f], sha256_text(f"{seed}:{f}:{canonical_key}")),
        )
        fold_totals[best_fold] += size
        for m in members:
            folds[m] = best_fold

    assert (folds >= 0).all(), "Every row must be assigned a fold!"
    return folds


def build_and_save_splits(
    processed_dir: str | Path,
    n_folds: int = 5,
    seed: int = 42,
) -> Dict[str, Any]:
    """Assign connected-component 5-fold CV labels and clean-for-B mask to occurrences_a.parquet."""
    pdir = Path(processed_dir)
    occ_df = pd.read_parquet(pdir / "occurrences_a.parquet")
    b_path = pdir / "queries_b.parquet"
    b_df = pd.read_parquet(b_path) if b_path.exists() else None

    roots, comp_members = _compute_connected_components(occ_df)
    occ_df["group_id"] = [f"grp_{r:05d}" for r in roots]
    occ_df["fold"] = assign_connected_folds(occ_df, n_folds=n_folds, seed=seed)

    fold_stats: List[Dict[str, Any]] = []
    for f in range(n_folds):
        tr = occ_df[occ_df["fold"] != f]
        va = occ_df[occ_df["fold"] == f]
        _assert_zero_overlap(tr, va, f"fold_{f}", check_parent_text=False)
        train_memes = set(tr["meme_id"].tolist())
        seen_in_train_ratio = float(va["meme_id"].isin(train_memes).mean())
        fold_stats.append(
            {
                "fold": f,
                "train_occs": int(len(tr)),
                "val_occs": int(len(va)),
                "val_threads": int(va["thread_id"].nunique()),
                "val_groups": int(va["group_id"].nunique()),
                "seen_in_train_meme_ratio": round(seen_in_train_ratio, 4),
            }
        )

    # Secondary clean context_B mask (zero overlap on thread_id, all context images, root_text, parent_text)
    if b_df is not None and len(b_df) > 0:
        b_threads = set(b_df["thread_id"].astype(str))
        b_imgs = _collect_all_context_img_shas(b_df)
        b_texts = {
            t
            for t in (b_df["root_text"].astype(str).tolist() + b_df["parent_text"].astype(str).tolist())
            if t.strip()
        }

        occ_tids = occ_df["thread_id"].astype(str).tolist()
        occ_r_shas = extract_row_sha_lists(occ_df, "root_img_shas", "root_img_sha")
        occ_p_shas = extract_row_sha_lists(occ_df, "parent_img_shas", "parent_img_sha")
        occ_r_txt = occ_df["root_text"].astype(str).tolist()
        occ_p_txt = occ_df["parent_text"].astype(str).tolist()

        dirty_roots: set[int] = set()
        for i, comp_root in enumerate(roots):
            row_imgs = set(occ_r_shas[i]) | set(occ_p_shas[i])
            if (
                occ_tids[i] in b_threads
                or bool(row_imgs & b_imgs)
                or (occ_r_txt[i].strip() and occ_r_txt[i] in b_texts)
                or (occ_p_txt[i].strip() and occ_p_txt[i] in b_texts)
            ):
                dirty_roots.add(comp_root)

        is_clean = np.array([r not in dirty_roots for r in roots], dtype=bool)
        occ_df["is_clean_for_b"] = is_clean
        clean_train_df = occ_df[occ_df["is_clean_for_b"]]
        _assert_zero_overlap(clean_train_df, b_df, "clean_for_context_b", check_parent_text=True)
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
        "connected_components": int(len(comp_members)),
        "fold_stats": fold_stats,
        "clean_for_b_train_occs": clean_for_b_count,
        "excluded_overlap_with_b_occs": excluded_for_b_count,
    }
    save_json(summary, pdir / "splits_summary.json")
    logger.info(
        "Built %d deterministic connected-component folds (%d groups) and clean_for_b (%d train occs, %d excluded)",
        n_folds,
        len(comp_members),
        clean_for_b_count,
        excluded_for_b_count,
    )
    return summary


@dataclass
class MemeProfiles:
    """Typed fold-local empirical meme statistics (strictly fitted on a training split)."""

    thread_freq: np.ndarray
    occ_freq: np.ndarray
    log_pop: np.ndarray
    log_prior: np.ndarray
    prag_target: np.ndarray
    prag_stance: np.ndarray
    prag_function: np.ndarray
    prag_prior_target: np.ndarray
    prag_prior_stance: np.ndarray
    prag_prior_function: np.ndarray
    prag_prior_ctx_req: np.ndarray
    class_weight_target: np.ndarray
    class_weight_stance: np.ndarray
    class_weight_function: np.ndarray
    class_weight_ctx_req: np.ndarray
    reply_centroid: np.ndarray
    has_reply: np.ndarray

    def to_dict(self) -> Dict[str, np.ndarray]:
        return {
            "thread_freq": self.thread_freq,
            "occ_freq": self.occ_freq,
            "log_pop": self.log_pop,
            "log_prior": self.log_prior,
            "prag_target": self.prag_target,
            "prag_stance": self.prag_stance,
            "prag_function": self.prag_function,
            "prag_prior_target": self.prag_prior_target,
            "prag_prior_stance": self.prag_prior_stance,
            "prag_prior_function": self.prag_prior_function,
            "prag_prior_ctx_req": self.prag_prior_ctx_req,
            "class_weight_target": self.class_weight_target,
            "class_weight_stance": self.class_weight_stance,
            "class_weight_function": self.class_weight_function,
            "class_weight_ctx_req": self.class_weight_ctx_req,
            "reply_centroid": self.reply_centroid,
            "has_reply": self.has_reply,
        }

    def prag_matrix(self, dim: str) -> np.ndarray:
        return getattr(self, f"prag_{dim}")

    def prag_prior(self, dim: str) -> np.ndarray:
        return getattr(self, f"prag_prior_{dim}")

    def class_weights_dict(self) -> Dict[str, np.ndarray]:
        return {
            "target": self.class_weight_target,
            "stance": self.class_weight_stance,
            "function": self.class_weight_function,
            "ctx_req": self.class_weight_ctx_req,
        }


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
) -> MemeProfiles:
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

    prag_target = t_counts + dirichlet_alpha * t_prior[None, :]
    prag_target = (prag_target / prag_target.sum(axis=1, keepdims=True)).astype(np.float32)

    prag_stance = s_counts + dirichlet_alpha * s_prior[None, :]
    prag_stance = (prag_stance / prag_stance.sum(axis=1, keepdims=True)).astype(np.float32)

    prag_function = f_counts + dirichlet_alpha * f_prior[None, :]
    prag_function = (prag_function / prag_function.sum(axis=1, keepdims=True)).astype(np.float32)

    reply_centroid = np.zeros((n_memes, text_dim), dtype=np.float32)
    has_reply = (reply_counts > 0).astype(np.float32)
    valid_reply_idx = np.where(reply_counts > 0)[0]
    if len(valid_reply_idx) > 0:
        means = reply_sums[valid_reply_idx] / reply_counts[valid_reply_idx, None]
        norms = np.linalg.norm(means, axis=1, keepdims=True)
        norms = np.maximum(norms, 1e-8)
        reply_centroid[valid_reply_idx] = (means / norms).astype(np.float32)

    return MemeProfiles(
        thread_freq=thread_freq,
        occ_freq=occ_freq,
        log_pop=log_pop,
        log_prior=log_prior,
        prag_target=prag_target,
        prag_stance=prag_stance,
        prag_function=prag_function,
        prag_prior_target=t_prior,
        prag_prior_stance=s_prior,
        prag_prior_function=f_prior,
        prag_prior_ctx_req=c_prior,
        class_weight_target=_compute_class_weights(t_prior, power=class_weight_power),
        class_weight_stance=_compute_class_weights(s_prior, power=class_weight_power),
        class_weight_function=_compute_class_weights(f_prior, power=class_weight_power),
        class_weight_ctx_req=_compute_class_weights(c_prior, power=class_weight_power),
        reply_centroid=reply_centroid,
        has_reply=has_reply,
    )


def save_meme_profiles(profiles: MemeProfiles, path: str | Path) -> None:
    np.savez_compressed(path, **profiles.to_dict())


def load_meme_profiles(path: str | Path) -> MemeProfiles:
    with np.load(path) as data:
        return MemeProfiles(**{k: data[k] for k in data.files})
