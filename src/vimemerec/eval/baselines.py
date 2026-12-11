"""6-tier baseline and ablation evaluation ladder (B0 -> B1 -> B2 -> M1 -> M2 -> M3)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from vimemerec.config import ViMemeConfig
from vimemerec.data.dataset import EmbeddingStore
from vimemerec.data.splits import fit_meme_profiles
from vimemerec.eval.metrics import evaluate_rankings, evaluate_stratified
from vimemerec.models.scoring import (
    compute_c2c_scores,
    compute_frozen_context_vectors,
    compute_zeroshot_vl_scores,
    rank_topk_dedup,
)
from vimemerec.utils.io import ensure_dir, load_json, save_json
from vimemerec.utils.logging import get_logger

logger = get_logger(__name__)


def run_cv_baselines(
    occ_df: pd.DataFrame,
    catalog_df: pd.DataFrame,
    stores: Dict[str, EmbeddingStore],
    cfg: ViMemeConfig,
) -> Dict[str, Any]:
    """Evaluate B0 (Popularity), B1 (Zero-Shot VL+SigLIP2), and B2 (C2C kNN) on 5-fold CV."""
    n_occ = len(occ_df)
    n_memes = len(catalog_df)
    n_folds = int(cfg.n_folds)
    gt_ids = occ_df["meme_id"].to_numpy(dtype=np.int64)

    top20_b0 = np.zeros((n_occ, cfg.scoring.top_k), dtype=np.int64)
    top20_b2 = np.zeros((n_occ, cfg.scoring.top_k), dtype=np.int64)
    oof_train_freq = np.zeros(n_occ, dtype=np.int32)

    # B1 (Zero-Shot) has no training parameters; evaluate directly on all queries
    logger.info("[Baselines] Computing B1_zeroshot_vl on %d occurrences...", n_occ)
    s_b1 = compute_zeroshot_vl_scores(
        occ_df,
        catalog_df,
        vl_ctx_store=stores["vl_ctx"],
        vl_meme_store=stores["vl_meme"],
        siglip_store=stores["siglip"],
    )
    top20_b1 = rank_topk_dedup(s_b1, catalog_df, k=cfg.scoring.top_k)

    # Precompute frozen context vectors once for B2 C2C kNN
    all_ctx_vecs = compute_frozen_context_vectors(
        occ_df, stores["vl_ctx"], stores["siglip"], stores["text"]
    )
    all_threads = occ_df["thread_id"].astype(str).tolist()
    all_mids = occ_df["meme_id"].to_numpy(dtype=np.int64)

    for f in range(n_folds):
        val_mask = (occ_df["fold"] == f).to_numpy()
        tr_idx = np.where(~val_mask)[0]
        va_idx = np.where(val_mask)[0]
        train_df = occ_df.iloc[tr_idx]

        # B0 Popularity strictly from fold's train_df
        profiles = fit_meme_profiles(
            train_df,
            catalog_df,
            stores["text"],
            dirichlet_alpha=cfg.training.dirichlet_alpha,
        )
        tr_freq = profiles["thread_freq"]
        oof_train_freq[va_idx] = np.array([tr_freq[m] for m in gt_ids[va_idx]], dtype=np.int32)

        b0_scores = np.broadcast_to(profiles["log_pop"][None, :], (len(va_idx), n_memes))
        top20_b0[va_idx] = rank_topk_dedup(b0_scores, catalog_df, k=cfg.scoring.top_k)

        # B2 C2C kNN strictly from fold's train_df
        s_c2c = compute_c2c_scores(
            query_ctx_vecs=all_ctx_vecs[va_idx],
            query_thread_ids=[all_threads[i] for i in va_idx],
            train_ctx_vecs=all_ctx_vecs[tr_idx],
            train_thread_ids=[all_threads[i] for i in tr_idx],
            train_meme_ids=all_mids[tr_idx],
            n_memes=n_memes,
            top_k=cfg.scoring.c2c_top_k,
            knn_neighbors=cfg.scoring.c2c_knn_neighbors,
            knn_temp=cfg.scoring.c2c_knn_temp,
        )
        top20_b2[va_idx] = rank_topk_dedup(s_c2c, catalog_df, k=cfg.scoring.top_k)

    results = {
        "B0_popularity": _summarize_oof("B0_popularity", top20_b0, occ_df, oof_train_freq),
        "B1_zeroshot_vl": _summarize_oof("B1_zeroshot_vl", top20_b1, occ_df, oof_train_freq),
        "B2_c2c_knn": _summarize_oof("B2_c2c_knn", top20_b2, occ_df, oof_train_freq),
    }

    rdir = ensure_dir(cfg.paths.reports_dir)
    save_json(results, rdir / "cv_baselines.json")
    for k, v in results.items():
        all_m = v["all"]
        logger.info(
            "[%s] OOF R@20=%.4f | R@10=%.4f | R@5=%.4f | MRR@20=%.4f | Seen_R@20=%.4f | EmptyText_R@20=%.4f",
            k,
            all_m["recall@20"],
            all_m["recall@10"],
            all_m["recall@5"],
            all_m["mrr@20"],
            v["seen_in_train"]["recall@20"],
            v["empty_text"]["recall@20"],
        )
    return results


def _summarize_oof(
    name: str,
    top20_ids: np.ndarray,
    occ_df: pd.DataFrame,
    oof_train_freq: np.ndarray,
) -> Dict[str, Dict[str, float]]:
    gt_ids = occ_df["meme_id"].to_numpy(dtype=np.int64)
    has_root_txt = occ_df["has_root_text"].to_numpy(dtype=bool)
    has_parent_txt = occ_df["has_parent_text"].to_numpy(dtype=bool)
    empty_text = (~has_root_txt) & (~has_parent_txt)
    slices = {
        "all": np.ones(len(occ_df), dtype=bool),
        "seen_in_train": oof_train_freq >= 1,
        "head_ge10": oof_train_freq >= 10,
        "mid_2_to_9": (oof_train_freq >= 2) & (oof_train_freq <= 9),
        "tail_1": oof_train_freq == 1,
        "empty_text": empty_text,
        "with_text": ~empty_text,
    }
    return {s: evaluate_rankings(top20_ids[m], gt_ids[m]) for s, m in slices.items()}


def export_ablation_ladder(cfg: ViMemeConfig) -> pd.DataFrame:
    """Assemble full 6-tier ablation summary (B0..M3) into CSV and Markdown report."""
    rdir = ensure_dir(cfg.paths.reports_dir)
    cdir = Path(cfg.paths.checkpoints_dir)

    rows: List[Dict[str, Any]] = []

    baselines_file = rdir / "cv_baselines.json"
    if baselines_file.exists():
        b_res = load_json(baselines_file)
        for model_key, desc in [
            ("B0_popularity", "Global train-fold popularity Top-20"),
            ("B1_zeroshot_vl", f"Zero-shot {cfg.features.vl_model} + SigLIP2"),
            ("B2_c2c_knn", "Leave-one-thread-out Softmax-kNN Context-to-Context"),
        ]:
            if model_key in b_res:
                rows.append(_row_from_stratified(model_key, desc, b_res[model_key]))

    m1_file = cdir / "M1_dual_only" / "cv_summary.json"
    if m1_file.exists():
        m1 = load_json(m1_file)
        m1_strat = m1.get("oof_stratified_dual_only") or m1["oof_stratified"]
        rows.append(
            _row_from_stratified(
                "M1_dual_only",
                "Trained Dual-Encoder (5,903-way Logit-Adjusted InfoNCE only)",
                m1_strat,
                override_all=m1["oof_dual_only"],
            )
        )

    m3_file = cdir / "M3_full_system" / "cv_summary.json"
    if m3_file.exists():
        m3 = load_json(m3_file)
        if "oof_stratified_m2" in m3:
            rows.append(
                _row_from_stratified(
                    "M2_dual_pragmatic",
                    "Dual-Encoder + Class-Balanced Pragmatic Head + PMI s_prag",
                    m3["oof_stratified_m2"],
                    override_all=m3["oof_dual_pragmatic"],
                )
            )
        else:
            rows.append(
                {
                    "Model": "M2_dual_pragmatic",
                    "Description": "Dual-Encoder + Class-Balanced Pragmatic Head + PMI s_prag",
                    "Recall@1": m3["oof_dual_pragmatic"]["recall@1"],
                    "Recall@5": m3["oof_dual_pragmatic"]["recall@5"],
                    "Recall@10": m3["oof_dual_pragmatic"]["recall@10"],
                    "Recall@20": m3["oof_dual_pragmatic"]["recall@20"],
                    "MRR@20": m3["oof_dual_pragmatic"]["mrr@20"],
                    "NDCG@20": m3["oof_dual_pragmatic"]["ndcg@20"],
                    "Seen_R@20": None,
                    "Tail1_R@20": None,
                    "EmptyText_R@20": None,
                }
            )
        rows.append(
            _row_from_stratified(
                "M3_full_system",
                "Full System (6-Channel Dual + PMI Prag + C2C + ZeroShot + Pop)",
                m3["oof_stratified"],
            )
        )

    df = pd.DataFrame(rows)
    df.to_csv(rdir / "ablation_summary.csv", index=False)

    md_lines = [
        "# ViMemeRec — 5-Fold Cross-Validation Ablation Summary",
        "",
        f"- **VLM Backbone**: `{cfg.features.vl_model}` (MRL dim `{cfg.features.vl_mrl_dim}`)",
        f"- **Vision Backbone**: `{cfg.features.siglip_model}`",
        f"- **Text Backbone**: `{cfg.features.text_model}`",
        "",
        "| Model | Description | R@1 | R@5 | R@10 | **R@20** | MRR@20 | NDCG@20 | Seen R@20 | Tail(1) R@20 | EmptyText R@20 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        def _fmt(v: Any) -> str:
            return f"{v:.4f}" if isinstance(v, (int, float)) and v is not None else "—"

        md_lines.append(
            f"| `{r['Model']}` | {r['Description']} | {_fmt(r['Recall@1'])} | {_fmt(r['Recall@5'])} | "
            f"{_fmt(r['Recall@10'])} | **{_fmt(r['Recall@20'])}** | {_fmt(r['MRR@20'])} | "
            f"{_fmt(r['NDCG@20'])} | {_fmt(r['Seen_R@20'])} | {_fmt(r['Tail1_R@20'])} | {_fmt(r['EmptyText_R@20'])} |"
        )

    (rdir / "ablation_summary.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    logger.info("Exported ablation ladder to %s", rdir / "ablation_summary.md")
    return df


def _row_from_stratified(
    name: str,
    desc: str,
    strat: Dict[str, Dict[str, float]],
    override_all: Optional[Dict[str, float]] = None,
) -> Dict[str, Any]:
    a = override_all if override_all is not None else strat["all"]
    return {
        "Model": name,
        "Description": desc,
        "Recall@1": a["recall@1"],
        "Recall@5": a["recall@5"],
        "Recall@10": a["recall@10"],
        "Recall@20": a["recall@20"],
        "MRR@20": a["mrr@20"],
        "NDCG@20": a["ndcg@20"],
        "Seen_R@20": strat.get("seen_in_train", {}).get("recall@20"),
        "Tail1_R@20": strat.get("tail_1", {}).get("recall@20"),
        "EmptyText_R@20": strat.get("empty_text", {}).get("recall@20"),
    }
