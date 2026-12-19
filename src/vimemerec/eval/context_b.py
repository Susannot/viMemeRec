"""Zero-leakage evaluation on Clean context_B via internal 5-fold CV strictly inside clean_train_df."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd

from vimemerec.config import ViMemeConfig
from vimemerec.data.splits import assign_connected_folds, fit_meme_profiles
from vimemerec.eval.metrics import evaluate_stratified
from vimemerec.features.cache import load_embedding_stores
from vimemerec.models.scoring import (
    compute_c2c_scores,
    compute_frozen_context_vectors,
    compute_zeroshot_vl_scores,
    rank_topk_dedup,
)
from vimemerec.training.trainer import score_fold_ensemble, train_cv
from vimemerec.utils.io import ensure_dir, save_json
from vimemerec.utils.logging import get_logger

logger = get_logger(__name__)


def evaluate_clean_context_b(cfg: ViMemeConfig) -> pd.DataFrame:
    """Evaluate B0..M3 on untouched context_B using internal 5-fold CV strictly on clean_train_df."""
    pdir = Path(cfg.paths.processed_dir)
    rdir = ensure_dir(cfg.paths.reports_dir)
    cdir = Path(cfg.paths.checkpoints_dir)

    occ_df = pd.read_parquet(pdir / "occurrences_a.parquet")
    b_path = pdir / "queries_b.parquet"
    if not b_path.exists():
        raise FileNotFoundError(f"queries_b.parquet not found in {pdir}")
    b_df = pd.read_parquet(b_path)
    catalog_df = pd.read_parquet(pdir / "catalog.parquet")
    stores = load_embedding_stores(cfg)

    clean_train_df = occ_df[occ_df["is_clean_for_b"]].copy().reset_index(drop=True)
    clean_train_df["fold"] = assign_connected_folds(
        clean_train_df, n_folds=cfg.n_folds, seed=cfg.seed
    )
    logger.info(
        "Clean training pool for context_B: %d / %d occurrences (excluded %d overlapping rows); "
        "assigned internal %d-fold connected-component CV splits.",
        len(clean_train_df),
        len(occ_df),
        len(occ_df) - len(clean_train_df),
        cfg.n_folds,
    )

    val_b_df = b_df.copy()
    val_b_df["meme_id"] = val_b_df["gt_meme_id"]
    n_memes = len(catalog_df)

    # Fit profiles strictly on clean_train_df for baseline B0 and stratified frequency reporting
    profiles = fit_meme_profiles(
        clean_train_df,
        catalog_df,
        stores.text,
        dirichlet_alpha=cfg.training.dirichlet_alpha,
        class_weight_power=cfg.training.pragmatic_class_weight_power,
    )
    tr_freq = profiles.thread_freq

    rows: List[Dict[str, Any]] = []

    def _record(name: str, desc: str, top20: np.ndarray) -> None:
        strat = evaluate_stratified(top20, val_b_df, tr_freq)
        a = strat["all"]
        rows.append(
            {
                "Model": name,
                "Description": desc,
                "Recall@1": a["recall@1"],
                "Recall@5": a["recall@5"],
                "Recall@10": a["recall@10"],
                "Recall@20": a["recall@20"],
                "MRR@20": a["mrr@20"],
                "NDCG@20": a["ndcg@20"],
                "Seen_R@20": strat["seen_in_train"]["recall@20"],
                "EmptyText_R@20": strat["empty_text"]["recall@20"],
            }
        )
        logger.info(
            "[context_B | %s] R@20=%.4f | R@10=%.4f | MRR@20=%.4f | EmptyText_R@20=%.4f",
            name,
            a["recall@20"],
            a["recall@10"],
            a["mrr@20"],
            strat["empty_text"]["recall@20"],
        )

    # B0 Popularity
    b0_scores = np.broadcast_to(profiles.log_pop[None, :], (len(val_b_df), n_memes))
    _record(
        "B0_popularity",
        "Clean train-pool popularity Top-20",
        rank_topk_dedup(b0_scores, catalog_df, cfg.scoring.top_k),
    )

    # B1 Zero-shot VL + SigLIP2
    s_b1 = compute_zeroshot_vl_scores(val_b_df, catalog_df, stores)
    _record(
        "B1_zeroshot_vl",
        f"Zero-shot {cfg.features.vl_model} + SigLIP2",
        rank_topk_dedup(s_b1, catalog_df, cfg.scoring.top_k),
    )

    # B2 C2C kNN
    tr_ctx_vecs = compute_frozen_context_vectors(clean_train_df, stores)
    va_ctx_vecs = compute_frozen_context_vectors(val_b_df, stores)
    s_c2c = compute_c2c_scores(
        query_ctx_vecs=va_ctx_vecs,
        query_thread_ids=val_b_df["thread_id"].astype(str).tolist(),
        train_ctx_vecs=tr_ctx_vecs,
        train_thread_ids=clean_train_df["thread_id"].astype(str).tolist(),
        train_meme_ids=clean_train_df["meme_id"].to_numpy(dtype=np.int64),
        n_memes=n_memes,
        knn_neighbors=cfg.scoring.c2c_knn_neighbors,
        knn_temp=cfg.scoring.c2c_knn_temp,
    )
    _record(
        "B2_c2c_knn",
        "Leave-one-thread-out C2C kNN on clean A",
        rank_topk_dedup(s_c2c, catalog_df, cfg.scoring.top_k),
    )

    # Zero-leakage internal 5-fold CV strictly inside clean_train_df (early stopping & OOF calibration never touch context_B)
    clean_ckpt_root = ensure_dir(cdir / "clean_B_eval")

    train_cv(
        occ_df=clean_train_df,
        catalog_df=catalog_df,
        stores=stores,
        cfg=cfg,
        variant_name="M1_dual_only",
        use_pragmatic_override=False,
        checkpoints_root=clean_ckpt_root,
    )
    m1_fold_dirs = sorted(
        p for p in (clean_ckpt_root / "M1_dual_only").glob("fold_*") if (p / "best_model.pt").is_file()
    )
    s_m1, _ = score_fold_ensemble(
        query_df=val_b_df,
        train_pool_df=clean_train_df,
        catalog_df=catalog_df,
        stores=stores,
        fold_dirs=m1_fold_dirs,
        weights={"dual": 1.0},
        cfg=cfg,
    )
    _record(
        "M1_dual_only",
        "5-fold Dual-Encoder ensemble (strictly inside clean A)",
        rank_topk_dedup(s_m1, catalog_df, cfg.scoring.top_k),
    )

    m3_clean = train_cv(
        occ_df=clean_train_df,
        catalog_df=catalog_df,
        stores=stores,
        cfg=cfg,
        variant_name="M3_full_system",
        use_pragmatic_override=True,
        checkpoints_root=clean_ckpt_root,
    )
    clean_weights = m3_clean["calibrated_weights"]
    m3_fold_dirs = sorted(
        p for p in (clean_ckpt_root / "M3_full_system").glob("fold_*") if (p / "best_model.pt").is_file()
    )

    s_m2, _ = score_fold_ensemble(
        query_df=val_b_df,
        train_pool_df=clean_train_df,
        catalog_df=catalog_df,
        stores=stores,
        fold_dirs=m3_fold_dirs,
        weights={"dual": 1.0, "prag": float(clean_weights.get("prag", 0.25))},
        cfg=cfg,
    )
    _record(
        "M2_dual_pragmatic",
        "5-fold Dual-Encoder + Pragmatic Head ensemble (clean A)",
        rank_topk_dedup(s_m2, catalog_df, cfg.scoring.top_k),
    )

    s_m3, _ = score_fold_ensemble(
        query_df=val_b_df,
        train_pool_df=clean_train_df,
        catalog_df=catalog_df,
        stores=stores,
        fold_dirs=m3_fold_dirs,
        weights=clean_weights,
        cfg=cfg,
    )
    _record(
        "M3_full_system",
        "5-fold Full System (weights calibrated strictly on clean A OOF)",
        rank_topk_dedup(s_m3, catalog_df, cfg.scoring.top_k),
    )

    out_df = pd.DataFrame(rows)
    out_df.to_csv(rdir / "context_b_summary.csv", index=False)

    excluded_count = int(len(occ_df) - len(clean_train_df))
    md_lines = [
        "# ViMemeRec — Clean `context_B` Benchmark (Zero-Leakage Internal 5-Fold CV)",
        "",
        f"- **Validation Queries**: {len(val_b_df)} (untouched during early stopping and weight calibration)",
        f"- **Clean Training Pool**: {len(clean_train_df)} / {len(occ_df)} occurrences (`{excluded_count}` overlapping rows excluded)",
        f"- **Evaluation Protocol**: Internal {cfg.n_folds}-fold connected-component CV ensemble strictly inside `clean_train_df`; fusion weights calibrated strictly on clean OOF.",
        f"- **Clean OOF Fusion Weights**: `{clean_weights}`",
        "",
        "| Model | Description | R@1 | R@5 | R@10 | **R@20** | MRR@20 | NDCG@20 | Seen R@20 | EmptyText R@20 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        md_lines.append(
            f"| `{r['Model']}` | {r['Description']} | {r['Recall@1']:.4f} | {r['Recall@5']:.4f} | "
            f"{r['Recall@10']:.4f} | **{r['Recall@20']:.4f}** | {r['MRR@20']:.4f} | "
            f"{r['NDCG@20']:.4f} | {r['Seen_R@20']:.4f} | {r['EmptyText_R@20']:.4f} |"
        )
    (rdir / "context_b_summary.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    save_json(
        {
            "clean_train_occs": int(len(clean_train_df)),
            "excluded_overlap_occs": excluded_count,
            "weights": clean_weights,
            "rows": rows,
        },
        rdir / "context_b_summary.json",
    )
    logger.info("Saved Clean context_B benchmark to %s", rdir / "context_b_summary.md")
    return out_df
