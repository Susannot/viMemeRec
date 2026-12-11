#!/usr/bin/env python3
"""Step 5: Leak-free evaluation on Clean context_B (196 queries; 170 overlapping threads excluded from train)."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd

from vimemerec.config import load_config
from vimemerec.data.splits import fit_meme_profiles
from vimemerec.eval.metrics import evaluate_rankings, evaluate_stratified
from vimemerec.models.scoring import (
    compute_c2c_scores,
    compute_frozen_context_vectors,
    compute_zeroshot_vl_scores,
    fuse_scores,
    rank_topk_dedup,
)
from vimemerec.training.trainer import load_embedding_stores, train_single_fold
from vimemerec.utils.io import ensure_dir, load_json, save_json
from vimemerec.utils.logging import get_logger

logger = get_logger("05_eval_context_b")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate leak-free models on Clean context_B.")
    parser.add_argument("--config", default="configs/default.yaml", help="Path to YAML config.")
    parser.add_argument("--override", nargs="*", default=[], help="Dotted key=value overrides.")
    args = parser.parse_args()

    cfg = load_config(args.config, overrides=args.override)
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

    clean_train_df = occ_df[occ_df["is_clean_for_b"]].reset_index(drop=True)
    logger.info(
        "Clean training pool for context_B: %d / %d occurrences (excluded %d overlapping rows)",
        len(clean_train_df),
        len(occ_df),
        len(occ_df) - len(clean_train_df),
    )

    # Align GT column name for unified evaluation
    val_b_df = b_df.copy()
    val_b_df["meme_id"] = val_b_df["gt_meme_id"]
    gt_b = val_b_df["meme_id"].to_numpy(dtype=np.int64)
    n_memes = len(catalog_df)

    # Fit profiles strictly on clean_train_df
    profiles = fit_meme_profiles(
        clean_train_df,
        catalog_df,
        stores["text"],
        dirichlet_alpha=cfg.training.dirichlet_alpha,
        class_weight_power=cfg.training.pragmatic_class_weight_power,
    )
    tr_freq = profiles["thread_freq"]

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
    b0_scores = np.broadcast_to(profiles["log_pop"][None, :], (len(val_b_df), n_memes))
    _record("B0_popularity", "Clean train-pool popularity Top-20", rank_topk_dedup(b0_scores, catalog_df, cfg.scoring.top_k))

    # B1 Zero-shot VL + SigLIP2
    s_b1 = compute_zeroshot_vl_scores(
        val_b_df, catalog_df, stores["vl_ctx"], stores["vl_meme"], stores["siglip"]
    )
    _record("B1_zeroshot_vl", f"Zero-shot {cfg.features.vl_model} + SigLIP2", rank_topk_dedup(s_b1, catalog_df, cfg.scoring.top_k))

    # B2 C2C kNN
    tr_ctx_vecs = compute_frozen_context_vectors(clean_train_df, stores["vl_ctx"], stores["siglip"], stores["text"])
    va_ctx_vecs = compute_frozen_context_vectors(val_b_df, stores["vl_ctx"], stores["siglip"], stores["text"])
    s_c2c = compute_c2c_scores(
        query_ctx_vecs=va_ctx_vecs,
        query_thread_ids=val_b_df["thread_id"].astype(str).tolist(),
        train_ctx_vecs=tr_ctx_vecs,
        train_thread_ids=clean_train_df["thread_id"].astype(str).tolist(),
        train_meme_ids=clean_train_df["meme_id"].to_numpy(dtype=np.int64),
        n_memes=n_memes,
        top_k=cfg.scoring.c2c_top_k,
        knn_neighbors=cfg.scoring.c2c_knn_neighbors,
        knn_temp=cfg.scoring.c2c_knn_temp,
    )
    _record("B2_c2c_knn", "Leave-one-thread-out C2C kNN on clean A", rank_topk_dedup(s_c2c, catalog_df, cfg.scoring.top_k))

    # M1 Dual-Only trained on clean_train_df
    res_m1 = train_single_fold(
        train_df=clean_train_df,
        val_df=val_b_df,
        catalog_df=catalog_df,
        stores=stores,
        cfg=cfg,
        fold_name="clean_B/M1_dual_only",
        save_dir=cdir / "clean_B_eval" / "M1_dual_only",
        use_pragmatic_override=False,
        compute_c2c=False,
    )
    _record("M1_dual_only", "Dual-Encoder only trained on clean A", rank_topk_dedup(res_m1["s_dual"], catalog_df, cfg.scoring.top_k))

    # M2 + M3 trained on clean_train_df (using OOF calibrated weights from M3 CV if available)
    res_m3 = train_single_fold(
        train_df=clean_train_df,
        val_df=val_b_df,
        catalog_df=catalog_df,
        stores=stores,
        cfg=cfg,
        fold_name="clean_B/M3_full_system",
        save_dir=cdir / "clean_B_eval" / "M3_full_system",
        use_pragmatic_override=True,
        compute_c2c=False,
    )
    w_file = cdir / "M3_full_system" / "calibrated_weights.json"
    weights = load_json(w_file) if w_file.exists() else dict(cfg.scoring.default_weights)

    s_m2 = fuse_scores(
        res_m3["s_dual"],
        res_m3["s_prag"],
        None,
        None,
        {"dual": 1.0, "prag": weights.get("prag", 0.25)},
    )
    _record("M2_dual_pragmatic", "Dual-Encoder + Pragmatic Head trained on clean A", rank_topk_dedup(s_m2, catalog_df, cfg.scoring.top_k))

    s_c2c_learned = compute_c2c_scores(
        query_ctx_vecs=res_m3["val_e_ctx"],
        query_thread_ids=val_b_df["thread_id"].astype(str).tolist(),
        train_ctx_vecs=res_m3["train_e_ctx"],
        train_thread_ids=clean_train_df["thread_id"].astype(str).tolist(),
        train_meme_ids=clean_train_df["meme_id"].to_numpy(dtype=np.int64),
        n_memes=n_memes,
        top_k=cfg.scoring.c2c_top_k,
        knn_neighbors=cfg.scoring.c2c_knn_neighbors,
        knn_temp=cfg.scoring.c2c_knn_temp,
    )
    s_m3 = fuse_scores(
        res_m3["s_dual"],
        res_m3["s_prag"],
        s_c2c,
        profiles["log_pop"],
        weights,
        s_c2c_learned=s_c2c_learned,
        s_zeroshot=s_b1,
    )
    _record("M3_full_system", "Full System (with CV calibrated weights)", rank_topk_dedup(s_m3, catalog_df, cfg.scoring.top_k))

    out_df = pd.DataFrame(rows)
    out_df.to_csv(rdir / "context_b_summary.csv", index=False)

    md_lines = [
        "# ViMemeRec — Clean `context_B` Benchmark (Zero Thread/Image Overlap)",
        "",
        f"- **Validation Queries**: {len(val_b_df)} (`196` total, `170` overlapping threads excluded from training pool)",
        f"- **Fusion Weights Used**: `{weights}`",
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
    save_json({"weights": weights, "rows": rows}, rdir / "context_b_summary.json")
    logger.info("Saved Clean context_B benchmark to %s", rdir / "context_b_summary.md")


if __name__ == "__main__":
    main()
