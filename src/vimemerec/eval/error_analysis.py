"""Error analysis, pragmatic head metrics, and qualitative examples for Oral Defense."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

from vimemerec.config import ViMemeConfig
from vimemerec.data.schemas import (
    CTX_REQ_LABELS,
    FUNCTION_LABELS,
    STANCE_LABELS,
    TARGET_LABELS,
)
from vimemerec.utils.io import ensure_dir
from vimemerec.utils.logging import get_logger

logger = get_logger(__name__)


def generate_error_analysis(
    occ_df: pd.DataFrame,
    catalog_df: pd.DataFrame,
    cfg: ViMemeConfig,
    variant_name: str = "M3_full_system",
) -> Path:
    """Generate reports/error_analysis.md and reports/error_cases.csv from OOF predictions."""
    vdir = Path(cfg.paths.checkpoints_dir) / variant_name
    rdir = ensure_dir(cfg.paths.reports_dir)
    oof_path = vdir / "oof_predictions.npz"
    if not oof_path.exists():
        raise FileNotFoundError(f"OOF predictions not found at {oof_path}. Run scripts/04_train_cv.py first.")

    oof = np.load(oof_path)
    top20 = oof["top20_m3"] if "top20_m3" in oof.files else oof["top20_full"]
    oof_train_freq = oof["oof_train_freq"]

    ordered_cat = catalog_df.sort_values("meme_id").reset_index(drop=True)
    id_to_fname = ordered_cat["meme_filename"].astype(str).tolist()

    gt_ids = occ_df["meme_id"].to_numpy(dtype=np.int64)
    n = len(occ_df)

    # Identify global top-20 frequent meme IDs for popular-sticker overtake diagnostics
    global_counts = np.bincount(gt_ids, minlength=len(ordered_cat))
    popular_top20 = set(np.argsort(-global_counts)[:20].tolist())

    # 1. Pragmatic auxiliary head evaluation
    prag_metrics: Dict[str, Dict[str, float]] = {}
    prag_specs = [
        ("target", "target_probs", TARGET_LABELS, None),
        ("stance", "stance_probs", STANCE_LABELS, None),
        ("function", "function_probs", FUNCTION_LABELS, None),
        ("ctx_req", "ctx_req_probs", CTX_REQ_LABELS, "has_ctx_req_label"),
    ]
    pred_labels: Dict[str, List[str]] = {}
    gt_labels: Dict[str, List[str]] = {}

    for key, prob_col, vocab, mask_col in prag_specs:
        gt_probs = np.vstack(occ_df[prob_col].to_numpy())
        gt_idx = np.argmax(gt_probs, axis=1)
        gt_labels[key] = [vocab[i] for i in gt_idx]
        arr_key = f"prag_prob_{key}"
        if arr_key in oof.files:
            pr_probs = oof[arr_key].astype(np.float32)
            pr_idx = np.argmax(pr_probs, axis=1)
            pred_labels[key] = [vocab[i] for i in pr_idx]
            if mask_col is not None:
                m = occ_df[mask_col].to_numpy(dtype=bool)
                y_true, y_pred = gt_idx[m], pr_idx[m]
            else:
                y_true, y_pred = gt_idx, pr_idx
            prag_metrics[key] = {
                "accuracy": float(accuracy_score(y_true, y_pred)),
                "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
            }
        else:
            pred_labels[key] = ["N/A"] * n

    # 2. Failure taxonomy on misses (rank > 20)
    ranks = np.full(n, -1, dtype=np.int32)
    for i in range(n):
        matches = np.where(top20[i] == gt_ids[i])[0]
        if len(matches) > 0:
            ranks[i] = int(matches[0]) + 1

    hits_mask = ranks > 0
    misses_mask = ~hits_mask
    n_misses = int(misses_mask.sum())

    unseen_miss = int((misses_mask & (oof_train_freq == 0)).sum())
    tail_miss = int((misses_mask & (oof_train_freq == 1)).sum())
    empty_txt_miss = int(
        (misses_mask & (~occ_df["has_root_text"].to_numpy()) & (~occ_df["has_parent_text"].to_numpy())).sum()
    )
    pop_overtake = int(
        sum(
            1
            for i in np.where(misses_mask)[0]
            if int(top20[i, 0]) in popular_top20 and int(gt_ids[i]) not in popular_top20
        )
    )
    prag_mismatch = 0
    if "stance" in prag_metrics and "function" in prag_metrics:
        for i in np.where(misses_mask)[0]:
            if (
                pred_labels["stance"][i] != gt_labels["stance"][i]
                or pred_labels["function"][i] != gt_labels["function"][i]
            ):
                prag_mismatch += 1

    # 3. Export qualitative error cases (all rows summary CSV + 10 hits + 10 misses in Markdown)
    case_rows: List[Dict[str, Any]] = []
    for i in range(n):
        row = occ_df.iloc[i]
        top1_id = int(top20[i, 0])
        case_rows.append(
            {
                "occ_id": int(row["occ_id"]),
                "fold": int(row["fold"]),
                "hit_at_20": bool(hits_mask[i]),
                "rank": int(ranks[i]),
                "gt_meme": id_to_fname[int(gt_ids[i])],
                "gt_train_thread_freq": int(oof_train_freq[i]),
                "top1_pred": id_to_fname[top1_id],
                "top3_preds": ";".join(id_to_fname[int(m)] for m in top20[i, :3]),
                "empty_text": bool((not row["has_root_text"]) and (not row["has_parent_text"])),
                "root_text": str(row["root_text"])[:100],
                "parent_text": str(row["parent_text"])[:100],
                "gt_target": gt_labels["target"][i],
                "pred_target": pred_labels["target"][i],
                "gt_stance": gt_labels["stance"][i],
                "pred_stance": pred_labels["stance"][i],
                "gt_function": gt_labels["function"][i],
                "pred_function": pred_labels["function"][i],
            }
        )
    cases_df = pd.DataFrame(case_rows)
    cases_df.to_csv(rdir / "error_cases.csv", index=False)

    # Pick diverse hits & misses for Markdown report
    hit_samples = cases_df[cases_df["hit_at_20"] & (cases_df["rank"] <= 5)].head(10)
    miss_seen = cases_df[(~cases_df["hit_at_20"]) & (cases_df["gt_train_thread_freq"] >= 2)].head(5)
    miss_tail = cases_df[(~cases_df["hit_at_20"]) & (cases_df["gt_train_thread_freq"] == 1)].head(5)
    miss_samples = pd.concat([miss_seen, miss_tail], ignore_index=True)

    md: List[str] = [
        f"# ViMemeRec — Error Analysis & Pragmatic Diagnostics ({variant_name})",
        "",
        f"- **Total OOF Occurrences**: {n}",
        f"- **Hits@20**: {int(hits_mask.sum())} ({float(hits_mask.mean()):.2%})",
        f"- **Misses@20**: {n_misses} ({1.0 - float(hits_mask.mean()):.2%})",
        "",
        "## 1. Pragmatic Head Classification Performance (OOF)",
        "",
        "| Dimension | Accuracy | Macro-F1 |",
        "|---|---:|---:|",
    ]
    for key, m in prag_metrics.items():
        md.append(f"| `{key}` | {m['accuracy']:.4f} | {m['macro_f1']:.4f} |")

    md.extend(
        [
            "",
            "## 2. Failure Taxonomy (Among Misses@20)",
            "",
            f"| Failure Category | Count | % of Misses ({n_misses}) |",
            "|---|---:|---:|",
            f"| Unseen GT meme in train fold (`freq == 0`) | {unseen_miss} | {unseen_miss / max(1, n_misses):.1%} |",
            f"| Single-occurrence tail GT meme (`freq == 1`) | {tail_miss} | {tail_miss / max(1, n_misses):.1%} |",
            f"| Image-only / empty-text context | {empty_txt_miss} | {empty_txt_miss / max(1, n_misses):.1%} |",
            f"| Top-1 overtaken by Global Top-20 popular meme | {pop_overtake} | {pop_overtake / max(1, n_misses):.1%} |",
            f"| Pragmatic mismatch (`stance` or `function`) | {prag_mismatch} | {prag_mismatch / max(1, n_misses):.1%} |",
            "",
            "## 3. Qualitative Examples — Top Hits (Oral Defense)",
            "",
            "| occ_id | Rank | Root / Parent Text | GT Meme | GT (Target / Stance / Func) | Pred (Target / Stance / Func) |",
            "|---|---:|---|---|---|---|",
        ]
    )
    for _, r in hit_samples.iterrows():
        ctx_txt = f"{r['root_text']} // {r['parent_text']}".strip(" /") or "[IMAGE-ONLY CONTEXT]"
        ctx_txt = ctx_txt.replace("|", " ").replace("\n", " ")[:70]
        md.append(
            f"| {r['occ_id']} | {r['rank']} | {ctx_txt} | `{r['gt_meme']}` | "
            f"{r['gt_target']}/{r['gt_stance']}/{r['gt_function']} | "
            f"{r['pred_target']}/{r['pred_stance']}/{r['pred_function']} |"
        )

    md.extend(
        [
            "",
            "## 4. Qualitative Examples — Misses (Oral Defense)",
            "",
            "| occ_id | GT Train Freq | Root / Parent Text | GT Meme | Top-1 Pred | GT (S/F) vs Pred (S/F) |",
            "|---|---:|---|---|---|---|",
        ]
    )
    for _, r in miss_samples.iterrows():
        ctx_txt = f"{r['root_text']} // {r['parent_text']}".strip(" /") or "[IMAGE-ONLY CONTEXT]"
        ctx_txt = ctx_txt.replace("|", " ").replace("\n", " ")[:70]
        md.append(
            f"| {r['occ_id']} | {r['gt_train_thread_freq']} | {ctx_txt} | `{r['gt_meme']}` | `{r['top1_pred']}` | "
            f"{r['gt_stance']}/{r['gt_function']} vs {r['pred_stance']}/{r['pred_function']} |"
        )

    out_md = rdir / "error_analysis.md"
    out_md.write_text("\n".join(md) + "\n", encoding="utf-8")
    logger.info("Saved error analysis to %s and %s", out_md, rdir / "error_cases.csv")
    return out_md
