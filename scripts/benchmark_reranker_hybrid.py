"""
Phase 6 Reranker Benchmark on top of Hybrid Search:
Compares:
1. Hybrid Search Weighted (no reranker)
2. Hybrid Search + Baseline CrossEncoder (unpretrained BGE-small head)
3. Hybrid Search + Fine-Tuned CrossEncoder (models/minilm_ft)
4. Hybrid Search + Lightweight Pairwise Reranker (models/lightweight_reranker/model.pkl)

Outputs:
- results/reranker_hybrid_comparison.csv
- results/reranker_hybrid_comparison.json
- results/reranker_comparison.png
"""

from __future__ import annotations

import json
import math
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config_loader import get_path, load_config, resolve_path
from rerank import rerank
from retriever import search_passages


def _compute_metrics(ranks: list[int | None], k_values: list[int]) -> dict[str, float]:
    out: dict[str, float] = {}
    for k in k_values:
        hits = [1.0 if (r is not None and r <= k) else 0.0 for r in ranks]
        precisions = [(1.0 / k) if (r is not None and r <= k) else 0.0 for r in ranks]
        ndcgs = [(1.0 / math.log2(r + 1)) if (r is not None and r <= k) else 0.0 for r in ranks]
        out[f"precision@{k}"] = round(float(np.mean(precisions)), 4)
        out[f"recall@{k}"] = round(float(np.mean(hits)), 4)
        out[f"hit_rate@{k}"] = round(float(np.mean(hits)), 4)
        out[f"ndcg@{k}"] = round(float(np.mean(ndcgs)), 4)
    k_max = max(k_values)
    out[f"mrr@{k_max}"] = round(float(np.mean([(1.0 / r) if (r is not None and r <= k_max) else 0.0 for r in ranks])), 4)
    return out


def run_reranker_comparison() -> dict[str, Any]:
    cfg = load_config()
    processed_dir = get_path("processed_dir", cfg)
    results_dir = get_path("results_dir", cfg)
    results_dir.mkdir(parents=True, exist_ok=True)

    k_values = [int(k) for k in cfg["evaluation"]["k_values"]]
    base_model = cfg["reranker"]["model_name"]
    neural_ft_path = resolve_path(cfg["reranker"].get("neural_artifact_path", "models/minilm_ft"))
    lw_path = resolve_path(cfg["reranker"]["artifact_path"])

    test_df = pd.read_csv(processed_dir / "questions_split.csv")
    test_df = test_df[test_df["split"] == "test"].reset_index(drop=True)

    # Retrieve Hybrid candidate pool once per query so all rerankers score identical candidates
    pools = []
    for _, row in test_df.iterrows():
        cands = search_passages(
            query=row["question"],
            role="Administrator",
            retrieve_k=20,
            top_k=20,
            use_reranker=False,
            mode="hybrid",
        )
        pools.append((row["question"], row["response_id"], cands))

    configs = [
        ("hybrid_no_rerank", "Hybrid Weighted (No Reranker)", None, False),
        ("hybrid_baseline_ce", "Hybrid + Baseline CrossEncoder (Pre-FT)", base_model, True),
    ]
    if neural_ft_path.is_dir() and any(neural_ft_path.iterdir()):
        configs.append(("hybrid_neural_ft", "Hybrid + Fine-Tuned CrossEncoder (CPU 1-layer)", str(neural_ft_path), True))
    if lw_path.is_file():
        configs.append(("hybrid_lightweight_rerank", "Hybrid + Lightweight Pairwise Reranker", str(lw_path), True))

    rows = []
    for key, label, model_path, do_rerank in configs:
        ranks: list[int | None] = []
        for q, gold_rid, cands in pools:
            ranked = rerank(q, cands, model_path=model_path, top_n=10) if do_rerank else cands[:10]
            rids = [h["response_id"] for h in ranked]
            ranks.append(rids.index(gold_rid) + 1 if gold_rid in rids else None)
        m = _compute_metrics(ranks, k_values)
        rows.append({"config": key, "label": label, "n_queries": len(pools), **m})

    df_out = pd.DataFrame(rows)
    df_out.to_csv(results_dir / "reranker_hybrid_comparison.csv", index=False)
    df_out.to_csv(results_dir / "reranker_comparison.csv", index=False)

    payload = {
        "requested_cross_encoder": base_model,
        "neural_finetuned_artifact": str(neural_ft_path) if neural_ft_path.exists() else None,
        "lightweight_reranker_artifact": str(lw_path) if lw_path.exists() else None,
        "candidate_pool_k": 20,
        "test_queries": len(pools),
        "results": rows,
    }
    (results_dir / "reranker_hybrid_comparison.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (results_dir / "reranker_comparison.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # Plot comparison chart
    fig, ax = plt.subplots(figsize=(10.2, 5.0))
    metrics = ["recall@1", "recall@3", "recall@5", "ndcg@5", "mrr@10"]
    labels = ["Recall@1", "Recall@3", "Recall@5", "NDCG@5", "MRR@10"]
    x = np.arange(len(labels))
    n_cfg = len(df_out)
    width = 0.8 / max(1, n_cfg)
    colors = ["#3B82F6", "#94A3B8", "#F59E0B", "#10B981"]
    for i, (_, r) in enumerate(df_out.iterrows()):
        vals = [r[m] for m in metrics]
        bars = ax.bar(x + (i - (n_cfg - 1) / 2) * width, vals, width, label=r["label"], color=colors[i % len(colors)])
        for b in bars:
            h = b.get_height()
            ax.annotate(f"{h:.3f}", (b.get_x() + b.get_width() / 2, h), ha="center", va="bottom", fontsize=7, xytext=(0, 2), textcoords="offset points")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontweight="bold")
    ax.set_ylim(0.0, 1.12)
    ax.set_ylabel("Score")
    ax.set_title("Reranker Comparison on Hybrid Search Candidates (Test Split N=176)", fontweight="bold")
    ax.legend(fontsize=8, loc="lower right")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(results_dir / "reranker_comparison.png", dpi=150)
    plt.close(fig)

    print(df_out[["label", "precision@1", "recall@1", "recall@5", "ndcg@5", "mrr@10"]].to_string(index=False))
    return payload


if __name__ == "__main__":
    run_reranker_comparison()
