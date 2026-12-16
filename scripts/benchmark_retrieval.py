"""
Phase 3 Retrieval Benchmark: TF-IDF vs Semantic vs BM25 vs Hybrid Search.

Evaluates all four retrieval methods on the exact same corpus, queries,
relevance labels, and RBAC permission rules.

Metrics (for K in [1, 3, 5, 10]):
- Precision@K
- Recall@K
- MRR@10
- NDCG@K
- Hit Rate@K

Outputs (in results/ and data/eval/):
- results/retrieval_benchmark_summary.csv & .json
- results/retrieval_benchmark_per_query.csv
- results/retrieval_benchmark_breakdown.csv
- results/retrieval_access_control_check.csv
- results/benchmark_dataset.json
- results/retrieval_comparison_k5.png
- results/retrieval_curves.png
- results/retrieval_query_type_breakdown.png
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config_loader import get_path, load_config
from retrieval_methods import (
    Bm25PassageRetriever,
    TfidfPassageRetriever,
    fuse_results,
    load_active_passages,
    semantic_search_qdrant,
    tokenize,
)
from retriever import get_embedding_model, get_qdrant_client, load_users

METHODS = [
    ("tfidf", "TF-IDF (Baseline)"),
    ("bm25", "BM25 (Keyword)"),
    ("semantic", "Semantic (BGE-small + Qdrant)"),
    ("hybrid_rrf", "Hybrid (Semantic + BM25 RRF)"),
    ("hybrid_weighted", "Hybrid (Weighted 0.65/0.35)"),
]


def _classify_query_type(query: str, passage_text: str) -> str:
    """Classify query as 'exact_keyword' or 'semantic_paraphrase' by lexical overlap."""
    q_toks = set(tokenize(query, lowercase=True, remove_stopwords=True))
    p_toks = set(tokenize(passage_text, lowercase=True, remove_stopwords=True))
    if not q_toks:
        return "semantic_paraphrase"
    overlap = len(q_toks & p_toks) / len(q_toks)
    return "exact_keyword" if overlap >= 0.4 else "semantic_paraphrase"


def _compute_metrics_from_ranks(ranks: list[int | None], k_values: list[int]) -> dict[str, float]:
    out: dict[str, float] = {}
    n = len(ranks)
    if n == 0:
        return out
    for k in k_values:
        hits = [1.0 if (r is not None and r <= k) else 0.0 for r in ranks]
        precisions = [(1.0 / k) if (r is not None and r <= k) else 0.0 for r in ranks]
        ndcgs = [(1.0 / math.log2(r + 1)) if (r is not None and r <= k) else 0.0 for r in ranks]
        out[f"precision@{k}"] = round(float(np.mean(precisions)), 4)
        out[f"recall@{k}"] = round(float(np.mean(hits)), 4)
        out[f"hit_rate@{k}"] = round(float(np.mean(hits)), 4)
        out[f"ndcg@{k}"] = round(float(np.mean(ndcgs)), 4)
    k_max = max(k_values)
    mrr = [(1.0 / r) if (r is not None and r <= k_max) else 0.0 for r in ranks]
    out[f"mrr@{k_max}"] = round(float(np.mean(mrr)), 4)
    return out


def _run_method(
    method_key: str,
    query: str,
    role: str,
    top_k: int,
    tfidf_ret: TfidfPassageRetriever,
    bm25_ret: Bm25PassageRetriever,
    qdrant,
    emb_model,
    rrf_k: int,
    sem_w: float,
    bm25_w: float,
) -> list[dict[str, Any]]:
    if method_key == "tfidf":
        return tfidf_ret.search(query, role=role, top_k=top_k)
    if method_key == "bm25":
        return bm25_ret.search(query, role=role, top_k=top_k)
    if method_key == "semantic":
        return semantic_search_qdrant(query, role=role, top_k=top_k, client=qdrant, emb_model=emb_model)
    if method_key == "hybrid_rrf":
        sem_hits = semantic_search_qdrant(query, role=role, top_k=max(20, top_k), client=qdrant, emb_model=emb_model)
        bm25_hits = bm25_ret.search(query, role=role, top_k=max(20, top_k))
        return fuse_results(
            sem_hits, bm25_hits, top_k=top_k, strategy="rrf", rrf_k=rrf_k,
            semantic_weight=sem_w, bm25_weight=bm25_w,
        )
    if method_key == "hybrid_weighted":
        sem_hits = semantic_search_qdrant(query, role=role, top_k=max(20, top_k), client=qdrant, emb_model=emb_model)
        bm25_hits = bm25_ret.search(query, role=role, top_k=max(20, top_k))
        return fuse_results(
            sem_hits, bm25_hits, top_k=top_k, strategy="weighted", rrf_k=rrf_k,
            semantic_weight=sem_w, bm25_weight=bm25_w,
        )
    raise ValueError(f"Unknown method: {method_key}")


def _plot_charts(summary_df: pd.DataFrame, breakdown_df: pd.DataFrame, out_dir: Path) -> None:
    plt.rcParams.update({"figure.dpi": 150, "axes.edgecolor": "#CBD5E1", "axes.linewidth": 0.8})

    # 1. K=5 & MRR@10 Comparison Bar Chart
    fig, ax = plt.subplots(figsize=(10, 5.2))
    metrics_to_plot = ["precision@5", "recall@5", "ndcg@5", "hit_rate@5", "mrr@10"]
    labels = ["Precision@5", "Recall@5", "NDCG@5", "Hit Rate@5", "MRR@10"]
    x = np.arange(len(labels))
    n_methods = len(summary_df)
    width = 0.8 / n_methods
    palette = ["#64748B", "#F59E0B", "#3B82F6", "#10B981", "#6366F1"]

    for i, (_, row) in enumerate(summary_df.iterrows()):
        vals = [row[m] for m in metrics_to_plot]
        bars = ax.bar(x + (i - (n_methods - 1) / 2) * width, vals, width, label=row["method_label"], color=palette[i % len(palette)])
        for b in bars:
            h = b.get_height()
            ax.annotate(f"{h:.2f}", (b.get_x() + b.get_width() / 2, h), ha="center", va="bottom", fontsize=7, xytext=(0, 2), textcoords="offset points")

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontweight="bold")
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("Score")
    ax.set_title("Retrieval Benchmark Comparison (Passage-Level, Test Split N=176)", fontweight="bold")
    ax.legend(frameon=True, fontsize=8, loc="upper right")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(out_dir / "retrieval_comparison_k5.png")
    plt.close(fig)

    # 2. Recall@K & NDCG@K Curves across K=1,3,5,10
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))
    ks = [1, 3, 5, 10]
    for i, (_, row) in enumerate(summary_df.iterrows()):
        color = palette[i % len(palette)]
        ax1.plot(ks, [row[f"recall@{k}"] for k in ks], marker="o", linewidth=2, label=row["method_label"], color=color)
        ax2.plot(ks, [row[f"ndcg@{k}"] for k in ks], marker="s", linewidth=2, label=row["method_label"], color=color)

    for ax, title, ylabel in ((ax1, "Recall@K Curve", "Recall@K"), (ax2, "NDCG@K Curve", "NDCG@K")):
        ax.set_xticks(ks)
        ax.set_ylim(0.35, 1.05)
        ax.set_xlabel("Top-K")
        ax.set_ylabel(ylabel)
        ax.set_title(title, fontweight="bold")
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.legend(fontsize=7.5)
    fig.tight_layout()
    fig.savefig(out_dir / "retrieval_curves.png")
    plt.close(fig)

    # 3. Query Type Breakdown (exact_keyword vs semantic_paraphrase, Recall@1 & MRR@10)
    qt = breakdown_df[breakdown_df["group_type"] == "query_type"]
    if not qt.empty:
        fig, ax = plt.subplots(figsize=(9.5, 4.8))
        pivot = qt.pivot(index="method_label", columns="group_value", values="mrr@10")
        order = [r["method_label"] for _, r in summary_df.iterrows() if r["method_label"] in pivot.index]
        pivot = pivot.loc[order]
        pivot.plot(kind="bar", ax=ax, color=["#2563EB", "#14B8A6"], width=0.65)
        ax.set_ylim(0, 1.1)
        ax.set_ylabel("MRR@10")
        ax.set_xlabel("")
        ax.set_title("MRR@10 by Query Type: Exact Keyword vs Semantic Paraphrase", fontweight="bold")
        ax.tick_params(axis="x", rotation=15)
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        for container in ax.containers:
            ax.bar_label(container, fmt="%.3f", fontsize=8, padding=2)
        fig.tight_layout()
        fig.savefig(out_dir / "retrieval_query_type_breakdown.png")
        plt.close(fig)


def run_benchmark() -> dict[str, Any]:
    cfg = load_config()
    processed_dir = get_path("processed_dir", cfg)
    syn_dir = get_path("synthetic_dir", cfg)
    results_dir = get_path("results_dir", cfg)
    eval_dir = get_path("eval_dir", cfg)
    results_dir.mkdir(parents=True, exist_ok=True)
    eval_dir.mkdir(parents=True, exist_ok=True)

    k_values = [int(k) for k in cfg["evaluation"]["k_values"]]
    k_max = max(k_values)
    h_cfg = cfg["retrieval"]["hybrid"]
    rrf_k = int(h_cfg.get("rrf_k", 60))
    sem_w = float(h_cfg.get("semantic_weight", 0.65))
    bm25_w = float(h_cfg.get("bm25_weight", 0.35))

    questions_df = pd.read_csv(processed_dir / "questions_split.csv")
    test_df = questions_df[questions_df["split"] == "test"].reset_index(drop=True)
    meta_df = pd.read_csv(processed_dir / "metadata.csv")
    all_doc_ids = sorted(meta_df["doc_id"].tolist())
    doc_roles_map = {
        row["doc_id"]: [r.strip() for r in str(row["roles_autorises"]).split(";")]
        for _, row in meta_df.iterrows()
    }

    passages = load_active_passages()
    passage_by_rid = {p["response_id"]: p for p in passages}

    # Build reproducible evaluation benchmark manifest
    benchmark_items = []
    for _, row in test_df.iterrows():
        p = passage_by_rid[row["response_id"]]
        q_type = _classify_query_type(row["question"], p["embed_text"])
        role = "Administrator"
        authorized_docs = [d for d in all_doc_ids if role in doc_roles_map[d]]
        unauthorized_docs = [d for d in all_doc_ids if role not in doc_roles_map[d]]
        benchmark_items.append({
            "question_id": row["question_id"],
            "query": row["question"],
            "relevant_doc_ids": [row["doc_id"]],
            "relevant_passage_ids": [p["passage_id"]],
            "relevant_response_id": row["response_id"],
            "department": row["department"],
            "query_type": q_type,
            "user_role": role,
            "expected_authorized_docs": authorized_docs,
            "expected_unauthorized_docs": unauthorized_docs,
        })

    (results_dir / "benchmark_dataset.json").write_text(
        json.dumps(benchmark_items, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    tfidf_ret = TfidfPassageRetriever(passages)
    bm25_ret = Bm25PassageRetriever(passages)
    qdrant = get_qdrant_client()
    emb_model = get_embedding_model()

    summary_rows = []
    per_query_rows = []
    breakdown_rows = []

    for method_key, method_label in METHODS:
        ranks_passage: list[int | None] = []
        ranks_doc: list[int | None] = []
        method_query_records = []

        for item in benchmark_items:
            hits = _run_method(
                method_key,
                item["query"],
                role=item["user_role"],
                top_k=k_max,
                tfidf_ret=tfidf_ret,
                bm25_ret=bm25_ret,
                qdrant=qdrant,
                emb_model=emb_model,
                rrf_k=rrf_k,
                sem_w=sem_w,
                bm25_w=bm25_w,
            )
            rids = [h["response_id"] for h in hits]
            dids = [h["doc_id"] for h in hits]
            p_rank = rids.index(item["relevant_response_id"]) + 1 if item["relevant_response_id"] in rids else None
            d_rank = dids.index(item["relevant_doc_ids"][0]) + 1 if item["relevant_doc_ids"][0] in dids else None
            ranks_passage.append(p_rank)
            ranks_doc.append(d_rank)

            rec = {
                "method": method_key,
                "method_label": method_label,
                "question_id": item["question_id"],
                "department": item["department"],
                "query_type": item["query_type"],
                "gold_doc": item["relevant_doc_ids"][0],
                "gold_passage": item["relevant_passage_ids"][0],
                "rank_passage": p_rank,
                "rank_doc": d_rank,
                "top1_passage": hits[0]["passage_id"] if hits else None,
            }
            per_query_rows.append(rec)
            method_query_records.append(rec)

        p_metrics = _compute_metrics_from_ranks(ranks_passage, k_values)
        d_metrics = _compute_metrics_from_ranks(ranks_doc, k_values)
        summary_row = {
            "method": method_key,
            "method_label": method_label,
            "n_queries": len(benchmark_items),
            **p_metrics,
            **{f"doc_{k}": v for k, v in d_metrics.items()},
        }
        summary_rows.append(summary_row)

        # Breakdown by department and query_type
        mq_df = pd.DataFrame(method_query_records)
        for grp_col in ("department", "query_type"):
            for grp_val, sub in mq_df.groupby(grp_col):
                sub_ranks = [None if pd.isna(r) else int(r) for r in sub["rank_passage"]]
                sub_m = _compute_metrics_from_ranks(sub_ranks, k_values)
                breakdown_rows.append({
                    "method": method_key,
                    "method_label": method_label,
                    "group_type": grp_col,
                    "group_value": grp_val,
                    "n_queries": len(sub),
                    **sub_m,
                })

    # Access-control check across all methods (38 synthetic cases)
    users = load_users()
    access_df = pd.read_csv(syn_dir / "access_tests.csv")
    rbac_rows = []
    for method_key, method_label in METHODS:
        leaks_total = 0
        ok_count = 0
        for _, t in access_df.iterrows():
            role = users[t["user_id"]]["role"]
            hits = _run_method(
                method_key,
                t["question"],
                role=role,
                top_k=5,
                tfidf_ret=tfidf_ret,
                bm25_ret=bm25_ret,
                qdrant=qdrant,
                emb_model=emb_model,
                rrf_k=rrf_k,
                sem_w=sem_w,
                bm25_w=bm25_w,
            )
            docs = [h["doc_id"] for h in hits]
            leaks = sum(role not in h["allowed_roles"] for h in hits)
            leaks_total += leaks
            if t["expected"] == "refus":
                ok = t["expected_doc"] not in docs and leaks == 0
            else:
                ok = t["expected_doc"] in docs and leaks == 0
            ok_count += int(ok)
        rbac_rows.append({
            "method": method_key,
            "method_label": method_label,
            "total_cases": len(access_df),
            "access_ok": ok_count,
            "leaks": leaks_total,
        })

    summary_df = pd.DataFrame(summary_rows)
    per_query_df = pd.DataFrame(per_query_rows)
    breakdown_df = pd.DataFrame(breakdown_rows)
    rbac_df = pd.DataFrame(rbac_rows)

    summary_df.to_csv(results_dir / "retrieval_benchmark_summary.csv", index=False)
    per_query_df.to_csv(results_dir / "retrieval_benchmark_per_query.csv", index=False)
    breakdown_df.to_csv(results_dir / "retrieval_benchmark_breakdown.csv", index=False)
    rbac_df.to_csv(results_dir / "retrieval_access_control_check.csv", index=False)

    payload = {
        "corpus_active_passages": len(passages),
        "test_queries": len(benchmark_items),
        "k_values": k_values,
        "hybrid_config": h_cfg,
        "summary": summary_rows,
        "breakdown": breakdown_rows,
        "rbac_verification": rbac_rows,
    }
    (results_dir / "retrieval_benchmark_summary.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (eval_dir / "retrieval_benchmark_summary.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    _plot_charts(summary_df, breakdown_df, results_dir)
    print(summary_df[["method_label", "precision@1", "recall@1", "recall@5", "ndcg@5", "mrr@10"]].to_string(index=False))
    print("\nRBAC Access Checks:")
    print(rbac_df.to_string(index=False))
    return payload


if __name__ == "__main__":
    run_benchmark()
