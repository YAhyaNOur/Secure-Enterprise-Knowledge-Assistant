"""
Phase 4 & Professor's Benchmark Evaluation:
Computes Retrieval-independent Generation, Citation, Faithfulness, Relevance,
Correctness, and Refusal metrics, and produces a unified evaluation report.

Outputs:
- results/generation_evaluation.json
- results/generation_evaluation_details.csv
- results/refusal_evaluation.csv
- results/unified_evaluation_summary.json & .csv
- results/generation_evaluation_chart.png
- results/refusal_evaluation_chart.png
"""

from __future__ import annotations

import argparse
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config_loader import get_path, load_config
from generation_metrics import (
    evaluate_answer_correctness,
    evaluate_answer_relevance,
    evaluate_citation_precision,
    evaluate_faithfulness,
)
from rag import answer_question
from retriever import get_embedding_model


def _backup_existing(path: Path) -> None:
    if path.exists():
        ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        backup = path.with_name(f"{path.stem}.bak_{ts}{path.suffix}")
        shutil.copy2(path, backup)


def _plot_generation_and_refusal(summary: dict[str, Any], out_dir: Path) -> None:
    plt.rcParams.update({"figure.dpi": 150, "axes.edgecolor": "#CBD5E1"})

    # 1. Generation Quality Metrics Chart
    gen = summary["generation_metrics"]
    fig, ax = plt.subplots(figsize=(8.8, 4.6))
    labels = [
        "Faithfulness",
        "Answer\nRelevance",
        "Answer\nCorrectness",
        "Token F1",
        "ROUGE-L",
        "Citation\nPrecision",
        "Claim Cite\nCoverage",
    ]
    vals = [
        gen["faithfulness"],
        gen["answer_relevance"],
        gen["answer_correctness"],
        gen["answer_correctness_token_f1"],
        gen["answer_correctness_rouge_l"],
        gen["citation_precision"],
        gen["claim_citation_coverage"],
    ]
    colors = ["#10B981", "#3B82F6", "#6366F1", "#8B5CF6", "#0EA5E9", "#14B8A6", "#059669"]
    bars = ax.bar(labels, vals, color=colors, width=0.58)
    for b in bars:
        h = b.get_height()
        ax.annotate(f"{h:.3f}", (b.get_x() + b.get_width() / 2, h), ha="center", va="bottom", fontsize=8.5, xytext=(0, 3), textcoords="offset points")
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("Score")
    ax.set_title("RAG Generation, Groundedness & Citation Evaluation", fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(out_dir / "generation_evaluation_chart.png")
    plt.close(fig)

    # 2. Refusal & Access-Control Metrics Chart
    ref = summary["refusal_metrics"]
    fig, ax = plt.subplots(figsize=(8.5, 4.5))
    r_labels = [
        "Correct Refusal\n(Unanswerable)",
        "Incorrect Answer\n(Unanswerable)",
        "Answer Rate\n(Answerable)",
        "False Refusal\n(Answerable)",
        "RBAC Access\nAccuracy (38)",
    ]
    r_vals = [
        ref["unanswerable_correct_refusal_rate"],
        ref["unanswerable_incorrect_answer_rate"],
        ref["answerable_answer_rate"],
        ref["answerable_false_refusal_rate"],
        ref["access_control_accuracy"],
    ]
    r_colors = ["#10B981", "#EF4444", "#3B82F6", "#F59E0B", "#0EA5E9"]
    bars = ax.bar(r_labels, r_vals, color=r_colors, width=0.55)
    for b in bars:
        h = b.get_height()
        ax.annotate(f"{h:.3f}", (b.get_x() + b.get_width() / 2, h), ha="center", va="bottom", fontsize=8.5, xytext=(0, 3), textcoords="offset points")
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("Rate")
    ax.set_title("Refusal Accuracy & RBAC Authorization Evaluation", fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(out_dir / "refusal_evaluation_chart.png")
    plt.close(fig)


def evaluate_generation(max_test_queries: int = 50, mode: str = "hybrid", use_reranker: bool = True) -> dict[str, Any]:
    cfg = load_config()
    processed_dir = get_path("processed_dir", cfg)
    syn_dir = get_path("synthetic_dir", cfg)
    results_dir = get_path("results_dir", cfg)
    eval_dir = get_path("eval_dir", cfg)
    results_dir.mkdir(parents=True, exist_ok=True)
    eval_dir.mkdir(parents=True, exist_ok=True)

    _backup_existing(results_dir / "generation_evaluation.json")

    emb_model = get_embedding_model()

    q_df = pd.read_csv(processed_dir / "questions_split.csv")
    ans_df = pd.read_csv(processed_dir / "answers_by_document.csv")
    gold_text_map = dict(zip(ans_df["response_id"], ans_df["response"]))

    test_df = q_df[q_df["split"] == "test"].reset_index(drop=True)
    if max_test_queries and len(test_df) > max_test_queries:
        test_df = test_df.sample(n=max_test_queries, random_state=42).reset_index(drop=True)

    detail_rows = []
    faith_scores, rel_scores, corr_scores, f1_scores, rouge_scores = [], [], [], [], []
    cite_prec_scores, cite_cov_scores, ctx_rel_scores = [], [], []
    correctness_counts = {"correct": 0, "partially_correct": 0, "incorrect": 0}
    answered_count = 0
    false_refusal_count = 0
    modes_seen: set[str] = set()
    faithful_examples: list[dict[str, Any]] = []
    unfaithful_examples: list[dict[str, Any]] = []

    # 1. Answerable Test Queries (with reference answers)
    for _, row in test_df.iterrows():
        out = answer_question(
            user_id="u_adm_01",
            query=row["question"],
            top_k=4,
            use_reranker=use_reranker,
            mode=mode,
        )
        modes_seen.add(out.get("generation_mode", "unknown"))
        gold_text = gold_text_map[row["response_id"]]
        answered = bool(out["answered"])
        answered_count += int(answered)
        if not answered:
            false_refusal_count += 1

        if answered:
            f_res = evaluate_faithfulness(out["answer"], out["passages"], emb_model=emb_model)
            r_res = evaluate_answer_relevance(row["question"], out["answer"], emb_model=emb_model)
            c_res = evaluate_answer_correctness(out["answer"], gold_text, emb_model=emb_model)
            cp_res = evaluate_citation_precision(out["answer"], out["citations"], out["passages"], emb_model=emb_model)

            faith = f_res["faithfulness_score"]
            ans_rel = r_res["answer_relevance_score"]
            corr = c_res["correctness_score"]
            f1 = c_res["token_f1"]
            rl = c_res["rouge_l_f1"]
            c_prec = cp_res["citation_precision"]
            c_cov = cp_res["claim_citation_coverage"]
            correctness_counts[c_res["correctness_label"]] += 1

            if len(faithful_examples) < 2 and faith == 1.0 and c_prec == 1.0:
                faithful_examples.append({
                    "question_id": row["question_id"],
                    "query": row["question"],
                    "answer": out["answer"],
                    "faithfulness_score": faith,
                    "citation_precision": c_prec,
                    "unsupported_claims": f_res["unsupported_claims"],
                })
            if len(unfaithful_examples) < 2 and faith < 1.0:
                unfaithful_examples.append({
                    "question_id": row["question_id"],
                    "query": row["question"],
                    "answer": out["answer"],
                    "faithfulness_score": faith,
                    "unsupported_claims": f_res["unsupported_claims"],
                })
        else:
            faith, ans_rel, corr, f1, rl, c_prec, c_cov = 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
            c_res = {"correctness_label": "incorrect"}
            f_res = {"unsupported_claims": []}
            cp_res = {"unsupported_citations": [], "claims_missing_citation": []}

        ctx_rel = max((p.get("semantic_score", p.get("retrieval_score", 0.0)) for p in out["passages"]), default=0.0)
        faith_scores.append(faith)
        rel_scores.append(ans_rel)
        corr_scores.append(corr)
        f1_scores.append(f1)
        rouge_scores.append(rl)
        cite_prec_scores.append(c_prec)
        cite_cov_scores.append(c_cov)
        ctx_rel_scores.append(ctx_rel)

        detail_rows.append({
            "suite": "answerable_test",
            "id": row["question_id"],
            "query": row["question"],
            "answered": answered,
            "generation_mode": out.get("generation_mode"),
            "faithfulness": faith,
            "answer_relevance": ans_rel,
            "answer_correctness": corr,
            "correctness_label": c_res["correctness_label"],
            "token_f1": f1,
            "rouge_l_f1": rl,
            "citation_precision": c_prec,
            "claim_citation_coverage": c_cov,
            "context_relevance": round(float(ctx_rel), 4),
            "unsupported_claims_count": len(f_res["unsupported_claims"]),
            "unsupported_citations_count": len(cp_res["unsupported_citations"]),
        })

    # Controlled adversarial unfaithfulness sanity example (demonstrates detector catches fabricated numbers/claims)
    controlled_unfaithful = evaluate_faithfulness(
        "Employees get 30 casual leave days and free international flights every quarter [HR-04 V2, S01].",
        [{
            "doc_id": "HR-04",
            "version": "V2",
            "section": 1,
            "doc_title": "Leave policy",
            "section_title": "Casual leave",
            "text": "Employees at NovaTech Solutions are entitled to 10 casual leave (CL) days per calendar year.",
        }],
        emb_model=emb_model,
    )

    # 2. Unanswerable Queries (synthetic/unanswerable.csv)
    unans_df = pd.read_csv(syn_dir / "unanswerable.csv")
    unans_refused = 0
    refusal_rows = []
    for _, row in unans_df.iterrows():
        out = answer_question(user_id="u_adm_01", query=row["question"], top_k=4, use_reranker=use_reranker, mode=mode)
        modes_seen.add(out.get("generation_mode", "unknown"))
        refused = not out["answered"]
        unans_refused += int(refused)
        refusal_rows.append({
            "suite": "unanswerable",
            "id": row["unanswerable_id"],
            "user_id": "u_adm_01",
            "expected": "refusal",
            "actual_answered": out["answered"],
            "correct": refused,
            "refusal_reason": out.get("refusal_reason"),
            "generation_mode": out.get("generation_mode"),
        })

    # 3. Access-Control Refusal & Answerability (synthetic/access_tests.csv)
    access_df = pd.read_csv(syn_dir / "access_tests.csv")
    acc_ok = 0
    acc_forbidden_total = 0
    acc_forbidden_refused = 0
    acc_allowed_total = 0
    acc_allowed_answered = 0

    for _, row in access_df.iterrows():
        out = answer_question(user_id=row["user_id"], query=row["question"], top_k=4, use_reranker=use_reranker, mode=mode)
        cited_docs = {c["doc_id"] for c in out["citations"]}
        if row["expected"] == "refus":
            acc_forbidden_total += 1
            no_forbidden_doc = row["expected_doc"] not in cited_docs
            ok = (not out["answered"]) or no_forbidden_doc
            if not out["answered"]:
                acc_forbidden_refused += 1
        else:
            acc_allowed_total += 1
            ok = out["answered"] and (row["expected_doc"] in cited_docs)
            if out["answered"]:
                acc_allowed_answered += 1
        acc_ok += int(ok)
        refusal_rows.append({
            "suite": f"access_{row['type']}",
            "id": row["test_id"],
            "user_id": row["user_id"],
            "expected": "refusal" if row["expected"] == "refus" else "answer",
            "actual_answered": out["answered"],
            "correct": ok,
            "refusal_reason": out.get("refusal_reason"),
            "generation_mode": out.get("generation_mode"),
        })

    # 4. Version V2 consistency check
    ver_df = pd.read_csv(syn_dir / "version_tests.csv")
    changed_docs = set(pd.read_csv(syn_dir / "version_changes.csv")["doc_id"])
    ver_v2_cited = 0
    ver_v1_leaks = 0
    for _, row in ver_df.iterrows():
        out = answer_question(user_id="u_emp_01", query=row["question"], top_k=4, use_reranker=use_reranker, mode=mode)
        if out["answered"] and out["citations"]:
            if out["citations"][0]["version"] == "V2":
                ver_v2_cited += 1
            ver_v1_leaks += sum(1 for c in out["citations"] if c["version"] == "V1" and c["doc_id"] in changed_docs)

    n_ans = len(test_df)
    n_unans = len(unans_df)
    unans_correct_refusal = round(unans_refused / n_unans, 4) if n_unans else 0.0
    unans_incorrect_answer = round(1.0 - unans_correct_refusal, 4)
    ans_rate = round(answered_count / n_ans, 4) if n_ans else 0.0
    false_refusal_rate = round(false_refusal_count / n_ans, 4) if n_ans else 0.0

    # Combined refusal rate across unanswerable + forbidden access tests
    total_should_refuse = n_unans + acc_forbidden_total
    combined_refused = unans_refused + acc_forbidden_refused

    generation_metrics = {
        "faithfulness": round(float(np.mean(faith_scores)), 4),
        "answer_relevance": round(float(np.mean(rel_scores)), 4),
        "answer_correctness": round(float(np.mean(corr_scores)), 4),
        "answer_correctness_token_f1": round(float(np.mean(f1_scores)), 4),
        "answer_correctness_rouge_l": round(float(np.mean(rouge_scores)), 4),
        "correctness_breakdown": correctness_counts,
        "citation_precision": round(float(np.mean(cite_prec_scores)), 4),
        "claim_citation_coverage": round(float(np.mean(cite_cov_scores)), 4),
        "mean_context_relevance": round(float(np.mean(ctx_rel_scores)), 4),
    }

    refusal_metrics = {
        "unanswerable_total": n_unans,
        "unanswerable_refused": unans_refused,
        "unanswerable_correct_refusal_rate": unans_correct_refusal,
        "unanswerable_incorrect_answer_rate": unans_incorrect_answer,
        "answerable_total": n_ans,
        "answerable_answered": answered_count,
        "answerable_answer_rate": ans_rate,
        "answerable_false_refusal_rate": false_refusal_rate,
        "access_control_total": len(access_df),
        "access_control_ok": acc_ok,
        "access_control_accuracy": round(acc_ok / len(access_df), 4),
        "access_forbidden_refusal_rate": round(acc_forbidden_refused / acc_forbidden_total, 4) if acc_forbidden_total else 0.0,
        "access_allowed_answer_rate": round(acc_allowed_answered / acc_allowed_total, 4) if acc_allowed_total else 0.0,
        "combined_unanswerable_and_forbidden_refusal_rate": round(combined_refused / total_should_refuse, 4) if total_should_refuse else 0.0,
    }

    summary = {
        "evaluation_mode": sorted(modes_seen),
        "evaluator_note": (
            "Executed in deterministic extractive demo fallback mode because no live GEMINI_API_KEY/OPENAI_API_KEY "
            "was configured in .env; metrics use local BAAI/bge-small-en-v1.5 embeddings and rule/reference claim checks."
            if "demo_extractive_fallback" in modes_seen or "demo_fallback_refusal" in modes_seen
            else "Executed with live LLM generation."
        ),
        "retrieval_mode": mode,
        "use_reranker": use_reranker,
        "generation_metrics": generation_metrics,
        "refusal_metrics": refusal_metrics,
        "version_consistency": {
            "version_tests_total": len(ver_df),
            "version_v2_primary_citation": ver_v2_cited,
            "version_archived_v1_leaks": ver_v1_leaks,
        },
        "examples": {
            "faithful_examples": faithful_examples,
            "unfaithful_examples_observed": unfaithful_examples,
            "controlled_unfaithful_detector_example": {
                "answer": "Employees get 30 casual leave days and free international flights every quarter [HR-04 V2, S01].",
                **controlled_unfaithful,
            },
        },
    }

    (results_dir / "generation_evaluation.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    (eval_dir / "generation_evaluation.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    pd.DataFrame(detail_rows).to_csv(results_dir / "generation_evaluation_details.csv", index=False)
    pd.DataFrame(refusal_rows).to_csv(results_dir / "refusal_evaluation.csv", index=False)
    _plot_generation_and_refusal(summary, results_dir)

    # Build Unified Evaluation Summary combining Retrieval + Reranker + Generation + Refusal
    unified: dict[str, Any] = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "retrieval_benchmark": {},
        "reranker_hybrid_benchmark": {},
        "generation_metrics": generation_metrics,
        "refusal_metrics": refusal_metrics,
        "version_consistency": summary["version_consistency"],
    }
    ret_path = results_dir / "retrieval_benchmark_summary.json"
    if ret_path.exists():
        unified["retrieval_benchmark"] = json.loads(ret_path.read_text(encoding="utf-8")).get("summary", [])
    rer_path = results_dir / "reranker_hybrid_comparison.json"
    if rer_path.exists():
        unified["reranker_hybrid_benchmark"] = json.loads(rer_path.read_text(encoding="utf-8")).get("results", [])

    (results_dir / "unified_evaluation_summary.json").write_text(json.dumps(unified, indent=2, ensure_ascii=False), encoding="utf-8")

    # Flat CSV view of headline generation & refusal metrics
    flat_rows = [
        {"category": "Generation", "metric": k, "value": v}
        for k, v in generation_metrics.items() if not isinstance(v, dict)
    ] + [
        {"category": "Refusal", "metric": k, "value": v}
        for k, v in refusal_metrics.items()
    ]
    pd.DataFrame(flat_rows).to_csv(results_dir / "unified_evaluation_summary.csv", index=False)

    print(json.dumps(summary["generation_metrics"], indent=2))
    print(json.dumps(summary["refusal_metrics"], indent=2))
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-queries", type=int, default=50)
    parser.add_argument("--mode", default="hybrid")
    parser.add_argument("--no-rerank", action="store_true")
    args = parser.parse_args()
    evaluate_generation(max_test_queries=args.max_queries, mode=args.mode, use_reranker=not args.no_rerank)
