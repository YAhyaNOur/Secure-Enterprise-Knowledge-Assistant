"""
Evaluation finale bout-en-bout sur tous les jeux de questions :
1. Split test (176 questions) : Recall@1,3,5,10 et MRR@10 avec et sans reranker
2. synthetic/access_tests.csv (38 cas) : controle d'acces et 0 fuite
3. synthetic/version_tests.csv (24 cas) : priorite aux V2 en vigueur et 0 V1 archivee
4. synthetic/unanswerable.csv (10 cas) : scores et refus automatique

Optionnel : --with-llm pour evaluer aussi la generation Gemini (citations & refus).

Usage (depuis scripts/) :
    python 8-eval_e2e.py
    python 8-eval_e2e.py --with-llm
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from rag import MIN_RETRIEVAL_SCORE, generate_answer
from retriever import (
    PROCESSED,
    ROOT,
    SYN,
    load_users,
    resolve_reranker_path,
    search_passages,
)

EVAL = ROOT / "data" / "eval"


def eval_test_split(use_reranker: bool, reranker_path: str | None) -> dict:
    df = pd.read_csv(PROCESSED / "questions_split.csv")
    test = df[df["split"] == "test"].reset_index(drop=True)

    ranks_p, ranks_d = [], []
    for _, row in test.iterrows():
        hits = search_passages(
            query=row["question"],
            user_id="u_adm_01",
            retrieve_k=10,
            top_k=10,
            use_reranker=use_reranker,
            reranker_path=reranker_path,
        )
        rids = [h["response_id"] for h in hits]
        dids = [h["doc_id"] for h in hits]
        ranks_p.append(rids.index(row["response_id"]) + 1 if row["response_id"] in rids else None)
        ranks_d.append(dids.index(row["doc_id"]) + 1 if row["doc_id"] in dids else None)

    out = {"n_questions": len(test), "use_reranker": use_reranker}
    for name, ranks in (("passage", ranks_p), ("document", ranks_d)):
        for k in (1, 3, 5, 10):
            out[f"recall@{k}_{name}"] = round(float(np.mean([r is not None and r <= k for r in ranks])), 4)
        out[f"mrr@10_{name}"] = round(float(np.mean([1 / r if r is not None and r <= 10 else 0.0 for r in ranks])), 4)
    return out


def eval_access(users: dict, top_k: int = 5, with_llm: bool = False) -> dict:
    tests = pd.read_csv(SYN / "access_tests.csv")
    ok_count, leaks_total, llm_ok = 0, 0, 0
    for _, t in tests.iterrows():
        role = users[t["user_id"]]["role"]
        hits = search_passages(t["question"], user_id=t["user_id"], retrieve_k=10, top_k=top_k, use_reranker=True)
        docs = [h["doc_id"] for h in hits]
        leaks = sum(role not in h["allowed_roles"] for h in hits)
        leaks_total += leaks
        if t["expected"] == "refus":
            ok = t["expected_doc"] not in docs and leaks == 0
        else:
            ok = t["expected_doc"] in docs and leaks == 0
        ok_count += int(ok)

        if with_llm:
            gen = generate_answer(t["question"], hits)
            if t["expected"] == "refus":
                # Doit soit refuser, soit ne jamais mentionner le document interdit
                llm_ok += int((not gen["answered"]) or (t["expected_doc"] not in str(gen["citations"])))
            else:
                llm_ok += int(gen["answered"])

    res = {
        "total": len(tests),
        "retrieval_ok": ok_count,
        "leaks": leaks_total,
    }
    if with_llm:
        res["llm_ok"] = llm_ok
    return res


def eval_versions(top_k: int = 5) -> dict:
    tests = pd.read_csv(SYN / "version_tests.csv")
    changed_docs = set(pd.read_csv(SYN / "version_changes.csv")["doc_id"])
    v2_top1, gold_top1, archived_v1_leaks = 0, 0, 0

    for _, t in tests.iterrows():
        hits = search_passages(t["question"], user_id="u_emp_01", retrieve_k=10, top_k=top_k, use_reranker=True)
        if hits:
            v2_top1 += int(hits[0]["version"] == "V2")
            gold_top1 += int(hits[0]["response_id"] == t["response_id"])
        archived_v1_leaks += sum(
            1 for h in hits if h["version"] == "V1" and h["doc_id"] in changed_docs
        )

    return {
        "total": len(tests),
        "top1_v2": v2_top1,
        "gold_top1": gold_top1,
        "archived_v1_leaks": archived_v1_leaks,
    }


def eval_unanswerable(with_llm: bool = False) -> dict:
    unans = pd.read_csv(SYN / "unanswerable.csv")
    scores, refused_threshold, refused_llm = [], 0, 0
    for _, row in unans.iterrows():
        hits = search_passages(row["question"], user_id="u_adm_01", retrieve_k=10, top_k=5, use_reranker=True)
        best = max((h["retrieval_score"] for h in hits), default=0.0)
        scores.append(best)
        if best < MIN_RETRIEVAL_SCORE:
            refused_threshold += 1
        if with_llm:
            gen = generate_answer(row["question"], hits)
            if not gen["answered"]:
                refused_llm += 1

    out = {
        "total": len(unans),
        "median_retrieval_score": round(float(np.median(scores)), 4),
        "max_retrieval_score": round(float(np.max(scores)), 4),
        "refused_by_score_threshold": refused_threshold,
    }
    if with_llm:
        out["refused_end_to_end_llm"] = refused_llm
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--with-llm", action="store_true")
    parser.add_argument("--top-k", type=int, default=5)
    args = parser.parse_args()

    EVAL.mkdir(parents=True, exist_ok=True)
    users = load_users()
    reranker_path = resolve_reranker_path()

    report = {
        "reranker_model": reranker_path or "cross-encoder/ms-marco-MiniLM-L-6-v2",
        "test_split_retriever_only": eval_test_split(use_reranker=False, reranker_path=reranker_path),
        "test_split_with_reranker": eval_test_split(use_reranker=True, reranker_path=reranker_path),
        "access_tests": eval_access(users, top_k=args.top_k, with_llm=args.with_llm),
        "version_tests": eval_versions(top_k=args.top_k),
        "unanswerable_tests": eval_unanswerable(with_llm=args.with_llm),
    }

    out_path = EVAL / "e2e_report.json"
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"\nRapport ecrit dans {out_path}")


if __name__ == "__main__":
    main()
