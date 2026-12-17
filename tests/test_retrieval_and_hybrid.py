"""
Tests for TF-IDF, BM25, Semantic, Hybrid Search (RRF & weighted), and Reranking.
"""

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from retrieval_methods import (  # noqa: E402
    Bm25PassageRetriever,
    TfidfPassageRetriever,
    fuse_results,
)
from retriever import PROCESSED, QDRANT_PATH, search_passages  # noqa: E402

SAMPLE_PASSAGES = [
    {
        "passage_id": "HR-04-V2-S01",
        "doc_id": "HR-04",
        "doc_title": "Leave policy",
        "version": "V2",
        "section": 1,
        "section_title": "Casual leave",
        "department": "HR",
        "confidentiality": "public_interne",
        "allowed_roles": ["Employee", "HR Manager", "Administrator"],
        "status": "en_vigueur",
        "text": "Employees receive 10 casual leave days per calendar year.",
        "embed_text": "Leave policy - Casual leave\nEmployees receive 10 casual leave days per calendar year.",
    },
    {
        "passage_id": "HR-08-V1-S02",
        "doc_id": "HR-08",
        "doc_title": "Salary revision and PIP",
        "version": "V1",
        "section": 2,
        "section_title": "Performance Improvement Plan",
        "department": "HR",
        "confidentiality": "confidentiel",
        "allowed_roles": ["HR Manager", "Administrator"],
        "status": "en_vigueur",
        "text": "PIP goals are measurable milestones defined by the manager and HR.",
        "embed_text": "Salary revision and PIP - Performance Improvement Plan\nPIP goals are measurable milestones defined by the manager and HR.",
    },
    {
        "passage_id": "FIN-02-V1-S01",
        "doc_id": "FIN-02",
        "doc_title": "Bonus and incentive programs",
        "version": "V1",
        "section": 1,
        "section_title": "Annual performance bonus",
        "department": "Finance",
        "confidentiality": "restreint",
        "allowed_roles": ["HR Manager", "Finance Manager", "Administrator"],
        "status": "en_vigueur",
        "text": "Annual bonuses are paid out in March based on performance.",
        "embed_text": "Bonus and incentive programs - Annual performance bonus\nAnnual bonuses are paid out in March based on performance.",
    },
]


def test_tfidf_and_bm25_rbac_and_empty_queries():
    tfidf = TfidfPassageRetriever(SAMPLE_PASSAGES)
    bm25 = Bm25PassageRetriever(SAMPLE_PASSAGES)

    # Empty / whitespace queries return []
    assert tfidf.search("", role="Administrator") == []
    assert tfidf.search("   ", role="Administrator") == []
    assert bm25.search("", role="Administrator") == []
    assert bm25.search("   ", role="Administrator") == []

    # Employee cannot retrieve HR-08 or FIN-02
    emp_tfidf = tfidf.search("PIP goals measurable milestones", role="Employee", top_k=5)
    assert all(p["doc_id"] != "HR-08" for p in emp_tfidf)
    emp_bm25 = bm25.search("Annual bonuses paid out March", role="Employee", top_k=5)
    assert all(p["doc_id"] != "FIN-02" for p in emp_bm25)

    # HR Manager retrieves HR-08
    hr_bm25 = bm25.search("PIP goals measurable", role="HR Manager", top_k=3)
    assert hr_bm25[0]["doc_id"] == "HR-08"


def test_hybrid_fusion_dedup_and_modes():
    sem = [
        {**SAMPLE_PASSAGES[0], "retrieval_score": 0.85, "semantic_score": 0.85},
        {**SAMPLE_PASSAGES[1], "retrieval_score": 0.55, "semantic_score": 0.55},
    ]
    bm = [
        {**SAMPLE_PASSAGES[0], "retrieval_score": 4.2, "bm25_score": 4.2},
        {**SAMPLE_PASSAGES[2], "retrieval_score": 3.1, "bm25_score": 3.1},
    ]

    for strategy in ("rrf", "weighted"):
        fused = fuse_results(sem, bm, top_k=5, strategy=strategy)
        pids = [x["passage_id"] for x in fused]
        assert len(pids) == len(set(pids)) == 3  # deduplicated
        assert pids[0] == "HR-04-V2-S01"


@pytest.mark.skipif(
    not (QDRANT_PATH.exists() and (PROCESSED / "passages.jsonl").exists()),
    reason="Qdrant index or processed passages not generated",
)
@pytest.mark.parametrize("mode", ["tfidf", "bm25", "semantic", "hybrid"])
def test_all_retrieval_modes_enforce_rbac(mode):
    emp_hits = search_passages("How are PIP goals defined?", user_id="u_emp_01", top_k=5, use_reranker=False, mode=mode)
    assert all(h["doc_id"] != "HR-08" for h in emp_hits)
    assert all("Employee" in h["allowed_roles"] for h in emp_hits)
    assert all(h["status"] == "en_vigueur" for h in emp_hits)

    hr_hits = search_passages("How are PIP goals defined?", user_id="u_hr_01", top_k=5, use_reranker=False, mode=mode)
    assert any(h["doc_id"] == "HR-08" for h in hr_hits)
