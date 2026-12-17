"""
Unit tests for Professor's mandatory benchmark metrics:
- Faithfulness (faithful vs unsupported claims)
- Answer Relevance (relevant vs irrelevant answers)
- Answer Correctness (correct vs partially_correct vs incorrect)
- Citation Precision (valid citations vs unsupported/missing citations)
- Correct Refusal Rate & False Refusal Rate
- Precision@K calculations
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from benchmark_retrieval import _compute_metrics_from_ranks  # noqa: E402
from generation_metrics import (  # noqa: E402
    evaluate_answer_correctness,
    evaluate_answer_relevance,
    evaluate_citation_precision,
    evaluate_faithfulness,
)
from rag import generate_answer  # noqa: E402

SAMPLE_PASSAGES = [
    {
        "passage_id": "HR-04-V2-S01",
        "doc_id": "HR-04",
        "doc_title": "Leave policy",
        "version": "V2",
        "section": 1,
        "section_title": "Casual leave",
        "confidentiality": "public_interne",
        "text": "Employees at NovaTech Solutions are entitled to 10 casual leave days per calendar year. Unused casual leave does not carry forward.",
        "retrieval_score": 0.85,
        "semantic_score": 0.85,
    },
    {
        "passage_id": "FIN-01-V1-S01",
        "doc_id": "FIN-01",
        "doc_title": "Payroll, tax and provident fund",
        "version": "V1",
        "section": 1,
        "section_title": "Salary cycle",
        "confidentiality": "public_interne",
        "text": "Monthly salaries are credited on the last working day of each calendar month.",
        "retrieval_score": 0.65,
        "semantic_score": 0.65,
    },
]


def test_faithfulness_faithful_vs_unsupported():
    faithful = evaluate_faithfulness(
        "Employees at NovaTech Solutions are entitled to 10 casual leave days per calendar year [HR-04 V2, S01].",
        SAMPLE_PASSAGES,
    )
    assert faithful["faithfulness_score"] == 1.0
    assert faithful["unsupported_claims"] == []

    unsupported = evaluate_faithfulness(
        "Employees receive 25 casual leave days and a free corporate helicopter pass [HR-04 V2, S01].",
        SAMPLE_PASSAGES,
    )
    assert unsupported["faithfulness_score"] == 0.0
    assert len(unsupported["unsupported_claims"]) == 1


def test_answer_relevance_relevant_vs_irrelevant():
    rel = evaluate_answer_relevance(
        "How many casual leave days do employees get per year?",
        "Employees get 10 casual leave days per calendar year.",
    )
    assert rel["relevant"] is True
    assert rel["answer_relevance_score"] >= 0.5

    irrel = evaluate_answer_relevance(
        "How many casual leave days do employees get per year?",
        "The cafeteria serves pasta and salad on Tuesdays.",
    )
    assert irrel["relevant"] is False
    assert irrel["answer_relevance_score"] < 0.3


def test_answer_correctness_correct_vs_incorrect():
    ref = "Employees at NovaTech Solutions are entitled to 10 casual leave days per calendar year. Unused casual leave does not carry forward."
    corr = evaluate_answer_correctness(
        "Employees at NovaTech Solutions are entitled to 10 casual leave days per calendar year. Unused casual leave does not carry forward. [HR-04 V2, S01]",
        ref,
    )
    assert corr["correctness_label"] == "correct"
    assert corr["correctness_score"] >= 0.8

    inc = evaluate_answer_correctness(
        "Salaries are paid on Friday.",
        ref,
    )
    assert inc["correctness_label"] == "incorrect"
    assert inc["correctness_score"] < 0.4


def test_citation_precision_valid_vs_invalid_and_missing():
    valid = evaluate_citation_precision(
        "Employees at NovaTech Solutions are entitled to 10 casual leave days per calendar year [HR-04 V2, S01].",
        [{"passage_id": "HR-04-V2-S01"}],
        SAMPLE_PASSAGES,
    )
    assert valid["citation_precision"] == 1.0
    assert valid["all_citations_valid"] is True
    assert valid["claims_missing_citation"] == []

    # Cited doc FIN-01 was retrieved, but it does NOT support the casual leave claim!
    wrong_cite = evaluate_citation_precision(
        "Employees at NovaTech Solutions are entitled to 10 casual leave days per calendar year [FIN-01 V1, S01].",
        [{"passage_id": "FIN-01-V1-S01"}],
        SAMPLE_PASSAGES,
    )
    assert wrong_cite["citation_precision"] == 0.0
    assert wrong_cite["all_citations_valid"] is False
    assert len(wrong_cite["unsupported_citations"]) == 1

    # Missing citation detection
    missing_cite = evaluate_citation_precision(
        "Employees get 10 casual leave days per year.",
        [],
        SAMPLE_PASSAGES,
    )
    assert missing_cite["claim_citation_coverage"] == 0.0
    assert len(missing_cite["claims_missing_citation"]) == 1


def test_correct_refusal_vs_false_refusal():
    # Empty or low-score context must trigger refusal (correct refusal)
    refused = generate_answer("What is the stock price of NovaTech?", [], provider="demo")
    assert refused["answered"] is False
    assert refused["refusal_reason"] == "insufficient_authorized_context"

    # Unrelated French out-of-corpus query with weak semantic score & zero overlap must refuse in demo fallback
    unans_refused = generate_answer(
        "Quel est le menu de la cantine la semaine prochaine ?",
        [{**SAMPLE_PASSAGES[0], "semantic_score": 0.48, "retrieval_score": 0.48}],
        provider="demo",
    )
    assert unans_refused["answered"] is False

    # Valid authorized high-confidence query must answer (not false refusal)
    answered = generate_answer(
        "How many casual leave days do employees get?",
        SAMPLE_PASSAGES,
        provider="demo",
    )
    assert answered["answered"] is True
    assert "[HR-04 V2, S01]" in answered["answer"]


def test_precision_at_k_calculation():
    # 2 queries: first hits at rank 1, second hits at rank 4
    metrics = _compute_metrics_from_ranks([1, 4], [1, 3, 5, 10])
    # P@1: (1/1 + 0)/2 = 0.5
    assert metrics["precision@1"] == 0.5
    # P@3: (1/3 + 0)/2 = 0.1667
    assert metrics["precision@3"] == 0.1667
    # P@5: (1/5 + 1/5)/2 = 0.2
    assert metrics["precision@5"] == 0.2
    assert metrics["recall@5"] == 1.0
    assert metrics["hit_rate@5"] == 1.0
    # MRR@10: (1/1 + 1/4)/2 = 0.625
    assert metrics["mrr@10"] == 0.625
