"""
Tests automatises du pipeline Secure Enterprise Knowledge Assistant.
"""

import sys
from pathlib import Path
from unittest.mock import patch

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from graph import run_assistant  # noqa: E402
from rag import generate_answer  # noqa: E402
from rerank import _format_candidate_text  # noqa: E402
from retriever import (  # noqa: E402
    QDRANT_PATH,
    PROCESSED,
    get_document_metadata_data,
    get_user_permissions_data,
    resolve_user_role,
    search_for_user,
)


def test_format_candidate_text():
    assert _format_candidate_text({"ptext": "custom"}) == "custom"
    assert (
        _format_candidate_text({
            "doc_title": "Leave policy",
            "section_title": "Casual leave",
            "text": "10 days.",
        })
        == "Leave policy - Casual leave\n10 days."
    )
    assert _format_candidate_text({"text": "fallback"}) == "fallback"


def test_resolve_user_role():
    emp = resolve_user_role("u_emp_01")
    assert emp["role"] == "Employee"
    hr = resolve_user_role("u_hr_01")
    assert hr["role"] == "HR Manager"

    with pytest.raises(ValueError):
        resolve_user_role("unknown_user_999")


def test_rbac_metadata_and_permissions():
    if not (PROCESSED / "metadata.csv").exists():
        pytest.skip("data/processed/metadata.csv absent")

    emp_perms = get_user_permissions_data("u_emp_01")
    emp_docs = {d["doc_id"] for d in emp_perms["accessible_documents"]}
    assert "HR-01" in emp_docs
    assert "HR-08" not in emp_docs
    assert "HR-06" not in emp_docs
    assert "FIN-02" not in emp_docs

    denied = get_document_metadata_data("u_emp_01", "HR-08")
    assert denied["authorized"] is False

    allowed = get_document_metadata_data("u_hr_01", "HR-08")
    assert allowed["authorized"] is True
    assert allowed["confidentiality"] == "confidentiel"


def test_refusal_without_llm_call():
    res_empty = generate_answer("How many casual leaves?", [])
    assert res_empty["answered"] is False
    assert res_empty["citations"] == []

    res_low = generate_answer(
        "Menu de la cantine ?",
        [{"passage_id": "HR-01-V1-S01", "doc_id": "HR-01", "version": "V1",
          "section": 1, "section_title": "Hours", "confidentiality": "public_interne",
          "text": "9 to 6", "retrieval_score": 0.10}],
    )
    assert res_low["answered"] is False


def test_graph_unknown_user_refuses():
    state = run_assistant("bad_user", "How many casual leaves?")
    assert state["answered"] is False
    assert state["refusal_reason"] == "unknown_user"


@pytest.mark.skipif(not QDRANT_PATH.exists(), reason="data/qdrant non indexe")
def test_qdrant_rbac_and_v2_end_to_end():
    emp_res = search_for_user("u_emp_01", "How are PIP goals defined?", top_k=5, use_reranker=False)
    assert all("HR-08" != p["doc_id"] for p in emp_res["passages"])
    assert all("Employee" in p["allowed_roles"] for p in emp_res["passages"])

    hr_res = search_for_user("u_hr_01", "How are PIP goals defined?", top_k=5, use_reranker=False)
    assert any(p["doc_id"] == "HR-08" for p in hr_res["passages"])

    v2_res = search_for_user("u_emp_01", "How many casual leaves do I get per year?", top_k=3, use_reranker=False)
    assert v2_res["passages"][0]["doc_id"] == "HR-04"
    assert v2_res["passages"][0]["version"] == "V2"
    assert "10 casual leave" in v2_res["passages"][0]["text"]


@pytest.mark.skipif(not QDRANT_PATH.exists(), reason="data/qdrant non indexe")
def test_graph_with_mocked_generation():
    mocked = {
        "answered": True,
        "answer": "Employees get 10 casual leaves [HR-04 V2, S01].",
        "refusal_reason": None,
        "citations": [{"passage_id": "HR-04-V2-S01"}],
    }
    with patch("graph.generate_answer", return_value=mocked):
        state = run_assistant("u_emp_01", "How many casual leaves do I get per year?", top_k=3)
    assert state["answered"] is True
    assert "10 casual leaves" in state["answer"]
    assert state["passages"][0]["version"] == "V2"


def test_demo_fallback_generation_and_citations():
    passages = [{
        "passage_id": "HR-04-V2-S01",
        "doc_id": "HR-04",
        "doc_title": "Leave policy",
        "version": "V2",
        "section": 1,
        "section_title": "Casual leave",
        "confidentiality": "public_interne",
        "text": "Employees at NovaTech Solutions are entitled to 10 casual leave (CL) days per calendar year.",
        "retrieval_score": 0.85,
        "semantic_score": 0.85,
    }]
    res = generate_answer("How many casual leaves do I get?", passages, provider="demo")
    assert res["answered"] is True
    assert res["generation_mode"] == "demo_extractive_fallback"
    assert "[HR-04 V2, S01]" in res["answer"]
    assert res["citations"][0]["passage_id"] == "HR-04-V2-S01"


def test_cross_role_isolation_all_five_roles():
    if not (PROCESSED / "metadata.csv").exists():
        pytest.skip("data/processed/metadata.csv absent")

    role_checks = [
        ("u_emp_01", "Employee", {"HR-06", "HR-08", "FIN-02"}),
        ("u_it_01", "IT Administrator", {"HR-06", "HR-08", "FIN-02"}),
        ("u_fin_01", "Finance Manager", {"HR-06", "HR-08"}),
        ("u_hr_01", "HR Manager", set()),
        ("u_adm_01", "Administrator", set()),
    ]
    for uid, expected_role, forbidden_docs in role_checks:
        perms = get_user_permissions_data(uid)
        assert perms["user"]["role"] == expected_role
        allowed_ids = {d["doc_id"] for d in perms["accessible_documents"]}
        assert allowed_ids.isdisjoint(forbidden_docs), f"Isolation violation for {expected_role}"
        for doc_id in forbidden_docs:
            meta = get_document_metadata_data(uid, doc_id)
            assert meta["authorized"] is False

