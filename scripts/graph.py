"""
LangGraph orchestration for Secure Enterprise Knowledge Assistant:
resolve_user -> security_check -> retrieve -> rerank -> (generate | refuse) -> audit.
"""

from __future__ import annotations

import argparse
from functools import lru_cache
from typing import Any, TypedDict

from langgraph.graph import END, StateGraph

from audit import log_audit_event
from config_loader import load_config
from rag import MIN_RETRIEVAL_SCORE, _default_refusal, _max_relevance_score, generate_answer
from rerank import rerank
from retriever import resolve_reranker_path, resolve_user_role, search_passages
from security_guard import assess_query_security


class AssistantState(TypedDict, total=False):
    user_id: str
    user: dict[str, Any]
    query: str
    mode: str | None
    retrieve_k: int
    top_k: int
    use_reranker: bool
    min_retrieval_score: float
    provider: str | None
    candidates: list[dict[str, Any]]
    passages: list[dict[str, Any]]
    answered: bool
    answer: str
    refusal_reason: str | None
    citations: list[dict[str, Any]]
    generation_mode: str | None
    injection_detected: bool
    error: str | None


def resolve_user_node(state: AssistantState) -> AssistantState:
    try:
        user = resolve_user_role(state["user_id"])
        return {"user": user, "error": None}
    except ValueError as exc:
        return {"error": str(exc), "refusal_reason": "unknown_user"}


def security_check_node(state: AssistantState) -> AssistantState:
    if state.get("error"):
        return {}
    query = state.get("query", "")
    if not query or not str(query).strip():
        return {"error": "empty_query", "refusal_reason": "empty_query", "injection_detected": False}
    cfg = load_config()
    if cfg["security"].get("prompt_injection_protection", True):
        check = assess_query_security(query)
        if not check["safe"]:
            return {
                "error": "prompt_injection_detected",
                "refusal_reason": "prompt_injection_detected",
                "injection_detected": True,
            }
    return {"injection_detected": False}


def retrieve_node(state: AssistantState) -> AssistantState:
    if state.get("error"):
        return {"candidates": []}
    cfg = load_config()["retrieval"]
    mode = state.get("mode") or cfg.get("default_mode", "hybrid")
    retrieve_k = state.get("retrieve_k") or int(cfg.get("candidate_k", 20))
    candidates = search_passages(
        query=state["query"],
        role=state["user"]["role"],
        retrieve_k=retrieve_k,
        top_k=retrieve_k,
        use_reranker=False,
        mode=mode,
    )
    return {"candidates": candidates, "mode": mode}


def rerank_node(state: AssistantState) -> AssistantState:
    candidates = state.get("candidates", [])
    top_k = state.get("top_k", 5)
    if not candidates:
        return {"passages": []}
    if not state.get("use_reranker", True):
        return {"passages": candidates[:top_k]}
    ranked = rerank(
        state["query"],
        candidates,
        model_path=resolve_reranker_path(),
        top_n=top_k,
    )
    return {"passages": ranked}


def route_after_rerank(state: AssistantState) -> str:
    if state.get("error"):
        return "refuse"
    passages = state.get("passages", [])
    min_score = state.get("min_retrieval_score", MIN_RETRIEVAL_SCORE)
    if not passages or _max_relevance_score(passages) < min_score:
        return "refuse"
    return "generate"


def refuse_node(state: AssistantState) -> AssistantState:
    reason = state.get("refusal_reason")
    if reason == "unknown_user":
        answer = state.get("error") or "Unknown user."
        gen_mode = "rbac_refusal"
    elif reason == "prompt_injection_detected":
        answer = _default_refusal(state.get("query", ""), reason="prompt_injection_detected")
        gen_mode = "security_guard_refusal"
    elif reason == "empty_query":
        answer = _default_refusal("")
        gen_mode = "guard_refusal"
    else:
        reason = "insufficient_authorized_context"
        answer = _default_refusal(state.get("query", ""))
        gen_mode = "threshold_refusal"

    user = state.get("user") or {}
    log_audit_event(
        event_type="query",
        user_id=state.get("user_id"),
        user_role=user.get("role"),
        query=state.get("query"),
        retrieval_mode=state.get("mode"),
        retrieved_doc_ids=[p["doc_id"] for p in state.get("passages", [])],
        authorization_decision="denied" if reason in ("unknown_user", "prompt_injection_detected") else "allowed",
        refusal_event=True,
        refusal_reason=reason,
        injection_detected=bool(state.get("injection_detected", False)),
        error=state.get("error") if reason == "unknown_user" else None,
        metadata={"generation_mode": gen_mode},
    )
    return {
        "answered": False,
        "answer": answer,
        "refusal_reason": reason,
        "citations": [],
        "generation_mode": gen_mode,
    }


def generate_node(state: AssistantState) -> AssistantState:
    res = generate_answer(
        query=state["query"],
        passages=state["passages"],
        min_retrieval_score=state.get("min_retrieval_score", MIN_RETRIEVAL_SCORE),
        provider=state.get("provider"),
    )
    user = state.get("user") or {}
    log_audit_event(
        event_type="query",
        user_id=state.get("user_id"),
        user_role=user.get("role"),
        query=state.get("query"),
        retrieval_mode=state.get("mode"),
        retrieved_doc_ids=[p["doc_id"] for p in state.get("passages", [])],
        authorization_decision="allowed",
        refusal_event=not res["answered"],
        refusal_reason=res.get("refusal_reason"),
        injection_detected=bool(res.get("doc_injection_sanitized")),
        metadata={"generation_mode": res.get("generation_mode")},
    )
    return {
        "answered": res["answered"],
        "answer": res["answer"],
        "refusal_reason": res["refusal_reason"],
        "citations": res["citations"],
        "generation_mode": res.get("generation_mode"),
    }


@lru_cache(maxsize=1)
def build_graph():
    """Compile and return the LangGraph workflow."""
    workflow = StateGraph(AssistantState)
    workflow.add_node("resolve_user", resolve_user_node)
    workflow.add_node("security_check", security_check_node)
    workflow.add_node("retrieve", retrieve_node)
    workflow.add_node("rerank", rerank_node)
    workflow.add_node("generate", generate_node)
    workflow.add_node("refuse", refuse_node)

    workflow.set_entry_point("resolve_user")
    workflow.add_edge("resolve_user", "security_check")
    workflow.add_edge("security_check", "retrieve")
    workflow.add_edge("retrieve", "rerank")
    workflow.add_conditional_edges(
        "rerank",
        route_after_rerank,
        {"generate": "generate", "refuse": "refuse"},
    )
    workflow.add_edge("generate", END)
    workflow.add_edge("refuse", END)
    return workflow.compile()


def run_assistant(
    user_id: str,
    query: str,
    retrieve_k: int | None = None,
    top_k: int = 5,
    use_reranker: bool = True,
    min_retrieval_score: float = MIN_RETRIEVAL_SCORE,
    mode: str | None = None,
    provider: str | None = None,
) -> AssistantState:
    """Execute the full LangGraph RAG pipeline for a user and query."""
    cfg = load_config()["retrieval"]
    app = build_graph()
    return app.invoke({
        "user_id": user_id,
        "query": query,
        "mode": mode or cfg.get("default_mode", "hybrid"),
        "retrieve_k": retrieve_k or int(cfg.get("candidate_k", 20)),
        "top_k": top_k,
        "use_reranker": use_reranker,
        "min_retrieval_score": min_retrieval_score,
        "provider": provider,
    })


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--user", required=True)
    parser.add_argument("--question", required=True)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--mode", default=None)
    parser.add_argument("--no-rerank", action="store_true")
    args = parser.parse_args()

    state = run_assistant(
        user_id=args.user,
        query=args.question,
        top_k=args.top_k,
        use_reranker=not args.no_rerank,
        mode=args.mode,
    )
    user = state.get("user", {})
    print(f"User: {user.get('name', args.user)} ({user.get('role', 'unknown')})")
    print(f"Answered: {state.get('answered')} | Mode: {state.get('generation_mode')}")
    print(f"\n{state.get('answer', '')}\n")
    if state.get("citations"):
        print("Sources:")
        for c in state["citations"]:
            print(f"  - {c['passage_id']} | {c['doc_title']} | {c['section_title']}")


if __name__ == "__main__":
    main()
