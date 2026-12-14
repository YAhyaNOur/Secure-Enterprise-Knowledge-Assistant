"""
Graphe LangGraph orchestrant le pipeline Secure Enterprise Knowledge Assistant :
resolve_user -> retrieve -> rerank -> (generate | refuse).

Usage (depuis scripts/) :
    python graph.py --user u_emp_01 --question "How many casual leaves do I get?"
"""

import argparse
from functools import lru_cache
from typing import Any, TypedDict

from langgraph.graph import END, StateGraph

from rag import MIN_RETRIEVAL_SCORE, _default_refusal, generate_answer
from rerank import rerank
from retriever import resolve_reranker_path, resolve_user_role, search_passages


class AssistantState(TypedDict, total=False):
    user_id: str
    user: dict[str, Any]
    query: str
    retrieve_k: int
    top_k: int
    use_reranker: bool
    min_retrieval_score: float
    candidates: list[dict[str, Any]]
    passages: list[dict[str, Any]]
    answered: bool
    answer: str
    refusal_reason: str | None
    citations: list[dict[str, Any]]
    error: str | None


def resolve_user_node(state: AssistantState) -> AssistantState:
    try:
        user = resolve_user_role(state["user_id"])
        return {"user": user, "error": None}
    except ValueError as exc:
        return {"error": str(exc)}


def retrieve_node(state: AssistantState) -> AssistantState:
    if state.get("error"):
        return {"candidates": []}
    candidates = search_passages(
        query=state["query"],
        role=state["user"]["role"],
        retrieve_k=state.get("retrieve_k", 10),
        top_k=state.get("retrieve_k", 10),
        use_reranker=False,
    )
    return {"candidates": candidates}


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
    if not passages or max(p.get("retrieval_score", 0.0) for p in passages) < min_score:
        return "refuse"
    return "generate"


def refuse_node(state: AssistantState) -> AssistantState:
    if state.get("error"):
        return {
            "answered": False,
            "answer": state["error"],
            "refusal_reason": "unknown_user",
            "citations": [],
        }
    return {
        "answered": False,
        "answer": _default_refusal(state["query"]),
        "refusal_reason": "insufficient_authorized_context",
        "citations": [],
    }


def generate_node(state: AssistantState) -> AssistantState:
    res = generate_answer(
        query=state["query"],
        passages=state["passages"],
        min_retrieval_score=state.get("min_retrieval_score", MIN_RETRIEVAL_SCORE),
    )
    return {
        "answered": res["answered"],
        "answer": res["answer"],
        "refusal_reason": res["refusal_reason"],
        "citations": res["citations"],
    }


@lru_cache(maxsize=1)
def build_graph():
    """Compile et retourne le graphe LangGraph."""
    workflow = StateGraph(AssistantState)
    workflow.add_node("resolve_user", resolve_user_node)
    workflow.add_node("retrieve", retrieve_node)
    workflow.add_node("rerank", rerank_node)
    workflow.add_node("generate", generate_node)
    workflow.add_node("refuse", refuse_node)

    workflow.set_entry_point("resolve_user")
    workflow.add_edge("resolve_user", "retrieve")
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
    retrieve_k: int = 10,
    top_k: int = 5,
    use_reranker: bool = True,
    min_retrieval_score: float = MIN_RETRIEVAL_SCORE,
) -> AssistantState:
    """Execute le graphe complet pour un utilisateur et une question."""
    app = build_graph()
    return app.invoke({
        "user_id": user_id,
        "query": query,
        "retrieve_k": retrieve_k,
        "top_k": top_k,
        "use_reranker": use_reranker,
        "min_retrieval_score": min_retrieval_score,
    })


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--user", required=True)
    parser.add_argument("--question", required=True)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--no-rerank", action="store_true")
    args = parser.parse_args()

    state = run_assistant(
        user_id=args.user,
        query=args.question,
        top_k=args.top_k,
        use_reranker=not args.no_rerank,
    )
    user = state.get("user", {})
    print(f"Utilisateur : {user.get('name', args.user)} ({user.get('role', 'inconnu')})")
    print(f"Reponse autorisee : {state.get('answered')}")
    print(f"\n{state.get('answer', '')}\n")
    if state.get("citations"):
        print("Sources :")
        for c in state["citations"]:
            print(f"  - {c['passage_id']} | {c['doc_title']} | {c['section_title']}")


if __name__ == "__main__":
    main()
