"""
Pipeline RAG avec generation Gemini, citations strictes et refus securise.

Usage (depuis scripts/) :
    python rag.py --user u_emp_01 --question "How many casual leaves do I get?"
"""

import argparse
import json
import os
from pathlib import Path

from dotenv import load_dotenv
from google import genai
from google.genai import types

from retriever import ROOT, search_for_user

DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"
MIN_RETRIEVAL_SCORE = 0.45

SYSTEM_INSTRUCTION = """You are NovaTech Solutions' Secure Enterprise Knowledge Assistant.
You MUST follow these strict rules:
1. Answer ONLY using facts explicitly stated in the provided authorized context passages.
2. NEVER use outside knowledge, assumptions, or unstated policies.
3. Reply in the same language as the user's question (English or French).
4. Cite every factual statement inline using the exact passage tag format: [DOC_ID VERSION, SXX] (e.g. [HR-04 V2, S01]).
5. If the provided passages do NOT contain enough information to answer the question (for example, the topic is outside the corpus or belongs to a document the user is not authorized to access), set answered=false and provide a polite refusal in refusal_reason and answer explaining that no authorized information is available to answer the question.

Return valid JSON matching this schema:
{
  "answered": boolean,
  "answer": string,
  "cited_passage_ids": [string],
  "refusal_reason": string or null
}
"""


def _load_env() -> None:
    """Charge .env a la racine du projet (et en repli le dossier parent s'il existe)."""
    project_env = ROOT / ".env"
    if project_env.exists():
        load_dotenv(project_env, override=True)
    parent_env = ROOT.parent / ".env"
    if parent_env.exists() and not os.getenv("GEMINI_API_KEY"):
        load_dotenv(parent_env)


def format_context(passages: list[dict]) -> str:
    """Formate les passages autorises pour le prompt Gemini."""
    blocks = []
    for p in passages:
        tag = f"{p['doc_id']} {p['version']}, S{int(p['section']):02d}"
        blocks.append(
            f"[{tag}] (passage_id: {p['passage_id']} | title: {p.get('doc_title', p['doc_id'])} | "
            f"section: {p['section_title']} | confidentiality: {p['confidentiality']})\n"
            f"{p['text']}"
        )
    return "\n\n---\n\n".join(blocks)


def build_citations(passages: list[dict], cited_ids: list[str] | None = None) -> list[dict]:
    """Construit la liste structuree des citations a partir des passages recuperes."""
    by_id = {p["passage_id"]: p for p in passages}
    selected = [by_id[pid] for pid in (cited_ids or []) if pid in by_id]
    if not selected:
        selected = passages[:3]
    return [
        {
            "passage_id": p["passage_id"],
            "doc_id": p["doc_id"],
            "doc_title": p.get("doc_title", p["doc_id"]),
            "version": p["version"],
            "section": int(p["section"]),
            "section_title": p["section_title"],
            "confidentiality": p["confidentiality"],
            "retrieval_score": p.get("retrieval_score"),
            "rerank_score": p.get("rerank_score"),
        }
        for p in selected
    ]


def _default_refusal(query: str) -> str:
    """Message de refus poli adapte a la langue probable de la question."""
    french_hints = ("quel", "quelle", "combien", "est-ce", "puis-je", "comment", "pourquoi", "ou ")
    q_lower = query.lower()
    if any(h in q_lower for h in french_hints) or any(c in q_lower for c in "éèêàùç"):
        return (
            "Je ne peux pas répondre à cette question : aucune information autorisée et pertinente "
            "n'a été trouvée dans les documents accessibles pour votre rôle."
        )
    return (
        "I cannot answer this question because no relevant information was found in the "
        "documents authorized for your role."
    )


def generate_answer(
    query: str,
    passages: list[dict],
    min_retrieval_score: float = MIN_RETRIEVAL_SCORE,
    model_name: str | None = None,
) -> dict:
    """
    Genere une reponse avec Gemini a partir de passages deja filtres par role.
    Si aucun passage pertinent n'est disponible, refuse sans appeler le LLM.
    """
    if not passages or max(p.get("retrieval_score", 0.0) for p in passages) < min_retrieval_score:
        msg = _default_refusal(query)
        return {
            "answered": False,
            "answer": msg,
            "refusal_reason": "insufficient_authorized_context",
            "citations": [],
        }

    _load_env()
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError(
            "GEMINI_API_KEY est manquante. Copiez .env.example vers .env et renseignez votre cle."
        )

    client = genai.Client(api_key=api_key)
    model = model_name or os.getenv("GEMINI_MODEL", DEFAULT_GEMINI_MODEL)
    context = format_context(passages)
    user_prompt = f"Question: {query}\n\nAuthorized context passages:\n{context}"

    response = client.models.generate_content(
        model=model,
        contents=user_prompt,
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM_INSTRUCTION,
            temperature=0.0,
            response_mime_type="application/json",
        ),
    )

    raw = (response.text or "").strip()
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        return {
            "answered": True,
            "answer": raw,
            "refusal_reason": None,
            "citations": build_citations(passages),
        }

    answered = bool(parsed.get("answered", False))
    answer_text = parsed.get("answer") or _default_refusal(query)
    refusal_reason = parsed.get("refusal_reason")
    citations = build_citations(passages, parsed.get("cited_passage_ids")) if answered else []
    return {
        "answered": answered,
        "answer": answer_text,
        "refusal_reason": refusal_reason if not answered else None,
        "citations": citations,
    }


def answer_question(
    user_id: str,
    query: str,
    retrieve_k: int = 10,
    top_k: int = 5,
    use_reranker: bool = True,
    min_retrieval_score: float = MIN_RETRIEVAL_SCORE,
    model_name: str | None = None,
) -> dict:
    """Point d'entree complet : resolution du role -> recherche RBAC -> rerank -> generation."""
    res = search_for_user(
        user_id=user_id,
        query=query,
        retrieve_k=retrieve_k,
        top_k=top_k,
        use_reranker=use_reranker,
    )
    gen = generate_answer(
        query=query,
        passages=res["passages"],
        min_retrieval_score=min_retrieval_score,
        model_name=model_name,
    )
    return {
        "user": res["user"],
        "query": query,
        "answered": gen["answered"],
        "answer": gen["answer"],
        "refusal_reason": gen["refusal_reason"],
        "citations": gen["citations"],
        "passages": res["passages"],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--user", required=True, help="user_id (ex: u_emp_01, u_hr_01)")
    parser.add_argument("--question", required=True)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--no-rerank", action="store_true")
    args = parser.parse_args()

    out = answer_question(
        user_id=args.user,
        query=args.question,
        top_k=args.top_k,
        use_reranker=not args.no_rerank,
    )
    print(f"Utilisateur : {out['user']['name']} ({out['user']['role']})")
    print(f"Reponse autorisee : {out['answered']}")
    print(f"\n{out['answer']}\n")
    if out["citations"]:
        print("Sources :")
        for c in out["citations"]:
            print(f"  - {c['passage_id']} | {c['doc_title']} | {c['section_title']}")


if __name__ == "__main__":
    main()
