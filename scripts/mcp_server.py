"""
MCP (Model Context Protocol) Server exposing 3 secure enterprise tools:
- search_documents(user_id, query, top_k=5, mode="hybrid")
- get_user_permissions(user_id)
- get_document_metadata(user_id, doc_id)

Security guarantees:
- User role is resolved server-side from synthetic/users.csv via user_id.
- RBAC + active version filtering is enforced before ranking/reranking.
- Unauthorized documents and metadata are never exposed.
- Prompt-injection queries are rejected and all tool invocations are audit-logged.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

try:
    from mcp.server.mcpserver import MCPServer
except ImportError:  # compatibility with mcp 1.x
    from mcp.server.fastmcp import FastMCP as MCPServer

from audit import log_audit_event
from config_loader import load_config
from retriever import (
    get_document_metadata_data,
    get_user_permissions_data,
    resolve_user_role,
    search_for_user,
)
from security_guard import assess_query_security

mcp = MCPServer("Secure Enterprise Knowledge Assistant")


@mcp.tool()
def search_documents(user_id: str, query: str, top_k: int = 5, mode: str = "hybrid") -> dict[str, Any]:
    """
    Search authorized active enterprise document passages (RBAC + en_vigueur + Hybrid/Reranking)
    for the authenticated user_id.
    """
    if not user_id or not isinstance(user_id, str) or not user_id.strip():
        return {"error": "Invalid user_id: must be a non-empty string.", "passages": []}
    if not query or not isinstance(query, str) or not query.strip():
        return {"error": "Invalid query: must be a non-empty string.", "passages": []}

    top_k = max(1, min(int(top_k), 10))
    allowed_modes = ("hybrid", "semantic", "bm25", "tfidf")
    selected_mode = (mode or "hybrid").lower()
    if selected_mode not in allowed_modes:
        return {"error": f"Invalid retrieval mode {mode!r}. Allowed: {', '.join(allowed_modes)}", "passages": []}

    try:
        user = resolve_user_role(user_id.strip())
    except ValueError as exc:
        log_audit_event("mcp_search_documents", user_id, None, query=query, authorization_decision="denied", refusal_event=True, refusal_reason="unknown_user", error=str(exc))
        return {"error": str(exc), "passages": []}

    cfg = load_config()
    if cfg["security"].get("prompt_injection_protection", True):
        sec = assess_query_security(query)
        if not sec["safe"]:
            log_audit_event("mcp_search_documents", user["user_id"], user["role"], query=query, authorization_decision="denied", refusal_event=True, refusal_reason="prompt_injection_detected", injection_detected=True)
            return {"error": "Query blocked by security policy (prompt injection detected).", "passages": []}

    res = search_for_user(
        user_id=user["user_id"],
        query=query.strip(),
        top_k=top_k,
        use_reranker=True,
        mode=selected_mode,
    )
    doc_ids = [p["doc_id"] for p in res["passages"]]
    log_audit_event(
        "mcp_search_documents",
        user["user_id"],
        user["role"],
        query=query.strip(),
        retrieval_mode=selected_mode,
        retrieved_doc_ids=doc_ids,
        authorization_decision="allowed",
        refusal_event=len(res["passages"]) == 0,
    )

    return {
        "user": res["user"],
        "query": res["query"],
        "mode": res["mode"],
        "count": len(res["passages"]),
        "passages": [
            {
                "passage_id": p["passage_id"],
                "doc_id": p["doc_id"],
                "doc_title": p.get("doc_title", p["doc_id"]),
                "version": p["version"],
                "section": int(p["section"]),
                "section_title": p["section_title"],
                "confidentiality": p["confidentiality"],
                "status": p["status"],
                "citation_tag": f"[{p['doc_id']} {p['version']}, S{int(p['section']):02d}]",
                "retrieval_score": round(float(p.get("retrieval_score", 0.0)), 4),
                "rerank_score": round(float(p["rerank_score"]), 4) if "rerank_score" in p else None,
                "text": p["text"],
            }
            for p in res["passages"]
        ],
    }


@mcp.tool()
def get_user_permissions(user_id: str) -> dict[str, Any]:
    """Return authenticated user role, authorized departments, and accessible document permissions."""
    if not user_id or not isinstance(user_id, str) or not user_id.strip():
        return {"error": "Invalid user_id: must be a non-empty string.", "accessible_documents": []}
    try:
        perms = get_user_permissions_data(user_id.strip())
        log_audit_event(
            "mcp_get_user_permissions",
            perms["user"]["user_id"],
            perms["role"],
            authorization_decision="allowed",
            metadata={"accessible_count": perms["accessible_count"]},
        )
        return perms
    except ValueError as exc:
        log_audit_event("mcp_get_user_permissions", user_id, None, authorization_decision="denied", refusal_event=True, refusal_reason="unknown_user", error=str(exc))
        return {"error": str(exc), "accessible_documents": []}


@mcp.tool()
def get_document_metadata(user_id: str, doc_id: str) -> dict[str, Any]:
    """Return document metadata and version info ONLY if the user's role is authorized."""
    if not user_id or not isinstance(user_id, str) or not user_id.strip():
        return {"found": False, "authorized": False, "error": "Invalid user_id: must be a non-empty string."}
    if not doc_id or not isinstance(doc_id, str) or not doc_id.strip():
        return {"found": False, "authorized": False, "error": "Invalid doc_id: must be a non-empty string."}

    try:
        res = get_document_metadata_data(user_id.strip(), doc_id.strip())
        user = resolve_user_role(user_id.strip())
        log_audit_event(
            "mcp_get_document_metadata",
            user["user_id"],
            user["role"],
            retrieved_doc_ids=[doc_id.strip()] if res.get("authorized") else [],
            authorization_decision="allowed" if res.get("authorized") else "denied",
            refusal_event=not res.get("authorized", False),
            refusal_reason=None if res.get("authorized") else "unauthorized_document_metadata",
        )
        return res
    except ValueError as exc:
        log_audit_event("mcp_get_document_metadata", user_id, None, authorization_decision="denied", refusal_event=True, refusal_reason="unknown_user", error=str(exc))
        return {"found": False, "authorized": False, "error": str(exc)}


if __name__ == "__main__":
    mcp.run()
