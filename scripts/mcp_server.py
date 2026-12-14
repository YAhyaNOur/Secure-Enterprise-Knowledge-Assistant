"""
Serveur MCP (Model Context Protocol) exposant la recherche securisee et les permissions.

Outils exposes :
- search_documents(user_id, query, top_k=5)
- get_user_permissions(user_id)
- get_document_metadata(user_id, doc_id)

Securite : le role est toujours resolu cote serveur depuis synthetic/users.csv a partir
de user_id, jamais accepte depuis un parametre fourni par le modele ou le client.

Lancement (stdio) :
    python scripts/mcp_server.py
"""

import sys
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

try:
    from mcp.server.mcpserver import MCPServer
except ImportError:  # compatibilite mcp 1.x
    from mcp.server.fastmcp import FastMCP as MCPServer

from retriever import (
    get_document_metadata_data,
    get_user_permissions_data,
    search_for_user,
)

mcp = MCPServer("Secure Enterprise Knowledge Assistant")


@mcp.tool()
def search_documents(user_id: str, query: str, top_k: int = 5) -> dict:
    """
    Recherche des passages autorises (statut en_vigueur + filtre RBAC + reranking)
    pour l'utilisateur identifie par user_id.
    """
    top_k = max(1, min(top_k, 10))
    try:
        res = search_for_user(user_id=user_id, query=query, retrieve_k=10, top_k=top_k, use_reranker=True)
    except ValueError as exc:
        return {"error": str(exc), "passages": []}

    return {
        "user": res["user"],
        "query": res["query"],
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
                "retrieval_score": round(float(p.get("retrieval_score", 0.0)), 4),
                "rerank_score": round(float(p["rerank_score"]), 4) if "rerank_score" in p else None,
                "text": p["text"],
            }
            for p in res["passages"]
        ],
    }


@mcp.tool()
def get_user_permissions(user_id: str) -> dict:
    """Retourne le role d'un utilisateur et la liste des documents accessibles."""
    try:
        return get_user_permissions_data(user_id)
    except ValueError as exc:
        return {"error": str(exc), "accessible_documents": []}


@mcp.tool()
def get_document_metadata(user_id: str, doc_id: str) -> dict:
    """
    Retourne les metadonnees d'un document (titre, version, statut, confidentialite)
    uniquement si le role de l'utilisateur l'autorise.
    """
    try:
        return get_document_metadata_data(user_id, doc_id)
    except ValueError as exc:
        return {"found": False, "authorized": False, "error": str(exc)}


if __name__ == "__main__":
    mcp.run()
