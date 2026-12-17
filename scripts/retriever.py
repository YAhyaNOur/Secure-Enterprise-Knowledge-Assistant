"""
Unified RBAC + Hybrid/Semantic/BM25/TF-IDF + Cross-Encoder Reranking module.

Security rules:
- User roles are always resolved server-side from synthetic/users.csv via user_id.
- RBAC (role in allowed_roles) and version status (status == "en_vigueur") filters
  are enforced BEFORE ranking or reranking. Unauthorized or archived passages
  are never retrieved or passed to the reranker or LLM.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any

import pandas as pd
from qdrant_client import QdrantClient
from sentence_transformers import SentenceTransformer

from config_loader import ROOT, get_path, load_config, resolve_path
from rerank import rerank
from retrieval_methods import (
    fuse_results,
    get_cached_bm25_retriever,
    get_cached_tfidf_retriever,
    semantic_search_qdrant,
)

_CFG = load_config()
SYN = get_path("synthetic_dir", _CFG)
PROCESSED = get_path("processed_dir", _CFG)
QDRANT_PATH = get_path("qdrant_dir", _CFG)
MODELS = get_path("models_dir", _CFG)

COLLECTION = _CFG["vector_db"]["collection_name"]
EMB_MODEL = _CFG["embeddings"]["model_name"]
QUERY_PREFIX = _CFG["embeddings"]["query_prefix"]
DEFAULT_FINETUNED_RERANKER = resolve_path(_CFG["reranker"]["artifact_path"])


@lru_cache(maxsize=1)
def get_qdrant_client() -> QdrantClient:
    """Return a cached Qdrant client (remote URL if configured, else local path)."""
    cfg = load_config()
    qdrant_url = cfg["vector_db"].get("qdrant_url")
    if qdrant_url:
        return QdrantClient(url=qdrant_url)
    qdrant_dir = get_path("qdrant_dir", cfg)
    qdrant_dir.mkdir(parents=True, exist_ok=True)
    return QdrantClient(path=str(qdrant_dir))


@lru_cache(maxsize=1)
def get_embedding_model() -> SentenceTransformer:
    """Return a cached SentenceTransformer embedding model."""
    cfg = load_config()
    emb_cfg = cfg["embeddings"]
    device = emb_cfg.get("device", "auto")
    kwargs = {} if device in (None, "auto") else {"device": device}
    return SentenceTransformer(emb_cfg["model_name"], **kwargs)


def load_users() -> dict[str, dict[str, str]]:
    """Load synthetic user directory from synthetic/users.csv."""
    df = pd.read_csv(get_path("synthetic_dir") / "users.csv")
    return {
        str(row["user_id"]): {
            "user_id": str(row["user_id"]),
            "name": str(row["name"]),
            "role": str(row["role"]),
        }
        for _, row in df.iterrows()
    }


def resolve_user_role(user_id: str) -> dict[str, str]:
    """Resolve user_id server-side to profile and role; raise ValueError if unknown."""
    if not user_id or not isinstance(user_id, str):
        raise ValueError("Invalid user_id: must be a non-empty string.")
    users = load_users()
    if user_id not in users:
        raise ValueError(f"Unknown user: {user_id!r}")
    return users[user_id]


def load_metadata() -> pd.DataFrame:
    """Load document metadata from data/processed/metadata.csv."""
    return pd.read_csv(get_path("processed_dir") / "metadata.csv")


def get_user_permissions_data(user_id: str) -> dict[str, Any]:
    """Return authenticated user role, authorized departments, and accessible documents."""
    user = resolve_user_role(user_id)
    role = user["role"]
    meta = load_metadata()
    accessible = []
    departments: set[str] = set()
    for _, row in meta.iterrows():
        roles = [r.strip() for r in str(row["roles_autorises"]).split(";")]
        if role in roles:
            dept = str(row["department"])
            departments.add(dept)
            accessible.append({
                "doc_id": str(row["doc_id"]),
                "title": str(row["title"]),
                "department": dept,
                "version": str(row["version"]),
                "status": str(row["statut"]),
                "confidentiality": str(row["confidentialite"]),
                "n_sections": int(row["n_sections"]),
            })
    return {
        "user": user,
        "role": role,
        "authorized_departments": sorted(departments),
        "accessible_count": len(accessible),
        "accessible_documents": accessible,
    }


def get_document_metadata_data(user_id: str, doc_id: str) -> dict[str, Any]:
    """Return metadata for a document ONLY if the user's role is authorized."""
    if not doc_id or not isinstance(doc_id, str) or not doc_id.strip():
        return {
            "found": False,
            "authorized": False,
            "doc_id": doc_id,
            "error": "Invalid doc_id: must be a non-empty string.",
        }
    doc_id = doc_id.strip()
    user = resolve_user_role(user_id)
    role = user["role"]
    meta = load_metadata()
    match = meta[meta["doc_id"] == doc_id]
    if match.empty:
        return {
            "found": False,
            "authorized": False,
            "doc_id": doc_id,
            "error": f"Unknown document: {doc_id}",
        }

    row = match.iloc[0]
    allowed_roles = [r.strip() for r in str(row["roles_autorises"]).split(";")]
    if role not in allowed_roles:
        return {
            "found": True,
            "authorized": False,
            "doc_id": doc_id,
            "error": f"Access denied: role {role!r} is not authorized for {doc_id}.",
        }

    return {
        "found": True,
        "authorized": True,
        "doc_id": str(row["doc_id"]),
        "title": str(row["title"]),
        "department": str(row["department"]),
        "type": str(row["type"]),
        "version": str(row["version"]),
        "created": str(row["date_creation"]),
        "updated": str(row["date_maj"]),
        "status": str(row["statut"]),
        "confidentiality": str(row["confidentialite"]),
        "allowed_roles": allowed_roles,
        "n_sections": int(row["n_sections"]),
    }


def resolve_reranker_path(reranker_path: str | None = None) -> str | None:
    """Use configured reranker artifact (lightweight .pkl or neural model dir) if available."""
    if reranker_path:
        return reranker_path
    cfg_r = load_config()["reranker"]
    art_path = resolve_path(cfg_r["artifact_path"])
    if art_path.is_file() or (art_path.is_dir() and any(art_path.iterdir())):
        return str(art_path)
    neural_path = resolve_path(cfg_r.get("neural_artifact_path", "models/minilm_ft"))
    if neural_path.is_dir() and any(neural_path.iterdir()):
        return str(neural_path)
    return None


def search_passages(
    query: str,
    user_id: str,
    retrieve_k: int | None = None,
    top_k: int | None = None,
    use_reranker: bool | None = None,
    reranker_path: str | None = None,
    client: QdrantClient | None = None,
    emb_model: SentenceTransformer | None = None,
    mode: str | None = None,
    fusion_strategy: str | None = None,
    semantic_weight: float | None = None,
    bm25_weight: float | None = None,
) -> list[dict[str, Any]]:
    """
    Permission-filtered retrieval (`tfidf`, `bm25`, `semantic`, or `hybrid`),
    optionally followed by cross-encoder reranking.

    The user's role is resolved server-side from the trusted user store via
    `user_id`. A raw `role` parameter is intentionally NOT accepted, preventing
    frontend or direct-caller role injection / RBAC bypass.
    """
    if not query or not isinstance(query, str) or not query.strip():
        return []
    if not user_id or not isinstance(user_id, str):
        return []

    # Resolve role server-side from the trusted user store; never trust a
    # role supplied directly by the caller.
    user = resolve_user_role(user_id)
    role = user["role"]

    cfg = load_config()
    ret_cfg = cfg["retrieval"]
    rerank_cfg = cfg["reranker"]

    active_mode = (mode or ret_cfg.get("default_mode", "hybrid")).lower()
    cand_k = int(retrieve_k if retrieve_k is not None else ret_cfg.get("candidate_k", 20))
    final_k = int(top_k if top_k is not None else ret_cfg.get("top_k", 5))
    apply_reranker = bool(rerank_cfg.get("enabled", True) if use_reranker is None else use_reranker)

    if active_mode == "tfidf":
        candidates = get_cached_tfidf_retriever().search(query, role=role, top_k=cand_k)
    elif active_mode == "bm25":
        candidates = get_cached_bm25_retriever().search(query, role=role, top_k=cand_k)
    elif active_mode == "semantic":
        qdrant = client or get_qdrant_client()
        model = emb_model or get_embedding_model()
        candidates = semantic_search_qdrant(query, role=role, top_k=cand_k, client=qdrant, emb_model=model)
    elif active_mode == "hybrid":
        qdrant = client or get_qdrant_client()
        model = emb_model or get_embedding_model()
        h_cfg = ret_cfg["hybrid"]
        sem_hits = semantic_search_qdrant(query, role=role, top_k=cand_k, client=qdrant, emb_model=model)
        bm25_hits = get_cached_bm25_retriever().search(query, role=role, top_k=cand_k)
        candidates = fuse_results(
            semantic_hits=sem_hits,
            bm25_hits=bm25_hits,
            top_k=cand_k,
            strategy=fusion_strategy or h_cfg.get("fusion_strategy", "rrf"),
            rrf_k=int(h_cfg.get("rrf_k", 60)),
            semantic_weight=float(semantic_weight if semantic_weight is not None else h_cfg.get("semantic_weight", 0.65)),
            bm25_weight=float(bm25_weight if bm25_weight is not None else h_cfg.get("bm25_weight", 0.35)),
        )
    else:
        raise ValueError(f"Unsupported retrieval mode: {active_mode!r}")

    if not candidates:
        return []

    if apply_reranker:
        model_path = resolve_reranker_path(reranker_path)
        return rerank(query, candidates, model_path=model_path, top_n=final_k)

    return candidates[:final_k]


def search_for_user(
    user_id: str,
    query: str,
    retrieve_k: int | None = None,
    top_k: int | None = None,
    use_reranker: bool | None = None,
    reranker_path: str | None = None,
    mode: str | None = None,
) -> dict[str, Any]:
    """Secure search for a given user_id (server-side role resolution)."""
    user = resolve_user_role(user_id)
    passages = search_passages(
        query=query,
        user_id=user_id,
        retrieve_k=retrieve_k,
        top_k=top_k,
        use_reranker=use_reranker,
        reranker_path=reranker_path,
        mode=mode,
    )
    return {
        "user": user,
        "query": query,
        "mode": mode or load_config()["retrieval"].get("default_mode", "hybrid"),
        "passages": passages,
    }
