"""
Module unifie de recherche RBAC + reranking pour le Secure Enterprise Knowledge Assistant.

Regles de securite :
- Le role est toujours resolu cote serveur depuis synthetic/users.csv a partir de user_id.
- Le filtrage Qdrant (status == "en_vigueur" ET role dans allowed_roles) est applique
  avant tout classement ou reranking. Un passage interdit n'est jamais recupere.
"""

from functools import lru_cache
from pathlib import Path

import pandas as pd
from qdrant_client import QdrantClient, models
from sentence_transformers import SentenceTransformer

from rerank import rerank

ROOT = Path(__file__).resolve().parents[1]
SYN = ROOT / "synthetic"
PROCESSED = ROOT / "data" / "processed"
QDRANT_PATH = ROOT / "data" / "qdrant"
MODELS = ROOT / "models"

COLLECTION = "kb_passages"
EMB_MODEL = "BAAI/bge-small-en-v1.5"
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
DEFAULT_FINETUNED_RERANKER = MODELS / "minilm_ft"


@lru_cache(maxsize=1)
def get_qdrant_client() -> QdrantClient:
    """Retourne un client Qdrant local mis en cache."""
    return QdrantClient(path=str(QDRANT_PATH))


@lru_cache(maxsize=1)
def get_embedding_model() -> SentenceTransformer:
    """Retourne le modele d'embedding mis en cache."""
    return SentenceTransformer(EMB_MODEL)


def load_users() -> dict[str, dict]:
    """Charge la table des utilisateurs depuis synthetic/users.csv."""
    df = pd.read_csv(SYN / "users.csv")
    return {
        row["user_id"]: {
            "user_id": row["user_id"],
            "name": row["name"],
            "role": row["role"],
        }
        for _, row in df.iterrows()
    }


def resolve_user_role(user_id: str) -> dict:
    """Resout l'identifiant utilisateur vers son profil et son role cote serveur."""
    users = load_users()
    if user_id not in users:
        raise ValueError(f"Utilisateur inconnu : {user_id!r}")
    return users[user_id]


def load_metadata() -> pd.DataFrame:
    """Charge les metadonnees des documents depuis data/processed/metadata.csv."""
    return pd.read_csv(PROCESSED / "metadata.csv")


def get_user_permissions_data(user_id: str) -> dict:
    """Retourne le role d'un utilisateur et la liste des documents auxquels il a acces."""
    user = resolve_user_role(user_id)
    role = user["role"]
    meta = load_metadata()
    accessible = []
    for _, row in meta.iterrows():
        roles = [r.strip() for r in str(row["roles_autorises"]).split(";")]
        if role in roles:
            accessible.append({
                "doc_id": row["doc_id"],
                "title": row["title"],
                "department": row["department"],
                "version": row["version"],
                "status": row["statut"],
                "confidentiality": row["confidentialite"],
                "n_sections": int(row["n_sections"]),
            })
    return {
        "user": user,
        "accessible_count": len(accessible),
        "accessible_documents": accessible,
    }


def get_document_metadata_data(user_id: str, doc_id: str) -> dict:
    """Retourne les metadonnees d'un document uniquement si le role de l'utilisateur y donne acces."""
    user = resolve_user_role(user_id)
    role = user["role"]
    meta = load_metadata()
    match = meta[meta["doc_id"] == doc_id]
    if match.empty:
        return {
            "found": False,
            "authorized": False,
            "doc_id": doc_id,
            "error": f"Document inconnu : {doc_id}",
        }

    row = match.iloc[0]
    allowed_roles = [r.strip() for r in str(row["roles_autorises"]).split(";")]
    if role not in allowed_roles:
        return {
            "found": True,
            "authorized": False,
            "doc_id": doc_id,
            "error": f"Acces refuse : le role {role!r} n'est pas autorise pour {doc_id}.",
        }

    return {
        "found": True,
        "authorized": True,
        "doc_id": row["doc_id"],
        "title": row["title"],
        "department": row["department"],
        "type": row["type"],
        "version": row["version"],
        "created": row["date_creation"],
        "updated": row["date_maj"],
        "status": row["statut"],
        "confidentiality": row["confidentialite"],
        "allowed_roles": allowed_roles,
        "n_sections": int(row["n_sections"]),
    }


def resolve_reranker_path(reranker_path: str | None = None) -> str | None:
    """Utilise le reranker affine s'il existe, sinon le modele pre-entraine par defaut."""
    if reranker_path:
        return reranker_path
    if DEFAULT_FINETUNED_RERANKER.exists() and any(DEFAULT_FINETUNED_RERANKER.iterdir()):
        return str(DEFAULT_FINETUNED_RERANKER)
    return None


def search_passages(
    query: str,
    role: str,
    retrieve_k: int = 10,
    top_k: int = 5,
    use_reranker: bool = True,
    reranker_path: str | None = None,
    client: QdrantClient | None = None,
    emb_model: SentenceTransformer | None = None,
) -> list[dict]:
    """
    Recherche filtree par statut (en_vigueur) et role, suivie du reranking cross-encodeur.
    """
    qdrant = client or get_qdrant_client()
    model = emb_model or get_embedding_model()

    vec = model.encode(QUERY_PREFIX + query, normalize_embeddings=True).tolist()
    flt = models.Filter(must=[
        models.FieldCondition(key="status", match=models.MatchValue(value="en_vigueur")),
        models.FieldCondition(key="allowed_roles", match=models.MatchValue(value=role)),
    ])
    hits = qdrant.query_points(
        COLLECTION,
        query=vec,
        query_filter=flt,
        limit=retrieve_k,
        with_payload=True,
    ).points

    candidates = []
    for hit in hits:
        item = dict(hit.payload)
        item["retrieval_score"] = float(hit.score)
        candidates.append(item)

    if not candidates:
        return []

    if use_reranker:
        model_path = resolve_reranker_path(reranker_path)
        return rerank(query, candidates, model_path=model_path, top_n=top_k)

    return candidates[:top_k]


def search_for_user(
    user_id: str,
    query: str,
    retrieve_k: int = 10,
    top_k: int = 5,
    use_reranker: bool = True,
    reranker_path: str | None = None,
) -> dict:
    """Recherche securisee pour un user_id donne (resolution du role cote serveur)."""
    user = resolve_user_role(user_id)
    passages = search_passages(
        query=query,
        role=user["role"],
        retrieve_k=retrieve_k,
        top_k=top_k,
        use_reranker=use_reranker,
        reranker_path=reranker_path,
    )
    return {
        "user": user,
        "query": query,
        "passages": passages,
    }
