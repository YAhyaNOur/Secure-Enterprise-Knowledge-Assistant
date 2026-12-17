"""
Unified retrieval methods for Secure Enterprise Knowledge Assistant:
- TF-IDF baseline (permission + status filtered before ranking)
- BM25 keyword retrieval (permission + status filtered before ranking)
- Semantic dense retrieval via Qdrant + SentenceTransformer
- Hybrid Search combining Semantic + BM25 via RRF or weighted fusion

All methods enforce RBAC (allowed_roles) and document status (en_vigueur)
BEFORE ranking, ensuring unauthorized or archived passages never appear.
"""

from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from qdrant_client import QdrantClient, models
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from config_loader import get_path, load_config

TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize(text: str, lowercase: bool = True, remove_stopwords: bool = True) -> list[str]:
    """Tokenize text for BM25 keyword retrieval."""
    if not text:
        return []
    processed = text.lower() if lowercase else text
    tokens = TOKEN_RE.findall(processed)
    if remove_stopwords:
        tokens = [t for t in tokens if t not in ENGLISH_STOP_WORDS]
    return tokens


def load_active_passages() -> list[dict[str, Any]]:
    """Load active (`en_vigueur`) passages enriched with document metadata."""
    cfg = load_config()
    processed_dir = get_path("processed_dir", cfg)
    passages_path = processed_dir / "passages.jsonl"
    meta_path = processed_dir / "metadata.csv"

    if not passages_path.exists() or not meta_path.exists():
        return []

    meta_df = pd.read_csv(meta_path)
    titles = dict(zip(meta_df["doc_id"], meta_df["title"]))
    active_status = cfg["security"].get("active_status_value", "en_vigueur")

    passages: list[dict[str, Any]] = []
    with passages_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            p = json.loads(line)
            if p.get("status") != active_status:
                continue
            p["doc_title"] = p.get("doc_title") or titles.get(p["doc_id"], p["doc_id"])
            p["embed_text"] = f"{p['doc_title']} - {p['section_title']}\n{p['text']}"
            passages.append(p)
    return passages


def _is_authorized(passage: dict[str, Any], role: str) -> bool:
    roles = passage.get("allowed_roles", [])
    if isinstance(roles, str):
        roles = [r.strip() for r in roles.split(";")]
    return role in roles


class TfidfPassageRetriever:
    """Permission-aware TF-IDF cosine similarity retriever (baseline)."""

    def __init__(self, passages: list[dict[str, Any]] | None = None) -> None:
        cfg = load_config()
        t_cfg = cfg["retrieval"]["tfidf"]
        self.passages = passages if passages is not None else load_active_passages()
        self.min_score = float(t_cfg.get("min_score", 0.0))
        ngram_range = tuple(t_cfg.get("ngram_range", [1, 2]))
        stop_words = t_cfg.get("stop_words", "english")

        self.vectorizer: TfidfVectorizer | None = None
        self.matrix = None
        if self.passages:
            self.vectorizer = TfidfVectorizer(ngram_range=ngram_range, stop_words=stop_words)
            self.matrix = self.vectorizer.fit_transform([p["embed_text"] for p in self.passages])

    def search(self, query: str, role: str, top_k: int = 5) -> list[dict[str, Any]]:
        if not query or not query.strip() or not self.passages or self.vectorizer is None:
            return []

        auth_indices = [i for i, p in enumerate(self.passages) if _is_authorized(p, role)]
        if not auth_indices:
            return []

        q_vec = self.vectorizer.transform([query.strip()])
        sims = cosine_similarity(q_vec, self.matrix[auth_indices]).ravel()

        # Stable sort: descending score, then passage_id ascending
        ranked_positions = sorted(
            range(len(auth_indices)),
            key=lambda pos: (-float(sims[pos]), self.passages[auth_indices[pos]]["passage_id"]),
        )

        results: list[dict[str, Any]] = []
        for pos in ranked_positions[:top_k]:
            score = float(sims[pos])
            if score < self.min_score:
                continue
            item = dict(self.passages[auth_indices[pos]])
            item["retrieval_score"] = score
            item["tfidf_score"] = score
            item["retrieval_method"] = "tfidf"
            results.append(item)
        return results


class Bm25PassageRetriever:
    """Permission-aware BM25Okapi keyword retriever."""

    def __init__(self, passages: list[dict[str, Any]] | None = None) -> None:
        cfg = load_config()
        b_cfg = cfg["retrieval"]["bm25"]
        self.passages = passages if passages is not None else load_active_passages()
        self.k1 = float(b_cfg.get("k1", 1.5))
        self.b = float(b_cfg.get("b", 0.75))
        self.lowercase = bool(b_cfg.get("lowercase", True))
        self.remove_stopwords = bool(b_cfg.get("remove_stopwords", True))

        self.tokenized_corpus = [
            tokenize(p["embed_text"], lowercase=self.lowercase, remove_stopwords=self.remove_stopwords)
            for p in self.passages
        ]
        self.bm25 = BM25Okapi(self.tokenized_corpus, k1=self.k1, b=self.b) if self.tokenized_corpus else None

    def search(self, query: str, role: str, top_k: int = 5) -> list[dict[str, Any]]:
        if not query or not query.strip() or not self.passages or self.bm25 is None:
            return []

        q_tokens = tokenize(query.strip(), lowercase=self.lowercase, remove_stopwords=self.remove_stopwords)
        if not q_tokens:
            return []

        auth_indices = [i for i, p in enumerate(self.passages) if _is_authorized(p, role)]
        if not auth_indices:
            return []

        all_scores = self.bm25.get_scores(q_tokens)
        ranked_positions = sorted(
            auth_indices,
            key=lambda idx: (-float(all_scores[idx]), self.passages[idx]["passage_id"]),
        )

        results: list[dict[str, Any]] = []
        for idx in ranked_positions[:top_k]:
            score = float(all_scores[idx])
            item = dict(self.passages[idx])
            item["retrieval_score"] = score
            item["bm25_score"] = score
            item["retrieval_method"] = "bm25"
            results.append(item)
        return results


def semantic_search_qdrant(
    query: str,
    role: str,
    top_k: int = 10,
    client: QdrantClient | None = None,
    emb_model: SentenceTransformer | None = None,
) -> list[dict[str, Any]]:
    """Permission-aware dense semantic retrieval via Qdrant."""
    if not query or not query.strip():
        return []

    cfg = load_config()
    collection = cfg["vector_db"]["collection_name"]
    query_prefix = cfg["embeddings"]["query_prefix"]
    normalize = bool(cfg["embeddings"].get("normalize", True))
    active_status = cfg["security"].get("active_status_value", "en_vigueur")

    if client is None or emb_model is None:
        raise ValueError("client and emb_model must be provided to semantic_search_qdrant.")

    if not client.collection_exists(collection):
        return []

    vec = emb_model.encode(query_prefix + query.strip(), normalize_embeddings=normalize).tolist()
    flt = models.Filter(
        must=[
            models.FieldCondition(key="status", match=models.MatchValue(value=active_status)),
            models.FieldCondition(key="allowed_roles", match=models.MatchValue(value=role)),
        ]
    )
    hits = client.query_points(
        collection,
        query=vec,
        query_filter=flt,
        limit=top_k,
        with_payload=True,
    ).points

    results: list[dict[str, Any]] = []
    for hit in hits:
        item = dict(hit.payload)
        score = float(hit.score)
        item["retrieval_score"] = score
        item["semantic_score"] = score
        item["retrieval_method"] = "semantic"
        results.append(item)
    return results


def fuse_results(
    semantic_hits: list[dict[str, Any]],
    bm25_hits: list[dict[str, Any]],
    top_k: int = 5,
    strategy: str = "rrf",
    rrf_k: int = 60,
    semantic_weight: float = 0.65,
    bm25_weight: float = 0.35,
) -> list[dict[str, Any]]:
    """
    Combine semantic and BM25 ranked lists with deduplication and stable ranking.
    Preserves `semantic_score` (for calibrated out-of-corpus refusal checks),
    `bm25_score`, and `fusion_score`.
    """
    by_pid: dict[str, dict[str, Any]] = {}
    sem_ranks: dict[str, int] = {}
    bm25_ranks: dict[str, int] = {}
    sem_scores: dict[str, float] = {}
    bm25_scores: dict[str, float] = {}

    for rank, item in enumerate(semantic_hits, start=1):
        pid = item["passage_id"]
        by_pid[pid] = dict(item)
        sem_ranks[pid] = rank
        sem_scores[pid] = float(item.get("semantic_score", item.get("retrieval_score", 0.0)))

    for rank, item in enumerate(bm25_hits, start=1):
        pid = item["passage_id"]
        if pid not in by_pid:
            by_pid[pid] = dict(item)
        bm25_ranks[pid] = rank
        bm25_scores[pid] = float(item.get("bm25_score", item.get("retrieval_score", 0.0)))

    if not by_pid:
        return []

    max_sem = max(sem_scores.values(), default=0.0)
    min_sem = min(sem_scores.values(), default=0.0)
    max_bm25 = max(bm25_scores.values(), default=0.0)
    min_bm25 = min(bm25_scores.values(), default=0.0)

    def _norm(val: float, lo: float, hi: float) -> float:
        if hi <= lo:
            return 1.0 if val > 0 else 0.0
        return (val - lo) / (hi - lo)

    scored: list[tuple[float, float, str, dict[str, Any]]] = []
    for pid, item in by_pid.items():
        s_score = sem_scores.get(pid, 0.0)
        b_score = bm25_scores.get(pid, 0.0)

        if strategy == "weighted":
            s_norm = _norm(s_score, min_sem, max_sem) if pid in sem_scores else 0.0
            b_norm = _norm(b_score, min_bm25, max_bm25) if pid in bm25_scores else 0.0
            f_score = (semantic_weight * s_norm) + (bm25_weight * b_norm)
        else:
            # Reciprocal Rank Fusion
            s_term = (semantic_weight / (rrf_k + sem_ranks[pid])) if pid in sem_ranks else 0.0
            b_term = (bm25_weight / (rrf_k + bm25_ranks[pid])) if pid in bm25_ranks else 0.0
            f_score = s_term + b_term

        enriched = dict(item)
        enriched["semantic_score"] = s_score
        enriched["bm25_score"] = b_score
        enriched["fusion_score"] = float(f_score)
        # Keep retrieval_score calibrated to semantic cosine when available, else fusion_score
        enriched["retrieval_score"] = float(s_score) if pid in sem_scores else float(f_score)
        enriched["retrieval_method"] = f"hybrid_{strategy}"
        scored.append((f_score, s_score, pid, enriched))

    # Deterministic tie-breaking: fusion_score desc, semantic_score desc, passage_id asc
    scored.sort(key=lambda x: (-x[0], -x[1], x[2]))
    return [row[3] for row in scored[:top_k]]


@lru_cache(maxsize=1)
def get_cached_tfidf_retriever() -> TfidfPassageRetriever:
    return TfidfPassageRetriever()


@lru_cache(maxsize=1)
def get_cached_bm25_retriever() -> Bm25PassageRetriever:
    return Bm25PassageRetriever()


def invalidate_lexical_caches() -> None:
    """Clear cached TF-IDF and BM25 indices after corpus ingestion/update/deletion."""
    get_cached_tfidf_retriever.cache_clear()
    get_cached_bm25_retriever.cache_clear()
