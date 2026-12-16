"""
Reranking module supporting both:
1. Lightweight Pairwise Reranker (.pkl trained on multi-signal query-passage features)
2. Cross-Encoder neural reranker (Hugging Face / local models/<name>/ directory)

Contract:
    rerank(question, candidates, model_path=None, top_n=None) -> list[dict]

Security rule:
- Never widens candidate scope; only reorders passages already filtered by
  role and active version status.
"""

from __future__ import annotations

import os
import pickle
import re
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder, SentenceTransformer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from config_loader import load_config, resolve_path

_CFG = load_config()
DEFAULT_MODEL = _CFG["reranker"]["model_name"]
MAX_LENGTH = int(_CFG["reranker"].get("max_length", 128))
_TOK_RE = re.compile(r"[a-z0-9]+")


def resolve_local_hf_snapshot(model_id: str) -> str | None:
    """Return local Hugging Face snapshot directory if already cached on disk."""
    cache_dir = Path.home() / ".cache" / "huggingface" / "hub" / f"models--{model_id.replace('/', '--')}" / "snapshots"
    if cache_dir.exists():
        snaps = sorted([p for p in cache_dir.iterdir() if p.is_dir()])
        if snaps:
            return str(snaps[-1])
    return None


@lru_cache(maxsize=2)
def _load_emb_for_rerank() -> SentenceTransformer:
    emb_id = load_config()["embeddings"]["model_name"]
    snap = resolve_local_hf_snapshot(emb_id)
    if snap:
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
        return SentenceTransformer(snap)
    return SentenceTransformer(emb_id)


@lru_cache(maxsize=4)
def _load_lightweight(pkl_path: str) -> dict[str, Any]:
    with open(pkl_path, "rb") as f:
        return pickle.load(f)


@lru_cache(maxsize=4)
def _load_cross_encoder(model_path: str | None) -> CrossEncoder:
    cfg = load_config()["reranker"]
    max_len = int(cfg.get("max_length", MAX_LENGTH))

    if model_path and Path(model_path).is_dir() and any(Path(model_path).iterdir()):
        return CrossEncoder(model_path, max_length=max_len)

    configured = model_path or cfg["model_name"]
    local_snap = resolve_local_hf_snapshot(configured)
    if local_snap:
        return CrossEncoder(local_snap, max_length=max_len)

    fallback_id = cfg.get("fallback_backbone", "BAAI/bge-small-en-v1.5")
    fallback_snap = resolve_local_hf_snapshot(fallback_id)
    if fallback_snap:
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
        return CrossEncoder(fallback_snap, num_labels=1, max_length=max_len)

    return CrossEncoder(configured, max_length=max_len)


def _format_candidate_text(candidate: dict) -> str:
    """Build canonical '<doc_title> - <section_title>\\n<text>' if ptext is absent."""
    if "ptext" in candidate and candidate["ptext"]:
        return candidate["ptext"]
    text = candidate.get("text", "")
    doc_title = candidate.get("doc_title")
    section_title = candidate.get("section_title")
    if doc_title and section_title:
        return f"{doc_title} - {section_title}\n{text}"
    if section_title:
        return f"{section_title}\n{text}"
    return text


def _toks(text: str) -> list[str]:
    return [t for t in _TOK_RE.findall((text or "").lower()) if t not in ENGLISH_STOP_WORDS]


def _bigrams(tokens: list[str]) -> set[tuple[str, str]]:
    return set(zip(tokens, tokens[1:])) if len(tokens) >= 2 else set()


def _score_lightweight(question: str, candidates: list[dict], pkl_path: str) -> np.ndarray:
    artifact = _load_lightweight(pkl_path)
    clf = artifact["pipeline"]
    emb_model = _load_emb_for_rerank()
    q_prefix = load_config()["embeddings"]["query_prefix"]

    full_texts = [_format_candidate_text(c) for c in candidates]
    title_texts = [
        f"{c.get('doc_title', c.get('doc_id', ''))} - {c.get('section_title', '')}".strip(" -")
        for c in candidates
    ]

    q_vec = emb_model.encode(q_prefix + question, normalize_embeddings=True, show_progress_bar=False)
    p_vecs = emb_model.encode(full_texts, normalize_embeddings=True, show_progress_bar=False)
    t_vecs = emb_model.encode(title_texts, normalize_embeddings=True, show_progress_bar=False)

    tfidf = TfidfVectorizer(ngram_range=(1, 2), stop_words="english")
    try:
        tfidf_mat = tfidf.fit_transform(full_texts)
        q_tfidf = tfidf.transform([question])
        tfidf_sims = cosine_similarity(q_tfidf, tfidf_mat).ravel()
    except ValueError:
        tfidf_sims = np.zeros(len(candidates), dtype=np.float32)

    bm25_corpus = [_toks(t) for t in full_texts]
    if any(bm25_corpus):
        bm25 = BM25Okapi(bm25_corpus, k1=1.5, b=0.75)
        bm25_scores = bm25.get_scores(_toks(question))
    else:
        bm25_scores = np.zeros(len(candidates), dtype=np.float32)
    bm25_max = float(np.max(bm25_scores)) if np.max(bm25_scores) > 0 else 1.0

    qt = _toks(question)
    q_set = set(qt)
    q_bg = _bigrams(qt)

    feats = []
    for i in range(len(candidates)):
        p_set = set(_toks(full_texts[i]))
        t_set = set(_toks(title_texts[i]))
        p_bg = _bigrams(_toks(full_texts[i]))
        feats.append([
            float(np.dot(q_vec, p_vecs[i])),
            float(np.dot(q_vec, t_vecs[i])),
            float(tfidf_sims[i]),
            float(bm25_scores[i] / bm25_max),
            len(q_set & p_set) / len(q_set) if q_set else 0.0,
            len(q_set & p_set) / len(q_set | p_set) if (q_set | p_set) else 0.0,
            len(q_set & t_set) / len(q_set) if q_set else 0.0,
            len(q_bg & p_bg) / len(q_bg) if q_bg else 0.0,
        ])
    return np.asarray(clf.decision_function(np.asarray(feats, dtype=np.float32)))


def rerank(
    question: str,
    candidates: list[dict],
    model_path: str | None = None,
    top_n: int | None = None,
) -> list[dict]:
    if not candidates or not question or not question.strip():
        return []

    cfg_path = str(resolve_path(load_config()["reranker"]["artifact_path"]))
    target = model_path or cfg_path

    if target.endswith(".pkl") and Path(target).exists():
        scores = _score_lightweight(question, candidates, target)
    else:
        ce = _load_cross_encoder(model_path)
        texts = [_format_candidate_text(c) for c in candidates]
        scores = np.asarray(ce.predict([(question, t) for t in texts], show_progress_bar=False))

    order = np.argsort(-scores)
    ranked = []
    for i in order:
        item = dict(candidates[i])
        item["rerank_score"] = float(scores[i])
        ranked.append(item)

    return ranked[:top_n] if top_n else ranked
