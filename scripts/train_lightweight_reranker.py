"""
Lightweight Trainable Pairwise Reranker (CPU-efficient alternative).

Why this exists:
When GPU resources or pretrained Cross-Encoder checkpoints (e.g., cross-encoder/ms-marco-MiniLM-L-6-v2)
are unavailable or blocked offline, full transformer Cross-Encoder fine-tuning on CPU is slow
and unstable without a pretrained cross-attention head.

This script trains a fast, reproducible pairwise Logistic Regression / MLP reranker
on the EXACT same train-split relevance pairs (1 positive + 3 hard negatives per query,
1,344 pairs from 336 train queries) using multi-signal query-passage interaction features:
- Dense semantic cosine similarity (BAAI/bge-small-en-v1.5)
- Query-to-title+section cosine similarity
- Normalized BM25 score & TF-IDF bigram cosine similarity
- Content-word overlap recall & Jaccard similarity
- Title+section content-word overlap
- Exact bigram match ratio

Evaluates on the held-out TEST split (176 queries) and saves the model artifact to
models/lightweight_reranker/model.pkl.
"""

from __future__ import annotations

import json
import math
import pickle
import re
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from config_loader import get_path, load_config
from rerank import resolve_local_hf_snapshot

TOKEN_RE = re.compile(r"[a-z0-9]+")


def _tokens(text: str) -> list[str]:
    return [t for t in TOKEN_RE.findall((text or "").lower()) if t not in ENGLISH_STOP_WORDS]


def _bigrams(tokens: list[str]) -> set[tuple[str, str]]:
    return set(zip(tokens, tokens[1:])) if len(tokens) >= 2 else set()


def _compute_metrics(ranks: list[int | None]) -> dict[str, float]:
    out: dict[str, float] = {}
    for k in (1, 3, 5, 10):
        hits = [1.0 if (r is not None and r <= k) else 0.0 for r in ranks]
        precs = [(1.0 / k) if (r is not None and r <= k) else 0.0 for r in ranks]
        ndcgs = [(1.0 / math.log2(r + 1)) if (r is not None and r <= k) else 0.0 for r in ranks]
        out[f"precision@{k}"] = round(float(np.mean(precs)), 4)
        out[f"recall@{k}"] = round(float(np.mean(hits)), 4)
        out[f"hit_rate@{k}"] = round(float(np.mean(hits)), 4)
        out[f"ndcg@{k}"] = round(float(np.mean(ndcgs)), 4)
    out["mrr@10"] = round(float(np.mean([(1.0 / r) if (r is not None and r <= 10) else 0.0 for r in ranks])), 4)
    return out


class FeatureExtractor:
    """Deterministic query-passage interaction feature builder."""

    def __init__(self, passages_df: pd.DataFrame, emb_model: SentenceTransformer) -> None:
        self.passages_df = passages_df.reset_index(drop=True)
        self.emb_model = emb_model

        full_texts = self.passages_df["ptext"].tolist()
        title_texts = (self.passages_df["doc_title"] + " - " + self.passages_df["section_title"]).tolist()

        self.p_emb = emb_model.encode(full_texts, normalize_embeddings=True, batch_size=32, show_progress_bar=False)
        self.t_emb = emb_model.encode(title_texts, normalize_embeddings=True, batch_size=32, show_progress_bar=False)

        self.tfidf = TfidfVectorizer(ngram_range=(1, 2), stop_words="english")
        self.tfidf_mat = self.tfidf.fit_transform(full_texts)

        self.bm25_tokens = [_tokens(t) for t in full_texts]
        self.bm25 = BM25Okapi(self.bm25_tokens, k1=1.5, b=0.75)

        self.p_tok_sets = [set(_tokens(t)) for t in full_texts]
        self.t_tok_sets = [set(_tokens(t)) for t in title_texts]
        self.p_bigrams = [_bigrams(_tokens(t)) for t in full_texts]

    def pair_features(self, query: str, q_vec: np.ndarray, q_tfidf, q_bm25_scores: np.ndarray, p_idx: int) -> list[float]:
        sem_sim = float(np.dot(q_vec, self.p_emb[p_idx]))
        title_sem = float(np.dot(q_vec, self.t_emb[p_idx]))
        tfidf_sim = float(cosine_similarity(q_tfidf, self.tfidf_mat[p_idx])[0, 0])
        bm25_max = float(np.max(q_bm25_scores)) if np.max(q_bm25_scores) > 0 else 1.0
        bm25_norm = float(q_bm25_scores[p_idx] / bm25_max)

        qt = _tokens(query)
        q_set = set(qt)
        q_bg = _bigrams(qt)

        p_set = self.p_tok_sets[p_idx]
        t_set = self.t_tok_sets[p_idx]
        p_bg = self.p_bigrams[p_idx]

        q_recall = len(q_set & p_set) / len(q_set) if q_set else 0.0
        jaccard = len(q_set & p_set) / len(q_set | p_set) if (q_set | p_set) else 0.0
        title_overlap = len(q_set & t_set) / len(q_set) if q_set else 0.0
        bigram_overlap = len(q_bg & p_bg) / len(q_bg) if q_bg else 0.0

        return [
            sem_sim,
            title_sem,
            tfidf_sim,
            bm25_norm,
            q_recall,
            jaccard,
            title_overlap,
            bigram_overlap,
        ]


def main() -> dict[str, Any]:
    cfg = load_config()
    proc_dir = get_path("processed_dir", cfg)
    models_dir = get_path("models_dir", cfg)
    results_dir = get_path("results_dir", cfg)
    eval_dir = get_path("eval_dir", cfg)

    passages = pd.read_json(proc_dir / "passages.jsonl", lines=True)
    passages = passages[passages["status"] == "en_vigueur"].reset_index(drop=True)
    plan = pd.read_csv(proc_dir / "document_plan.csv")
    titles = dict(zip(plan["doc_id"], plan["doc_title"]))
    passages["doc_title"] = passages["doc_id"].map(titles)
    passages["ptext"] = passages["doc_title"] + " - " + passages["section_title"] + "\n" + passages["text"]

    questions = pd.read_csv(proc_dir / "questions_split.csv")
    train_df = questions[questions["split"] == "train"].reset_index(drop=True)
    test_df = questions[questions["split"] == "test"].reset_index(drop=True)

    emb_id = cfg["embeddings"]["model_name"]
    q_prefix = cfg["embeddings"]["query_prefix"]
    emb_snap = resolve_local_hf_snapshot(emb_id)
    emb_model = SentenceTransformer(emb_snap or emb_id)

    fe = FeatureExtractor(passages, emb_model)
    pos_idx_map = {rid: i for i, rid in enumerate(passages["response_id"])}

    # Build pairwise preference training examples (pos vs Hybrid+Semantic hard negatives)
    # Using pairwise feature differences (x_pos - x_neg) directly optimizes ranking order!
    t0 = time.time()
    train_q_vecs = emb_model.encode([q_prefix + q for q in train_df["question"]], normalize_embeddings=True, batch_size=32, show_progress_bar=False)
    X_train, y_train = [], []
    for (_, row), q_vec in zip(train_df.iterrows(), train_q_vecs):
        pos = pos_idx_map[row["response_id"]]
        sims = q_vec @ fe.p_emb.T
        q_bm25 = fe.bm25.get_scores(_tokens(row["question"]))
        q_tfidf = fe.tfidf.transform([row["question"]])

        # Hard negatives from union of semantic top-10 and bm25 top-10
        cand_pool = list(dict.fromkeys(np.argsort(-sims)[:10].tolist() + np.argsort(-q_bm25)[:10].tolist()))
        hard_negs = [int(i) for i in cand_pool if int(i) != pos][:5]

        f_pos = np.asarray(fe.pair_features(row["question"], q_vec, q_tfidf, q_bm25, pos), dtype=np.float32)
        for neg_i in hard_negs:
            f_neg = np.asarray(fe.pair_features(row["question"], q_vec, q_tfidf, q_bm25, neg_i), dtype=np.float32)
            X_train.append(f_pos - f_neg)
            y_train.append(1)
            X_train.append(f_neg - f_pos)
            y_train.append(0)

    X_train_arr = np.asarray(X_train, dtype=np.float32)
    y_train_arr = np.asarray(y_train, dtype=np.int32)

    clf = Pipeline([
        ("scaler", StandardScaler(with_mean=False)),
        ("logreg", LogisticRegression(C=0.25, fit_intercept=False, max_iter=1000, random_state=42)),
    ])
    clf.fit(X_train_arr, y_train_arr)
    train_duration = round(time.time() - t0, 2)

    # Save lightweight reranker artifact
    out_dir = models_dir / "lightweight_reranker"
    out_dir.mkdir(parents=True, exist_ok=True)
    artifact = {
        "pipeline": clf,
        "feature_names": [
            "sem_sim",
            "title_sem",
            "tfidf_sim",
            "bm25_norm",
            "q_recall",
            "jaccard",
            "title_overlap",
            "bigram_overlap",
        ],
    }
    with (out_dir / "model.pkl").open("wb") as f:
        pickle.dump(artifact, f)

    # Evaluate on held-out TEST split (N=176):
    # Compare Semantic-only, Hybrid (Weighted 0.65/0.35), and Hybrid + Lightweight Reranker
    test_q_vecs = emb_model.encode([q_prefix + q for q in test_df["question"]], normalize_embeddings=True, batch_size=32, show_progress_bar=False)
    ranks_sem, ranks_hybrid, ranks_lw = [], [], []

    for (_, row), q_vec in zip(test_df.iterrows(), test_q_vecs):
        gold = pos_idx_map[row["response_id"]]
        sem_scores = q_vec @ fe.p_emb.T
        sem_top20 = np.argsort(-sem_scores)[:20].tolist()
        q_bm25 = fe.bm25.get_scores(_tokens(row["question"]))
        bm25_top20 = np.argsort(-q_bm25)[:20].tolist()
        q_tfidf = fe.tfidf.transform([row["question"]])

        # Hybrid weighted candidate pool (top 20)
        pool = list(dict.fromkeys(sem_top20 + bm25_top20))
        s_vals = [float(sem_scores[i]) for i in pool]
        b_vals = [float(q_bm25[i]) for i in pool]
        s_lo, s_hi = min(s_vals), max(s_vals)
        b_lo, b_hi = min(b_vals), max(b_vals)

        hybrid_scored = []
        for idx in pool:
            sn = (float(sem_scores[idx]) - s_lo) / (s_hi - s_lo) if s_hi > s_lo else 0.0
            bn = (float(q_bm25[idx]) - b_lo) / (b_hi - b_lo) if b_hi > b_lo else 0.0
            hybrid_scored.append((0.65 * sn + 0.35 * bn, idx))
        hybrid_scored.sort(key=lambda x: (-x[0], x[1]))
        hybrid_top20 = [idx for _, idx in hybrid_scored[:20]]

        # Lightweight pairwise reranker scores the same Hybrid top-20 candidates
        feats = np.asarray([fe.pair_features(row["question"], q_vec, q_tfidf, q_bm25, idx) for idx in hybrid_top20], dtype=np.float32)
        scores_lw = clf.decision_function(feats)
        lw_order = [hybrid_top20[j] for j in np.argsort(-scores_lw)]

        ranks_sem.append(sem_top20.index(gold) + 1 if gold in sem_top20[:10] else None)
        ranks_hybrid.append(hybrid_top20.index(gold) + 1 if gold in hybrid_top20[:10] else None)
        ranks_lw.append(lw_order.index(gold) + 1 if gold in lw_order[:10] else None)

    weights = dict(zip(artifact["feature_names"], [round(float(w), 4) for w in clf.named_steps["logreg"].coef_[0]]))
    report = {
        "model_type": "StandardScaler + LogisticRegression Pairwise Reranker",
        "artifact_path": str(out_dir / "model.pkl"),
        "train_questions": len(train_df),
        "train_pairs": len(X_train_arr),
        "train_duration_seconds": train_duration,
        "test_questions": len(test_df),
        "learned_feature_weights": weights,
        "results": {
            "semantic_only": _compute_metrics(ranks_sem),
            "hybrid_weighted_no_rerank": _compute_metrics(ranks_hybrid),
            "hybrid_plus_lightweight_reranker": _compute_metrics(ranks_lw),
        },
    }

    results_dir.mkdir(parents=True, exist_ok=True)
    eval_dir.mkdir(parents=True, exist_ok=True)
    (results_dir / "reranker_lightweight.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (eval_dir / "reranker_lightweight.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report["results"], indent=2))
    print("Learned weights:", weights)
    return report


if __name__ == "__main__":
    main()
