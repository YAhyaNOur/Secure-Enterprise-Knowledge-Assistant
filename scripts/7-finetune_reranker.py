"""
Fine-tuning a Cross-Encoder reranker using relevance examples (train split only).

Pipeline:
1. Reference retriever: BAAI/bge-small-en-v1.5 on the 64 active passages.
2. Relevance examples: for each training question (336 total), 1 positive passage
   (label=1.0) and `negs` hard-negative passages from top retriever errors (label=0.0).
3. Fine-tunes a lightweight Cross-Encoder on CPU and saves artifacts to models/<name>/.
4. Evaluates on the held-out TEST split (176 questions) across Recall@K, Precision@K,
   NDCG@K, Hit Rate@K, and MRR@10, comparing baseline vs fine-tuned reranker.

Note on offline/cached environments:
If --base is not cached locally and Hugging Face Hub is unreachable, automatically
resolves the locally cached BAAI/bge-small-en-v1.5 snapshot as the Cross-Encoder
backbone and records the exact base model path used in the JSON report.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sentence_transformers import CrossEncoder, InputExample, SentenceTransformer
from torch.utils.data import DataLoader

from config_loader import get_path, load_config
from rerank import resolve_local_hf_snapshot

_CFG = load_config()
ROOT = Path(__file__).resolve().parent.parent
PROC = get_path("processed_dir", _CFG)
EVAL = get_path("eval_dir", _CFG)
MODELS = get_path("models_dir", _CFG)
RESULTS = get_path("results_dir", _CFG)

EMB_MODEL = _CFG["embeddings"]["model_name"]
QUERY_PREFIX = _CFG["embeddings"]["query_prefix"]
SEED = int(_CFG["reranker"]["training"].get("seed", 42))
TOP_K = 10


def load_data():
    """Load active passages (with doc_title) and train/test question split."""
    passages = pd.read_json(PROC / "passages.jsonl", lines=True)
    passages = passages[passages["status"] == "en_vigueur"].reset_index(drop=True)
    assert passages["response_id"].is_unique, "duplicate response_id among active passages"
    questions = pd.read_csv(PROC / "questions_split.csv")
    plan = pd.read_csv(PROC / "document_plan.csv")

    titles = dict(zip(plan["doc_id"], plan["doc_title"]))
    passages["doc_title"] = passages["doc_id"].map(titles)
    passages["ptext"] = (
        passages["doc_title"] + " - " + passages["section_title"] + "\n" + passages["text"]
    )
    return passages.reset_index(drop=True), questions


def encode(model, texts):
    return model.encode(list(texts), normalize_embeddings=True, batch_size=32, show_progress_bar=False)


def retrieve(emb_model, p_emb, questions_txt):
    """Top-K passages by cosine similarity (without role filter for pure ranking eval)."""
    q_emb = encode(emb_model, [QUERY_PREFIX + q for q in questions_txt])
    sims = q_emb @ p_emb.T
    return np.argsort(-sims, axis=1)[:, :TOP_K]


def rerank_lists(ce, questions_txt, top, passages):
    """Re-order TOP_K candidates per question using the Cross-Encoder."""
    ordered = []
    for q, cand in zip(questions_txt, top):
        pairs = [(q, passages.loc[i, "ptext"]) for i in cand]
        scores = np.asarray(ce.predict(pairs, show_progress_bar=False))
        order = np.argsort(-scores)
        ordered.append([cand[j] for j in order])
    return ordered


def build_train_samples(train_df, passages, emb_model, p_emb, negs):
    """1 positive pair + `negs` hard negatives per training question."""
    pos_idx = {rid: i for i, rid in enumerate(passages["response_id"])}
    top = retrieve(emb_model, p_emb, train_df["question"].tolist())

    samples = []
    for (_, row), ranked in zip(train_df.iterrows(), top):
        pos = pos_idx[row["response_id"]]
        samples.append(InputExample(texts=[row["question"], passages.loc[pos, "ptext"]], label=1.0))
        hard_negs = [i for i in ranked if i != pos][:negs]
        for i in hard_negs:
            samples.append(InputExample(texts=[row["question"], passages.loc[i, "ptext"]], label=0.0))
    return samples


def compute_metrics(ranked_lists, positives):
    """Precision@K, Recall@K, Hit Rate@K, NDCG@K (K=1,3,5,10), and MRR@10."""
    ranks = []
    for ranked, pos in zip(ranked_lists, positives):
        ranked = list(ranked)
        ranks.append(ranked.index(pos) + 1 if pos in ranked else None)

    out = {}
    for k in (1, 3, 5, 10):
        hits = [1.0 if (r is not None and r <= k) else 0.0 for r in ranks]
        precs = [(1.0 / k) if (r is not None and r <= k) else 0.0 for r in ranks]
        ndcgs = [(1.0 / math.log2(r + 1)) if (r is not None and r <= k) else 0.0 for r in ranks]
        out[f"precision@{k}"] = round(float(np.mean(precs)), 4)
        out[f"recall@{k}"] = round(float(np.mean(hits)), 4)
        out[f"hit_rate@{k}"] = round(float(np.mean(hits)), 4)
        out[f"ndcg@{k}"] = round(float(np.mean(ndcgs)), 4)
    out["mrr@10"] = round(float(np.mean([1 / r if r is not None and r <= 10 else 0.0 for r in ranks])), 4)
    return out


def resolve_base_model(requested_base: str) -> tuple[str, str]:
    """Resolve requested base model from local cache, else fallback to cached BGE-small backbone."""
    snap = resolve_local_hf_snapshot(requested_base)
    if snap:
        return snap, requested_base

    fallback_id = _CFG["reranker"].get("fallback_backbone", "BAAI/bge-small-en-v1.5")
    fb_snap = resolve_local_hf_snapshot(fallback_id)
    if fb_snap:
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        print(f"Note: {requested_base} is not in local HF cache; using cached local backbone {fallback_id} ({fb_snap}).")
        return fb_snap, fallback_id
    return requested_base, requested_base


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=_CFG["reranker"]["model_name"])
    ap.add_argument("--epochs", type=int, default=int(_CFG["reranker"]["training"]["epochs"]))
    ap.add_argument("--negs", type=int, default=int(_CFG["reranker"]["training"]["hard_negatives"]))
    ap.add_argument("--batch", type=int, default=int(_CFG["reranker"]["batch_size"]))
    ap.add_argument("--lr", type=float, default=float(_CFG["reranker"]["training"]["learning_rate"]))
    ap.add_argument("--name", default="minilm_ft")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--max-length", type=int, default=int(_CFG["reranker"]["max_length"]))
    ap.add_argument("--unfreeze-layers", type=int, default=2,
                    help="number of top transformer encoder layers to fine-tune (plus pooler/classifier)")
    args = ap.parse_args()

    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    base_path, resolved_base_id = resolve_base_model(args.base)

    passages, questions = load_data()
    emb_snap = resolve_local_hf_snapshot(EMB_MODEL)
    emb = SentenceTransformer(emb_snap or EMB_MODEL)
    p_emb = encode(emb, passages["ptext"])
    pos_idx = {rid: i for i, rid in enumerate(passages["response_id"])}

    test = questions[questions["split"] == "test"].reset_index(drop=True)
    test_q = test["question"].tolist()
    test_top = retrieve(emb, p_emb, test_q)
    test_pos = [pos_idx[r] for r in test["response_id"]]

    results = {}

    # 1. Retriever alone
    results["retriever_only"] = compute_metrics(test_top, test_pos)
    print("Retriever only:", results["retriever_only"])

    # 2. Baseline Cross-Encoder (before fine-tuning)
    torch.manual_seed(SEED)
    base_ce = CrossEncoder(base_path, num_labels=1, max_length=args.max_length)
    results["reranker_baseline"] = compute_metrics(rerank_lists(base_ce, test_q, test_top, passages), test_pos)
    print("Reranker baseline (pre-FT):", results["reranker_baseline"])

    # 3. Fine-tuning on TRAIN split only
    train = questions[questions["split"] == "train"].reset_index(drop=True)
    if args.limit:
        train = train.head(args.limit)
    else:
        assert len(train) == 336, f"Unexpected train split size: {len(train)}"

    samples = build_train_samples(train, passages, emb, p_emb, args.negs)
    n_pos = sum(s.label == 1.0 for s in samples)
    print(f"Training pairs: {len(samples)} ({n_pos} positive, {len(samples) - n_pos} hard-negative)")

    loader = DataLoader(samples, shuffle=True, batch_size=args.batch)
    torch.manual_seed(SEED)
    ft = CrossEncoder(base_path, num_labels=1, max_length=args.max_length)

    if args.unfreeze_layers > 0 and hasattr(ft.model, "bert"):
        total_layers = len(ft.model.bert.encoder.layer)
        keep_from = max(0, total_layers - args.unfreeze_layers)
        allowed_prefixes = [f"encoder.layer.{i}." for i in range(keep_from, total_layers)] + ["pooler.", "classifier."]
        for name, param in ft.model.named_parameters():
            if not any(tag in name for tag in allowed_prefixes):
                param.requires_grad = False

    trainable_params = sum(p.numel() for p in ft.model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in ft.model.parameters())
    print(f"Trainable parameters: {trainable_params:,} / {total_params:,} (top {args.unfreeze_layers} encoder layers + head)")

    out_dir = MODELS / args.name
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    ft.fit(
        train_dataloader=loader,
        epochs=args.epochs,
        warmup_steps=max(1, int(0.1 * len(loader) * args.epochs)),
        optimizer_params={"lr": args.lr},
        output_path=str(out_dir),
        show_progress_bar=True,
    )
    ft.save(str(out_dir))
    duration = round(time.time() - t0, 1)

    # 4. Evaluate fine-tuned Cross-Encoder on TEST split
    results["reranker_finetuned"] = compute_metrics(rerank_lists(ft, test_q, test_top, passages), test_pos)
    print("Reranker fine-tuned:", results["reranker_finetuned"])

    report = {
        "requested_base_model": args.base,
        "resolved_base_model": resolved_base_id,
        "resolved_base_path": base_path,
        "output_artifact": str(out_dir),
        "epochs": args.epochs,
        "negs_per_question": args.negs,
        "batch_size": args.batch,
        "learning_rate": args.lr,
        "max_length": args.max_length,
        "unfrozen_encoder_layers": args.unfreeze_layers,
        "trainable_parameters": trainable_params,
        "total_parameters": total_params,
        "seed": SEED,
        "train_questions": len(train),
        "train_pairs": len(samples),
        "train_duration_seconds": duration,
        "test_questions": len(test),
        "results": results,
    }
    EVAL.mkdir(parents=True, exist_ok=True)
    RESULTS.mkdir(parents=True, exist_ok=True)
    out_json = EVAL / f"reranker_{args.name}.json"
    out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    (RESULTS / f"reranker_{args.name}.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nReport saved to {out_json} and {RESULTS / f'reranker_{args.name}.json'}")


if __name__ == "__main__":
    main()
