# Reranker Comparison — Secure Enterprise Knowledge Assistant

## Summary

Reranker comparison run over **176 test queries** with a candidate pool of **k=20** per query, using hybrid weighted fusion (BM25 0.35 + Semantic 0.65) as the base retriever. Four reranker configurations were evaluated on Precision@K, Recall@K, Hit Rate@K, nDCG@K, and MRR@K.

**Best configuration:** Hybrid + Lightweight Pairwise Reranker (`models/lightweight_reranker/model.pkl`), achieving the highest Precision@1 (0.9091), nDCG@1 (0.9091), Hit@1 (0.9091), and MRR@10 (0.9476).

## Results table (176 queries)

| Config | Label | P@1 | R@1 | Hit@1 | nDCG@1 | P@3 | R@3 | nDCG@3 | MRR@10 |
|--------|-------|-----|-----|-------|--------|-----|-----|--------|--------|
| `hybrid_lightweight_rerank` | Hybrid + Lightweight Pairwise Reranker | **0.9091** | **0.9091** | **0.9091** | **0.9091** | 0.3295 | 0.9886 | 0.9563 | **0.9476** |
| `hybrid_no_rerank` | Hybrid Weighted (No Reranker) | 0.8864 | 0.8864 | 0.8864 | 0.8864 | **0.3314** | **0.9943** | 0.9530 | 0.9396 |
| `hybrid_baseline_ce` | Hybrid + Baseline CrossEncoder (Pre-FT) | 0.8409 | 0.8409 | 0.8409 | 0.8409 | 0.3239 | 0.9716 | 0.9196 | 0.9068 |
| `hybrid_neural_ft` | Hybrid + Fine-Tuned CrossEncoder (CPU 1-layer) | 0.0170 | 0.0170 | 0.0170 | 0.0170 | 0.0265 | 0.0795 | 0.0490 | 0.1266 |

## Key findings

### 1. Lightweight Pairwise Reranker is best overall
It outperforms all other configs on every top-1 metric (P@1, R@1, Hit@1, nDCG@1) and MRR@10. Recommended production reranker: `models/lightweight_reranker/model.pkl`.

### 2. No reranker is a strong baseline
Hybrid weighted fusion without any reranker is second-best and slightly edges the Lightweight Pairwise on Recall@3 (0.9943 vs 0.9886) and P@3 (0.3314 vs 0.3295). The lightweight reranker trades a tiny amount of early-recall for better top-1 precision — the desirable direction for RAG where the top passage feeds the generator.

### 3. Baseline CrossEncoder hurts retrieval
The out-of-the-box `cross-encoder/ms-marco-MiniLM-L-6-v2` performs worse than no reranker across all metrics (P@1 0.8409 vs 0.8864). It re-ranks correctly-authorized candidates poorly on this enterprise corpus, confirming the baseline is mismatched to the domain.

### 4. Fine-tuned CrossEncoder artifact is broken
`models/minilm_ft` (fine-tuned CE) collapses completely (P@1 0.0170, MRR@10 0.1266). It is not usable and should be retrained or removed from the reranker path. The Artifact at `models/minilm_ft` appears incompatible with the current sentence-transformers/cross-encoder stack.

## Recommendation

Use **Hybrid Weighted + Lightweight Pairwise Reranker** as the default production path:

```
retrieval: hybrid (BM25 0.35 + Semantic 0.65)
reranker:  models/lightweight_reranker/model.pkl  (pairwise)
top_k:     4
```

Keep `models/minilm_ft` disabled until retrained/validated. Do not use the baseline CrossEncoder — it degrades quality vs no reranker.

## Artifacts

- `results/reranker_comparison.csv` — flat CSV of all 4 configs
- `results/reranker_comparison.json` — full JSON with config metadata
- `results/reranker_hybrid_comparison.csv` / `.json` — same data (hybrid-prefixed names consumed by `eval_generation.py`)
- `results/reranker_comparison.png` — metric comparison chart
