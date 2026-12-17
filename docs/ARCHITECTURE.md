# Architecture — Secure Enterprise Knowledge Assistant

## 1. System Overview

The **Secure Enterprise Knowledge Assistant** is a role-aware enterprise Retrieval-Augmented Generation (RAG) platform designed for **NovaTech Solutions** (synthetic enterprise corpus). It enforces **pre-retrieval Role-Based Access Control (RBAC)** and **active document versioning (`en_vigueur`)** across hybrid retrieval, cross-encoder reranking, grounded LLM generation, MCP tool interfaces, tamper-evident audit logging, and a multi-tab Streamlit UI.

---

## 2. End-to-End Architecture

```mermaid
flowchart TB
    U[Employee / User] --> UI[Streamlit Web App / MCP Client]
    UI --> AUTH[Server-Side Identity & Role Resolution<br/>synthetic/users.csv]
    AUTH --> GUARD[Prompt-Injection & Query Guard<br/>scripts/security_guard.py]
    GUARD --> RET[Pre-Retrieval RBAC + Status Filter<br/>allowed_roles & status == en_vigueur]

    subgraph Hybrid Retrieval Engine
        RET --> SEM[Dense Semantic Search<br/>BAAI/bge-small-en-v1.5 + Qdrant]
        RET --> BM25[BM25 Keyword Search<br/>rank-bm25]
        RET --> TFIDF[TF-IDF Baseline<br/>scikit-learn]
        SEM --> FUSE[Hybrid Fusion<br/>Weighted / RRF]
        BM25 --> FUSE
    end

    FUSE --> RERANK[Reranker<br/>Lightweight Pairwise (production) / Cross-Encoder (optionnel)]
    RERANK --> GATE{Sufficient Authorized<br/>Evidence?}
    GATE -- No --> REFUSE[Safe Refusal + Explanation]
    GATE -- Yes --> SAN[Untrusted Context Sanitizer]
    SAN --> LLM[Grounded Generation<br/>Gemini / OpenAI / Demo Fallback]
    LLM --> CITE[Answer + Inline Citations<br/>DOC_ID VERSION, SXX]
    REFUSE --> AUDIT[Hash-Chained JSONL Audit Log<br/>data/audit/audit_log.jsonl]
    CITE --> AUDIT
```

---

## 3. Core Architectural Layers

| Layer | Module(s) | Key Responsibilities |
|---|---|---|
| **Configuration** | `config/config.yaml`, `scripts/config_loader.py` | Centralized YAML configuration with schema and bounds validation for ingestion, embeddings, Qdrant, retrieval, reranker, LLM, security, evaluation, and logging. |
| **Document Ingestion & Versioning** | `scripts/ingest.py`, `scripts/4-generate_corpus.py`, `scripts/4b-generate_v2.py` | Supports PDF, DOCX, TXT, and MD extraction with page numbers, overlapping chunking, SHA-256 duplicate detection, automatic version incrementing (`V1 -> V2`), and archival of obsolete versions (`archive`). |
| **Hybrid Retrieval & Baseline** | `scripts/retrieval_methods.py`, `scripts/retriever.py`, `scripts/5-index.py` | Implements TF-IDF (baseline), BM25 (`BM25Okapi`), Semantic dense search (Qdrant + `BAAI/bge-small-en-v1.5`), and Hybrid Fusion (`weighted` 0.65/0.35 and `rrf`). Enforces RBAC and active status **before** ranking. |
| **Cross-Encoder Reranking** | `scripts/rerank.py`, `scripts/7-finetune_reranker.py`, `scripts/benchmark_reranker_hybrid.py` | Re-ordonne les passages pré-autorisés. Production : reranker pairwise léger (`models/lightweight_reranker/model.pkl`, meilleur P@1 0.9091 / MRR@10 0.9476 sur 176 requêtes). CrossEncoder de base (`cross-encoder/ms-marco-MiniLM-L-6-v2`) dégrade la qualité vs aucun reranker ; l'artefact affiné (`models/minilm_ft`) est inutilisable en l'état et doit être réentraîné. |
| **Grounded Generation & Orchestration** | `scripts/rag.py`, `scripts/graph.py` | LangGraph workflow (`resolve_user -> security_check -> retrieve -> rerank -> generate/refuse -> audit`). Configurable Gemini / OpenAI / deterministic extractive demo fallback with timeouts, inline citations, and safe refusals. |
| **Security & Audit** | `scripts/security_guard.py`, `scripts/audit.py` | Pre-retrieval RBAC across 5 roles, prompt-injection detection on queries and retrieved chunks, metadata protection, and SHA-256 hash-chained JSONL audit logs (`verify_audit_log`). |
| **MCP Server** | `scripts/mcp_server.py`, `scripts/mcp_client_demo.py` | Exposes `search_documents`, `get_user_permissions`, and `get_document_metadata` over Model Context Protocol with server-side role resolution and audit logging. |
| **Evaluation Suite** | `scripts/benchmark_retrieval.py`, `scripts/benchmark_reranker_hybrid.py`, `scripts/eval_generation.py`, `scripts/generation_metrics.py` | Evaluates Retrieval (`Precision@K`, `Recall@K`, `MRR`, `NDCG@K`, `Hit Rate@K`), Generation (`Faithfulness`, `Answer Relevance`, `Answer Correctness`, `Citation Precision`), Refusal (`Correct Refusal Rate`, `False Refusal Rate`), and Security (`0` leaks). |
| **User Interface** | `app.py` | Multi-tab Streamlit interface: Chat Assistant, Document Management (PDF/DOCX/TXT), Evaluation Dashboard, and Tamper-Evident Audit Dashboard. |

---

## 4. Security Invariants

1. **Zero-Leak Pre-Retrieval Filtering:** Both Qdrant (`FieldCondition` on `status` and `allowed_roles`) and lexical indices (`TfidfPassageRetriever`, `Bm25PassageRetriever`) filter out unauthorized and archived passages **before** similarity scoring or reranking.
2. **Server-Side Identity Resolution:** `user_id` is resolved exclusively server-side against `synthetic/users.csv`; roles are never trusted from client parameters or LLM outputs.
3. **Untrusted Data Isolation:** Retrieved passages are sanitized against embedded prompt-injection patterns before entering prompt construction.
4. **Metadata Protection:** `get_document_metadata` withholds document titles, versions, and details whenever the caller's role is unauthorized.
5. **Tamper-Evident Audit Trail:** Each audit event records `previous_hash` and `record_hash` without storing confidential document body text.
