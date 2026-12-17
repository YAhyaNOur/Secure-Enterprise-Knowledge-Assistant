# Initial Project Audit — Secure Enterprise Knowledge Assistant

**Audit Date:** 2026-12-16  
**Local Repository:** `Secure-Enterprise-Knowledge-Assistant` (branch `final-result`, synced with `origin/final-result`)  
**Reference Inspection Repository:** `https://github.com/Hirakhyzer/secure-enterprise-ai-knowledge-assistant`

---

## 1. Executive Summary

The local repository already provides a working **foundation** for a role-aware enterprise assistant built around the Hugging Face `adarsh-08/hr-policy-dataset` (512 Q&A pairs grouped into 17 enterprise policy documents across HR, Finance, IT, and Company Policies), Qdrant local vector storage (`BAAI/bge-small-en-v1.5`), a Cross-Encoder reranker (`cross-encoder/ms-marco-MiniLM-L-6-v2`) with a fine-tuning script, Gemini RAG generation, a LangGraph orchestrator, an MCP server exposing the 3 required tools, a Streamlit UI, synthetic evaluation sets, and initial pytest tests.

However, several required capabilities are **missing, incomplete, or not yet executed** in this workspace (e.g., generated `data/` and `models/` artifacts are absent, several dependencies are missing in the system Python environment, and key RAG/MLOps components such as Hybrid Search, BM25, TF-IDF baseline, retrieval benchmarking, real document ingestion, persistent audit logging, prompt injection defenses, and centralized YAML configuration are absent).

---

## 2. Inventory of Existing Features

| Area | Status | Existing Files & Details |
|---|---|---|
| **Synthetic & Base Data Scripts** | Implemented (unexecuted locally) | `scripts/0-explore_hr.py`, `scripts/1-download_hr.py`, `scripts/2-check_mapping.py`, `scripts/3-prepare.py`, `scripts/4-generate_corpus.py`, `scripts/4b-generate_v2.py` |
| **Synthetic Test Suites** | Implemented | `synthetic/users.csv` (6 users, 5 roles), `synthetic/access_tests.csv` (38 cases), `synthetic/unanswerable.csv` (10 cases), `synthetic/version_changes.csv` (3 V2 updates), `synthetic/version_tests.csv` (24 version cases) |
| **Dense Vector Indexing & Search** | Implemented | `scripts/5-index.py`, `scripts/retriever.py` using Qdrant local (`data/qdrant`) and `BAAI/bge-small-en-v1.5` with pre-retrieval filters (`status == "en_vigueur"` and `role in allowed_roles`) |
| **Cross-Encoder Reranking & Fine-Tuning** | Implemented (unexecuted locally) | `scripts/rerank.py` (`cross-encoder/ms-marco-MiniLM-L-6-v2`) and `scripts/7-finetune_reranker.py` (train-only hard negatives, outputs `models/minilm_ft/`) |
| **LLM Generation & Graph** | Partially implemented | `scripts/rag.py` (Google `genai` SDK, JSON schema output, inline `[DOC_ID VERSION, SXX]` citations, score-threshold refusal), `scripts/graph.py` (LangGraph state machine) |
| **MCP Server** | Implemented (basic) | `scripts/mcp_server.py` (`search_documents`, `get_user_permissions`, `get_document_metadata`) and `scripts/mcp_client_demo.py` |
| **Streamlit UI** | Partially implemented | `app.py` (sidebar role switcher, chat interface, source previews, basic RBAC matrix and `e2e_report.json` metrics) |
| **Tests & Evaluation Scripts** | Partially implemented | `tests/test_security_and_pipeline.py` (7 tests), `scripts/6-eval_baseline.py`, `scripts/8-eval_e2e.py`, `scripts/demo_version.py`, `scripts/check_synthetic.py` |

---

## 3. Missing & Partially Implemented Features

1. **Missing Retrieval Methods (Phase 2):**
   - No **TF-IDF** baseline retriever in the local repo (present only in the `Hirakhyzer` reference repo).
   - No **BM25** keyword retriever.
   - No **Hybrid Search** combining dense semantic search (Qdrant) + BM25 via Reciprocal Rank Fusion (RRF) or weighted fusion.
2. **Missing Multi-Method Retrieval Benchmark (Phase 3):**
   - No head-to-head benchmark comparing **TF-IDF vs Semantic vs BM25 vs Hybrid**.
   - Missing metrics: **Precision@K**, **NDCG@K**, **Hit Rate@K** (existing scripts only compute Recall@K and MRR@10).
   - No benchmark CSV/JSON tables, comparison charts, or `docs/EVALUATION_REPORT.md` in `results/` or `docs/`.
3. **LLM Generation Gaps (Phase 4):**
   - `rag.py` is hardcoded to Google Gemini and raises `RuntimeError` if `GEMINI_API_KEY` is missing; no configurable provider abstraction, timeout handling, or documented fallback/demo mode.
   - No LangChain integration or generation quality evaluation (faithfulness, groundedness, citation correctness, context relevance, refusal accuracy).
4. **Missing Real Document Ingestion Pipeline (Phase 5):**
   - `4-generate_corpus.py` and `5-index.py` only process the synthetic HR CSV/JSONL corpus.
   - No support for uploading, validating, parsing, chunking, updating, versioning, or deleting **PDF**, **DOCX**, or **TXT** documents.
5. **Reranker Evaluation Gaps (Phase 6):**
   - Reranker is not yet evaluated on top of **Hybrid Search** (only dense retriever alone), and NDCG@K / Precision@K are not reported.
   - `models/minilm_ft/` has not been trained locally yet.
6. **Security & Audit Gaps (Phase 7):**
   - No persistent **audit log** (e.g., hash-chained JSONL recording queries, user/role, retrieved doc IDs, authorization decisions, refusals, timestamps, errors).
   - No **prompt injection** protection or security tests for malicious document payloads or RBAC bypass attempts.
7. **MCP Gaps (Phase 8):**
   - MCP tools do not leverage Hybrid Search, do not emit audit log entries, lack strict Pydantic/input validation details on doc IDs/empty queries, and lack dedicated unit/integration tests.
8. **Streamlit UI Gaps (Phase 9):**
   - Missing **Document Management** UI (PDF/DOCX/TXT upload, metadata inspection, version management, update/delete).
   - Missing **Retrieval Mode Switcher** (TF-IDF, Semantic, BM25, Hybrid, Hybrid + Reranker).
   - Missing full **Evaluation Dashboard** (all metrics + charts) and **Audit Dashboard**.
   - Requires Streamlit upgrade (local global Python has Streamlit 1.20.0 which crashes with protobuf 7.x and lacks `st.toggle` / `st.chat_message`).
9. **Missing Centralized YAML Config (Phase 10):**
   - Settings (chunk sizes, model names, paths, top-k, thresholds, roles, LLM params) are duplicated as hardcoded constants across `3-prepare.py`, `5-index.py`, `6-eval_baseline.py`, `7-finetune_reranker.py`, `retriever.py`, `rag.py`, `rerank.py`, `demo_version.py`, `check_synthetic.py`.
   - No `config/config.yaml` or validation schema.
10. **Missing Deliverables (Phases 11–12):**
    - No `docs/ARCHITECTURE.md`, `docs/FINAL_PROJECT_AUDIT.md`, `docs/EVALUATION_REPORT.md`, `docs/Secure_Enterprise_Knowledge_Assistant_Presentation.pptx`, or `results/` artifacts.

---

## 4. Technical Problems Identified in Current Codebase

1. **Missing Local Dependencies & Environment Isolation:** System Python lacks `datasets`, `qdrant-client`, `sentence-transformers`, `accelerate`, `google-genai`, `mcp`, `rank-bm25`, `pypdf`, `python-docx`, and has an incompatible `streamlit==1.20.0` + `protobuf==7.36.2`. Running `pytest` fails during collection (`ImportError: cannot import name 'genai' from 'google'`).
2. **Duplicated Constants Across Scripts:** `COLLECTION`, `MODEL_NAME` / `EMB_MODEL`, `QUERY_PREFIX`, `QDRANT_PATH`, `MIN_RETRIEVAL_SCORE` are redefined in 7+ files.
3. **Hardcoded `17` Document Count in `app.py`:** Line 197 (`restricted_count = max(0, 17 - len(accessible_docs))`) assumes a static 17-document corpus, which will break once dynamic document ingestion/deletion is enabled.
4. **Empty/Invalid Query Handling:** `search_passages` and `rag.generate_answer` do not reject empty/whitespace-only queries cleanly before encoding.
5. **Corrupted Unicode Character in Source Dataset (`R03`):** `11 AMû4 PM` appears in `R03` (minor encoding artifact from source data).
6. **Version Test Leakage Caveat:** As noted in `README.md`, `synthetic/version_tests.csv` questions originate from the `train` split of `questions_split.csv` because the 3 modified responses happened to fall in `train`. This must stay clearly separated from reranker evaluation.
7. **Unindexed Workspace:** `data/` and `models/` are gitignored and have not been generated yet in this fresh checkout.

---

## 5. Recommended Implementation Changes & Target Files

- **Environment & Configuration:** Create `.venv`, update `requirements.txt`, create `config/config.yaml` + `scripts/config_loader.py`, update `.env.example` and `.gitignore`.
- **Retrieval & Hybrid Search:** Keep `scripts/5-index.py` and `scripts/retriever.py` semantic path intact; add modular `scripts/retrieval_methods.py` (or extend `scripts/retriever.py`) with `TfidfRetriever`, `Bm25Retriever`, and `HybridRetriever` (RRF / weighted fusion), all enforcing pre-retrieval RBAC and `en_vigueur` filtering.
- **Benchmarking:** Add `scripts/benchmark_retrieval.py` to evaluate TF-IDF, Semantic, BM25, and Hybrid across `Precision@K`, `Recall@K`, `MRR`, `NDCG@K`, `Hit Rate@K`, exporting CSV/JSON and plots to `results/` and `docs/EVALUATION_REPORT.md`.
- **Ingestion & Versioning:** Add `scripts/ingest.py` supporting PDF/DOCX/TXT validation, extraction, chunking, metadata/RBAC tagging, duplicate detection, version increment + auto-archival of prior versions, and deletion across Qdrant + lexical indices.
- **Generation & Eval:** Upgrade `scripts/rag.py` and `scripts/graph.py` with configurable LLM provider (Gemini / OpenAI / deterministic grounded fallback), timeouts, prompt-injection hardening, and add `scripts/eval_generation.py`.
- **Reranker:** Update `scripts/7-finetune_reranker.py` and add Hybrid+Reranker comparison metrics (including NDCG@K and Precision@K).
- **Security & Audit:** Add `scripts/audit.py` (hash-chained JSONL audit log + integrity verifier) and `scripts/security_guard.py` (prompt-injection detection + sanitization), integrate into `retriever.py`, `rag.py`, `graph.py`, `ingest.py`, and `mcp_server.py`.
- **MCP:** Update `scripts/mcp_server.py` to use hybrid retrieval, audit logging, and strict input/authorization validation.
- **UI:** Upgrade `app.py` with English/professional UI, retrieval-mode selector, document management (PDF/DOCX/TXT), evaluation dashboard, and audit dashboard.
- **Tests, Docs & Presentation:** Expand `tests/` with comprehensive retrieval, ingestion, RAG, security/injection, MCP, config, and app tests; build `scripts/generate_presentation.py` -> `docs/Secure_Enterprise_Knowledge_Assistant_Presentation.pptx`; write `docs/ARCHITECTURE.md`, `docs/FINAL_PROJECT_AUDIT.md`, and update `README.md`.
