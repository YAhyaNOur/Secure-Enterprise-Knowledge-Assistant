"""
Enterprise Document Ingestion & Version Management Pipeline.

Supported formats: PDF (.pdf), Word (.docx), Plain Text (.txt), Markdown (.md).

Pipeline:
    File Validation -> Text Extraction (with page numbers) -> Metadata Enrichment
    -> Chunking -> Duplicate Detection -> Version Management (archive old versions)
    -> Embedding Generation -> Qdrant Upsert -> Lexical Index Cache Invalidation.
"""

from __future__ import annotations

import hashlib
import json
import re
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
from docx import Document as DocxDocument
from pypdf import PdfReader
from qdrant_client import models

from audit import log_audit_event
from config_loader import ROOT, get_path, load_config
from retrieval_methods import invalidate_lexical_caches
from retriever import get_embedding_model, get_qdrant_client


def _point_id(passage_id: str) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_URL, passage_id))


def _sha256_short(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def _content_sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def validate_upload(filename: str, file_bytes: bytes) -> tuple[bool, str | None]:
    """Validate file extension, non-empty content, and configured max size."""
    cfg = load_config()["ingestion"]
    supported = [ext.lower() for ext in cfg["supported_formats"]]
    ext = Path(filename).suffix.lower()
    if ext not in supported:
        return False, f"Unsupported file format {ext!r}. Allowed: {', '.join(supported)}"
    if not file_bytes or len(file_bytes) == 0:
        return False, "Uploaded file is empty."
    max_bytes = int(cfg.get("max_file_size_mb", 25)) * 1024 * 1024
    if len(file_bytes) > max_bytes:
        return False, f"File exceeds maximum size of {cfg.get('max_file_size_mb', 25)} MB."
    return True, None


def extract_pages_from_file(file_path: Path) -> list[dict[str, Any]]:
    """Extract text page-by-page (or section-by-section) preserving page numbers."""
    ext = file_path.suffix.lower()
    pages: list[dict[str, Any]] = []

    if ext == ".pdf":
        reader = PdfReader(str(file_path))
        for page_idx, page in enumerate(reader.pages, start=1):
            txt = (page.extract_text() or "").strip()
            if txt:
                pages.append({"page_number": page_idx, "text": txt})
    elif ext == ".docx":
        doc = DocxDocument(str(file_path))
        paragraphs = [p.text.strip() for p in doc.paragraphs if p.text and p.text.strip()]
        for table in doc.tables:
            for row in table.rows:
                row_txt = " | ".join(cell.text.strip() for cell in row.cells if cell.text.strip())
                if row_txt:
                    paragraphs.append(row_txt)
        joined = "\n\n".join(paragraphs).strip()
        if joined:
            pages.append({"page_number": 1, "text": joined})
    elif ext in (".txt", ".md"):
        try:
            raw = file_path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            raw = file_path.read_text(encoding="latin-1")
        # Strip optional YAML frontmatter if re-ingesting markdown
        cleaned = re.sub(r"^---\s*\n.*?\n---\s*\n", "", raw, flags=re.DOTALL).strip()
        if cleaned:
            pages.append({"page_number": 1, "text": cleaned})
    else:
        raise ValueError(f"Unsupported extension: {ext}")

    return pages


def chunk_pages(
    pages: list[dict[str, Any]],
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
    min_chunk_chars: int | None = None,
) -> list[dict[str, Any]]:
    """Split extracted pages into overlapping chunks while preserving page numbers."""
    cfg = load_config()["ingestion"]
    c_size = int(chunk_size or cfg.get("chunk_size", 700))
    c_overlap = int(chunk_overlap if chunk_overlap is not None else cfg.get("chunk_overlap", 120))
    min_chars = int(min_chunk_chars or cfg.get("min_chunk_chars", 40))

    chunks: list[dict[str, Any]] = []
    for page in pages:
        text = re.sub(r"\s+", " ", page["text"]).strip()
        if not text:
            continue
        if len(text) <= c_size:
            if len(text) >= min_chars or not chunks:
                chunks.append({"page_number": page["page_number"], "text": text})
            continue

        start = 0
        step = max(1, c_size - c_overlap)
        while start < len(text):
            end = min(len(text), start + c_size)
            # Prefer breaking at sentence or word boundary when not at end
            if end < len(text):
                boundary = max(text.rfind(". ", start + c_size // 2, end), text.rfind(" ", start + c_size // 2, end))
                if boundary > start:
                    end = boundary + 1
            snippet = text[start:end].strip()
            if len(snippet) >= min_chars or not chunks:
                chunks.append({"page_number": page["page_number"], "text": snippet})
            if end >= len(text):
                break
            start = max(start + 1, end - c_overlap)
    return chunks


def _next_version(current_version: str | None) -> str:
    if not current_version:
        return "V1"
    m = re.match(r"^[Vv](\d+)$", str(current_version).strip())
    if m:
        return f"V{int(m.group(1)) + 1}"
    return "V2"


def _ensure_collection(client, dim: int) -> None:
    cfg = load_config()
    collection = cfg["vector_db"]["collection_name"]
    if not client.collection_exists(collection):
        client.create_collection(
            collection,
            vectors_config=models.VectorParams(size=dim, distance=models.Distance.COSINE),
        )


def _load_all_passages_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    out = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                out.append(json.loads(line))
    return out


def _save_all_passages_jsonl(path: Path, passages: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for p in passages:
            handle.write(json.dumps(p, ensure_ascii=False) + "\n")


def ingest_document(
    filename: str,
    file_bytes: bytes,
    doc_id: str,
    title: str,
    department: str,
    confidentiality: str,
    allowed_roles: list[str],
    doc_type: str = "policy",
    user_id: str = "u_adm_01",
    user_role: str = "Administrator",
    allow_version_update: bool = True,
) -> dict[str, Any]:
    """
    Ingest a PDF, DOCX, TXT, or MD document into the enterprise corpus and Qdrant.
    Handles duplicate detection, version incrementing, and archival of old versions.
    """
    ok, err = validate_upload(filename, file_bytes)
    if not ok:
        log_audit_event("ingestion", user_id, user_role, authorization_decision="denied", refusal_event=True, error=err, metadata={"doc_id": doc_id, "filename": filename})
        return {"success": False, "error": err}

    cfg = load_config()
    processed_dir = get_path("processed_dir", cfg)
    uploads_dir = get_path("uploads_dir", cfg)
    processed_dir.mkdir(parents=True, exist_ok=True)
    uploads_dir.mkdir(parents=True, exist_ok=True)

    doc_id = doc_id.strip().upper()
    content_hash = _content_sha256(file_bytes)
    now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    today_str = datetime.now(timezone.utc).strftime("%Y-%m-%d")

    meta_path = processed_dir / "metadata.csv"
    passages_path = processed_dir / "passages.jsonl"

    if meta_path.exists():
        meta_df = pd.read_csv(meta_path)
    else:
        meta_df = pd.DataFrame(columns=[
            "doc_id", "title", "department", "type", "version", "date_creation",
            "date_maj", "statut", "confidentialite", "roles_autorises", "chemin_fichier",
            "n_sections", "filename", "content_hash", "upload_timestamp",
        ])

    for col in ("filename", "content_hash", "upload_timestamp"):
        if col not in meta_df.columns:
            meta_df[col] = ""

    # Duplicate content detection across active documents
    if "content_hash" in meta_df.columns:
        dup = meta_df[meta_df["content_hash"].astype(str) == content_hash]
        if not dup.empty:
            dup_id = str(dup.iloc[0]["doc_id"])
            msg = f"Duplicate document detected: identical content already indexed under {dup_id}."
            log_audit_event("ingestion", user_id, user_role, retrieved_doc_ids=[dup_id], authorization_decision="denied", refusal_event=True, refusal_reason="duplicate_document", metadata={"doc_id": doc_id, "filename": filename})
            return {"success": False, "duplicate": True, "existing_doc_id": dup_id, "error": msg}

    existing_doc = meta_df[meta_df["doc_id"] == doc_id]
    if not existing_doc.empty and not allow_version_update:
        return {"success": False, "error": f"Document {doc_id} already exists and version update is disabled."}

    new_version = _next_version(existing_doc.iloc[0]["version"]) if not existing_doc.empty else "V1"
    created_date = str(existing_doc.iloc[0]["date_creation"]) if not existing_doc.empty else today_str

    # Persist uploaded raw file safely
    safe_name = f"{doc_id}_{new_version}_{Path(filename).name}"
    saved_path = uploads_dir / safe_name
    saved_path.write_bytes(file_bytes)

    try:
        pages = extract_pages_from_file(saved_path)
    except Exception as exc:
        return {"success": False, "error": f"Text extraction failed: {exc}"}

    chunks = chunk_pages(pages)
    if not chunks:
        return {"success": False, "error": "No extractable text found in the uploaded document."}

    all_passages = _load_all_passages_jsonl(passages_path)
    archived_status = cfg["ingestion"].get("archived_status", "archive")
    active_status = cfg["ingestion"].get("default_status", "en_vigueur")

    # Archive previous passages for this doc_id so obsolete versions are never returned
    archived_points: list[dict[str, Any]] = []
    for p in all_passages:
        if p["doc_id"] == doc_id and p.get("status") == active_status:
            p["status"] = archived_status
            archived_points.append(p)

    new_passages: list[dict[str, Any]] = []
    for idx, ch in enumerate(chunks, start=1):
        pid = f"{doc_id}-{new_version}-S{idx:02d}"
        sec_title = f"Page {ch['page_number']} - Part {idx}"
        passage_obj = {
            "passage_id": pid,
            "chunk_id": pid,
            "doc_id": doc_id,
            "doc_title": title,
            "filename": Path(filename).name,
            "version": new_version,
            "section": idx,
            "section_title": sec_title,
            "page_number": int(ch["page_number"]),
            "response_id": pid,
            "department": department,
            "doc_type": doc_type,
            "confidentiality": confidentiality,
            "allowed_roles": list(allowed_roles),
            "status": active_status,
            "upload_timestamp": now_iso,
            "text": ch["text"],
        }
        new_passages.append(passage_obj)

    all_passages.extend(new_passages)
    _save_all_passages_jsonl(passages_path, all_passages)

    # Update metadata.csv
    new_meta_row = {
        "doc_id": doc_id,
        "title": title,
        "department": department,
        "type": doc_type,
        "version": new_version,
        "date_creation": created_date,
        "date_maj": today_str,
        "statut": active_status,
        "confidentialite": confidentiality,
        "roles_autorises": ";".join(allowed_roles),
        "chemin_fichier": saved_path.relative_to(ROOT).as_posix() if saved_path.is_relative_to(ROOT) else saved_path.as_posix(),
        "n_sections": len(new_passages),
        "filename": Path(filename).name,
        "content_hash": content_hash,
        "upload_timestamp": now_iso,
    }
    meta_df = meta_df[meta_df["doc_id"] != doc_id]
    meta_df = pd.concat([meta_df, pd.DataFrame([new_meta_row])], ignore_index=True).sort_values("doc_id")
    meta_df.to_csv(meta_path, index=False)

    # Index new chunks & update archived status in Qdrant
    qdrant = get_qdrant_client()
    emb_model = get_embedding_model()
    _ensure_collection(qdrant, emb_model.get_embedding_dimension())
    collection = cfg["vector_db"]["collection_name"]

    to_upsert = archived_points + new_passages
    embed_texts = [f"{title} - {p['section_title']}\n{p['text']}" for p in to_upsert]
    vectors = emb_model.encode(embed_texts, normalize_embeddings=True, show_progress_bar=False)

    points = []
    for p, vec in zip(to_upsert, vectors):
        t_hash = _sha256_short(f"{p['text']}|{p['status']}|{p['version']}")
        payload = {
            "passage_id": p["passage_id"],
            "chunk_id": p.get("chunk_id", p["passage_id"]),
            "doc_id": p["doc_id"],
            "doc_title": p.get("doc_title", title),
            "filename": p.get("filename", Path(filename).name),
            "version": p["version"],
            "section": int(p["section"]),
            "section_title": p["section_title"],
            "page_number": int(p.get("page_number", 1)),
            "response_id": p["response_id"],
            "department": p["department"],
            "doc_type": p.get("doc_type", doc_type),
            "confidentiality": p["confidentiality"],
            "allowed_roles": p["allowed_roles"],
            "status": p["status"],
            "upload_timestamp": p.get("upload_timestamp", now_iso),
            "text": p["text"],
            "text_hash": t_hash,
        }
        points.append(models.PointStruct(id=_point_id(p["passage_id"]), vector=vec.tolist(), payload=payload))

    qdrant.upsert(collection, points=points)
    invalidate_lexical_caches()

    event_name = "version_update" if archived_points else "ingestion"
    log_audit_event(
        event_type=event_name,
        user_id=user_id,
        user_role=user_role,
        retrieved_doc_ids=[doc_id],
        authorization_decision="allowed",
        metadata={
            "doc_id": doc_id,
            "version": new_version,
            "chunks_indexed": len(new_passages),
            "archived_chunks": len(archived_points),
            "filename": Path(filename).name,
        },
    )

    return {
        "success": True,
        "doc_id": doc_id,
        "version": new_version,
        "chunks_indexed": len(new_passages),
        "archived_chunks": len(archived_points),
        "filename": Path(filename).name,
    }


def delete_document(
    doc_id: str,
    user_id: str = "u_adm_01",
    user_role: str = "Administrator",
) -> dict[str, Any]:
    """Delete a document and all of its versions from Qdrant, passages.jsonl, and metadata.csv."""
    cfg = load_config()
    processed_dir = get_path("processed_dir", cfg)
    meta_path = processed_dir / "metadata.csv"
    passages_path = processed_dir / "passages.jsonl"

    if user_role not in ("Administrator", "HR Manager"):
        log_audit_event("deletion", user_id, user_role, retrieved_doc_ids=[doc_id], authorization_decision="denied", refusal_event=True, refusal_reason="insufficient_role_for_delete")
        return {"success": False, "error": f"Role {user_role!r} is not authorized to delete documents."}

    doc_id = doc_id.strip().upper()
    if not meta_path.exists():
        return {"success": False, "error": "metadata.csv not found."}

    meta_df = pd.read_csv(meta_path)
    if doc_id not in set(meta_df["doc_id"]):
        return {"success": False, "error": f"Document {doc_id} not found."}

    all_passages = _load_all_passages_jsonl(passages_path)
    to_remove = [p for p in all_passages if p["doc_id"] == doc_id]
    remaining = [p for p in all_passages if p["doc_id"] != doc_id]
    _save_all_passages_jsonl(passages_path, remaining)

    meta_df = meta_df[meta_df["doc_id"] != doc_id]
    meta_df.to_csv(meta_path, index=False)

    qdrant = get_qdrant_client()
    collection = cfg["vector_db"]["collection_name"]
    if qdrant.collection_exists(collection) and to_remove:
        point_ids = [_point_id(p["passage_id"]) for p in to_remove]
        qdrant.delete(collection_name=collection, points_selector=models.PointIdsList(points=point_ids))

    invalidate_lexical_caches()
    log_audit_event(
        event_type="deletion",
        user_id=user_id,
        user_role=user_role,
        retrieved_doc_ids=[doc_id],
        authorization_decision="allowed",
        metadata={"deleted_chunks": len(to_remove)},
    )
    return {"success": True, "doc_id": doc_id, "deleted_chunks": len(to_remove)}
