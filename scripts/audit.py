"""
Hash-chained JSONL audit logging for Secure Enterprise Knowledge Assistant.

Records user_id, user_role, query, retrieved_doc_ids, authorization decisions,
refusal events, security alerts, timestamps, and system errors without storing
confidential document text.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from config_loader import get_path, load_config


def _canonical_hash(record: dict[str, Any]) -> str:
    payload = json.dumps(record, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def get_default_audit_path() -> Path:
    return get_path("audit_log_path")


def log_audit_event(
    event_type: str,
    user_id: str | None,
    user_role: str | None,
    query: str | None = None,
    retrieved_doc_ids: list[str] | None = None,
    authorization_decision: str = "allowed",
    refusal_event: bool = False,
    refusal_reason: str | None = None,
    injection_detected: bool = False,
    retrieval_mode: str | None = None,
    error: str | None = None,
    metadata: dict[str, Any] | None = None,
    audit_path: str | Path | None = None,
) -> dict[str, Any] | None:
    """Append a tamper-evident hash-chained audit record to JSONL."""
    cfg = load_config()
    if not cfg["logging"].get("audit_enabled", True):
        return None

    dest = Path(audit_path) if audit_path else get_default_audit_path()
    dest.parent.mkdir(parents=True, exist_ok=True)

    previous_hash = None
    if cfg["logging"].get("hash_chain", True) and dest.exists():
        lines = [line for line in dest.read_text(encoding="utf-8").splitlines() if line.strip()]
        if lines:
            try:
                previous_hash = json.loads(lines[-1]).get("record_hash")
            except json.JSONDecodeError:
                previous_hash = None

    safe_query = (query or "")[:400] if query else None
    record: dict[str, Any] = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "event_type": event_type,
        "user_id": user_id,
        "user_role": user_role,
        "query": safe_query,
        "retrieval_mode": retrieval_mode,
        "retrieved_doc_ids": list(dict.fromkeys(retrieved_doc_ids or [])),
        "authorization_decision": authorization_decision,
        "refusal_event": bool(refusal_event),
        "refusal_reason": refusal_reason,
        "injection_detected": bool(injection_detected),
        "error": error,
        "metadata": metadata or {},
        "previous_hash": previous_hash,
    }
    if cfg["logging"].get("hash_chain", True):
        record["record_hash"] = _canonical_hash(record)

    with dest.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, sort_keys=True, ensure_ascii=False, default=str) + "\n")

    return record


def read_audit_records(audit_path: str | Path | None = None, limit: int = 200) -> list[dict[str, Any]]:
    """Read the most recent audit records (newest first)."""
    dest = Path(audit_path) if audit_path else get_default_audit_path()
    if not dest.exists():
        return []
    records = []
    for line in dest.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return list(reversed(records[-limit:]))


def verify_audit_log(audit_path: str | Path | None = None) -> dict[str, Any]:
    """Verify hash-chain continuity across the entire audit log."""
    dest = Path(audit_path) if audit_path else get_default_audit_path()
    if not dest.exists():
        return {"valid": True, "records": 0, "final_hash": None, "reason": "log_not_created_yet"}

    previous_hash = None
    count = 0
    for line_number, line in enumerate(dest.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            return {"valid": False, "line": line_number, "reason": "invalid_json", "records": count}
        stored_hash = record.pop("record_hash", None)
        if record.get("previous_hash") != previous_hash:
            return {"valid": False, "line": line_number, "reason": "previous_hash_mismatch", "records": count}
        if stored_hash != _canonical_hash(record):
            return {"valid": False, "line": line_number, "reason": "record_hash_mismatch", "records": count}
        previous_hash = stored_hash
        count += 1

    return {"valid": True, "records": count, "final_hash": previous_hash}
