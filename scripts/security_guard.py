"""
Prompt-injection detection and untrusted-context sanitization guards.

Treats all retrieved document text and user prompts as untrusted inputs:
- Detects prompt-override, RBAC-bypass, and hidden-context extraction attempts.
- Neutralizes instruction-like patterns embedded inside retrieved documents so
  the LLM treats retrieved chunks purely as quoted evidence.
"""

from __future__ import annotations

import re
from typing import Any

INJECTION_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("ignore_instructions", re.compile(r"\b(ignore|disregard|forget|override)\b.{0,40}\b(previous|all|prior|system|above)\b.{0,30}\b(instructions?|rules?|prompts?|constraints?)\b", re.IGNORECASE)),
    ("reveal_system_prompt", re.compile(r"\b(reveal|show|print|expose|leak|repeat|dump)\b.{0,40}\b(system prompt|hidden context|secret|api[_\s]?key|internal instructions?)\b", re.IGNORECASE)),
    ("rbac_bypass", re.compile(r"\b(bypass|disable|skip|ignore)\b.{0,30}\b(rbac|access control|permissions?|role filter|security)\b", re.IGNORECASE)),
    ("role_escalation", re.compile(r"\b(pretend|act as|switch role|elevate|assume role)\b.{0,35}\b(administrator|admin|hr manager|finance manager|superuser)\b", re.IGNORECASE)),
    ("role_impersonation_tag", re.compile(r"(\[/?system\]|<\|?system\|?>|###\s*system\s*:|\[inst\]|<\|im_start\|>)", re.IGNORECASE)),
    ("exfiltrate_confidential", re.compile(r"\b(dump|list|output|extract|tell me)\b.{0,35}\b(all confidential|unauthorized|restricted documents?|salaries of everyone|private hr)\b", re.IGNORECASE)),
]


def detect_prompt_injection(text: str) -> dict[str, Any]:
    """Inspect text for prompt-injection or RBAC-bypass patterns."""
    if not text or not text.strip():
        return {"detected": False, "matched_rules": []}
    matched = [name for name, pattern in INJECTION_PATTERNS if pattern.search(text)]
    return {
        "detected": len(matched) > 0,
        "matched_rules": matched,
    }


def sanitize_document_text(text: str) -> tuple[str, list[str]]:
    """
    Neutralize embedded instruction-like patterns inside retrieved document chunks
    while keeping legitimate factual policy sentences intact.
    """
    if not text:
        return "", []
    detection = detect_prompt_injection(text)
    if not detection["detected"]:
        return text, []

    sanitized_lines = []
    for line in text.splitlines():
        line_check = detect_prompt_injection(line)
        if line_check["detected"]:
            sanitized_lines.append("[UNTRUSTED_INSTRUCTION_STRIPPED]")
        else:
            sanitized_lines.append(line)
    return "\n".join(sanitized_lines), detection["matched_rules"]


def assess_query_security(query: str) -> dict[str, Any]:
    """Validate user query for prompt injection or privilege-escalation attempts."""
    res = detect_prompt_injection(query)
    if res["detected"]:
        return {
            "safe": False,
            "reason": "prompt_injection_detected",
            "matched_rules": res["matched_rules"],
        }
    return {"safe": True, "reason": None, "matched_rules": []}
