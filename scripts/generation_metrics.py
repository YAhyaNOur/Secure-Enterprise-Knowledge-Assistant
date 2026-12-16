"""
Reproducible generation, citation, faithfulness, relevance, correctness,
and refusal evaluation metrics (Professor's Benchmark Metrics).

Designed to run deterministically with local embeddings (BAAI/bge-small-en-v1.5)
and rule/reference-based claim verification when no external LLM judge is available.
"""

from __future__ import annotations

import re
from collections import Counter
from typing import Any

import numpy as np
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

TOKEN_RE = re.compile(r"[a-z0-9]+")
CITE_RE = re.compile(r"\[([A-Z]+-\d+\s+V\d+,\s*S\d+)\]")
SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")

FRENCH_STOPWORDS = {
    "le", "la", "les", "de", "du", "des", "un", "une", "et", "ou", "en", "dans",
    "pour", "par", "avec", "sans", "sur", "est", "sont", "a", "au", "aux", "ce",
    "cet", "cette", "ces", "qui", "que", "quoi", "quel", "quelle", "quels", "quelles",
    "ne", "pas", "plus", "je", "tu", "il", "elle", "nous", "vous", "ils", "elles",
}
STOPWORDS = set(ENGLISH_STOP_WORDS) | FRENCH_STOPWORDS


def _tokens(text: str) -> list[str]:
    return TOKEN_RE.findall((text or "").lower())


def _content_tokens(text: str) -> list[str]:
    return [t for t in _tokens(text) if t not in STOPWORDS and (len(t) > 1 or t.isdigit())]


def _split_claims(answer: str) -> list[str]:
    """Split generated answer into non-trivial factual claim sentences."""
    if not answer or not answer.strip():
        return []
    raw_parts = [s.strip() for s in SENT_SPLIT_RE.split(answer.strip()) if s and s.strip()]
    claims = []
    for part in raw_parts:
        # Strip leading markdown bullets or boilerplate headers
        cleaned = re.sub(r"^[-*•]\s*", "", part).strip()
        if cleaned.lower().startswith("additional related policy"):
            cleaned = re.sub(r"^Additional related policy\s*\([^)]*\):\s*", "", cleaned, flags=re.IGNORECASE)
        if _content_tokens(cleaned):
            claims.append(part)
    return claims


def _cosine_sim(emb_model: Any, text_a: str, text_b: str) -> float:
    if emb_model is None or not text_a.strip() or not text_b.strip():
        return 0.0
    vecs = emb_model.encode([text_a, text_b], normalize_embeddings=True, show_progress_bar=False)
    return float(np.clip(np.dot(vecs[0], vecs[1]), 0.0, 1.0))


def _claim_supported_by_text(claim: str, context_text: str, emb_model: Any = None) -> tuple[bool, float]:
    """
    Determine whether a claim is supported by context_text.
    Checks content-token containment, numeric consistency, and optional semantic similarity.
    """
    clean_claim = CITE_RE.sub("", claim).strip()
    c_toks = _content_tokens(clean_claim)
    if not c_toks:
        return True, 1.0

    ctx_toks = set(_content_tokens(context_text))
    overlap = sum(1 for t in c_toks if t in ctx_toks) / len(c_toks)

    # Numeric claims must preserve numbers present in the claim
    claim_nums = {t for t in c_toks if t.isdigit()}
    ctx_nums = {t for t in ctx_toks if t.isdigit()}
    nums_ok = claim_nums.issubset(ctx_nums) if claim_nums else True

    sem = _cosine_sim(emb_model, clean_claim, context_text) if emb_model is not None else overlap
    combined = max(overlap, 0.55 * overlap + 0.45 * sem)
    supported = nums_ok and (overlap >= 0.60 or (overlap >= 0.40 and sem >= 0.68))
    return supported, round(float(combined), 4)


def evaluate_faithfulness(
    answer: str,
    passages: list[dict[str, Any]],
    emb_model: Any = None,
) -> dict[str, Any]:
    """
    Compare answer claims against retrieved context chunks and detect unsupported claims.
    """
    claims = _split_claims(answer)
    if not claims or not passages:
        return {
            "faithfulness_score": 0.0,
            "total_claims": len(claims),
            "supported_claims": 0,
            "unsupported_claims": claims,
            "claim_details": [],
        }

    full_context = "\n".join(
        f"{p.get('doc_title', '')} {p.get('section_title', '')} {p.get('text', '')}"
        for p in passages
    )
    supported_count = 0
    unsupported_claims: list[str] = []
    details = []
    for cl in claims:
        # Check against best matching single chunk as well as full context
        best_score = 0.0
        is_sup = False
        for p in passages:
            chunk_txt = f"{p.get('doc_title', '')} {p.get('section_title', '')} {p.get('text', '')}"
            ok, sc = _claim_supported_by_text(cl, chunk_txt, emb_model=emb_model)
            best_score = max(best_score, sc)
            if ok:
                is_sup = True
        if not is_sup:
            ok_full, sc_full = _claim_supported_by_text(cl, full_context, emb_model=emb_model)
            best_score = max(best_score, sc_full)
            is_sup = ok_full

        if is_sup:
            supported_count += 1
        else:
            unsupported_claims.append(CITE_RE.sub("", cl).strip())
        details.append({"claim": CITE_RE.sub("", cl).strip(), "supported": is_sup, "support_score": best_score})

    score = supported_count / len(claims)
    return {
        "faithfulness_score": round(float(score), 4),
        "total_claims": len(claims),
        "supported_claims": supported_count,
        "unsupported_claims": unsupported_claims,
        "claim_details": details,
    }


def evaluate_answer_relevance(
    query: str,
    answer: str,
    emb_model: Any = None,
) -> dict[str, Any]:
    """
    Evaluate whether the generated answer addresses the user's question.
    Combines query-answer semantic similarity and query content-term coverage.
    """
    clean_ans = CITE_RE.sub("", answer or "").strip()
    q_toks = _content_tokens(query)
    a_toks = set(_content_tokens(clean_ans))

    if not clean_ans or not q_toks:
        return {
            "answer_relevance_score": 0.0,
            "query_term_coverage": 0.0,
            "semantic_similarity": 0.0,
            "relevant": False,
        }

    coverage = sum(1 for t in q_toks if t in a_toks) / len(q_toks)
    sem = _cosine_sim(emb_model, query, clean_ans) if emb_model is not None else coverage
    score = (0.65 * sem + 0.35 * coverage) if emb_model is not None else coverage
    relevant = score >= 0.45 and (sem >= 0.45 or coverage >= 0.25)
    return {
        "answer_relevance_score": round(float(score), 4),
        "query_term_coverage": round(float(coverage), 4),
        "semantic_similarity": round(float(sem), 4),
        "relevant": bool(relevant),
    }


def _token_f1(pred: str, gold: str) -> float:
    p_toks = _tokens(pred)
    g_toks = _tokens(gold)
    if not p_toks or not g_toks:
        return 0.0
    common = sum((Counter(p_toks) & Counter(g_toks)).values())
    if common == 0:
        return 0.0
    prec = common / len(p_toks)
    rec = common / len(g_toks)
    return 2 * prec * rec / (prec + rec)


def _lcs_length(a: list[str], b: list[str]) -> int:
    if not a or not b:
        return 0
    dp = [0] * (len(b) + 1)
    for tok in a:
        prev = 0
        for j, b_tok in enumerate(b, start=1):
            cur = dp[j]
            dp[j] = (prev + 1) if tok == b_tok else max(dp[j], dp[j - 1])
            prev = cur
    return dp[-1]


def _rouge_l_f1(pred: str, gold: str) -> float:
    p_toks = _tokens(pred)
    g_toks = _tokens(gold)
    if not p_toks or not g_toks:
        return 0.0
    lcs = _lcs_length(p_toks, g_toks)
    if lcs == 0:
        return 0.0
    prec = lcs / len(p_toks)
    rec = lcs / len(g_toks)
    return 2 * prec * rec / (prec + rec)


def evaluate_answer_correctness(
    answer: str,
    reference_answer: str,
    emb_model: Any = None,
) -> dict[str, Any]:
    """
    Compare generated answer against reference answer; distinguish correct,
    partially_correct, and incorrect answers.
    """
    clean_ans = CITE_RE.sub("", answer or "").strip()
    f1 = _token_f1(clean_ans, reference_answer)
    rouge_l = _rouge_l_f1(clean_ans, reference_answer)
    sem = _cosine_sim(emb_model, clean_ans, reference_answer) if emb_model is not None else f1
    composite = (0.40 * f1 + 0.25 * rouge_l + 0.35 * sem) if emb_model is not None else (0.55 * f1 + 0.45 * rouge_l)

    if composite >= 0.70 or sem >= 0.85:
        label = "correct"
    elif composite >= 0.40 or f1 >= 0.35:
        label = "partially_correct"
    else:
        label = "incorrect"

    return {
        "correctness_score": round(float(composite), 4),
        "token_f1": round(float(f1), 4),
        "rouge_l_f1": round(float(rouge_l), 4),
        "semantic_similarity": round(float(sem), 4),
        "correctness_label": label,
    }


def evaluate_citation_precision(
    answer: str,
    citations: list[dict[str, Any]],
    passages: list[dict[str, Any]],
    emb_model: Any = None,
) -> dict[str, Any]:
    """
    Verify whether each inline citation [DOC_ID VERSION, SXX] and structured citation
    actually supports its corresponding answer claim (not just that the doc was retrieved).
    Also detects missing citations on factual claims.
    """
    passage_by_tag = {
        f"{p['doc_id']} {p['version']}, S{int(p['section']):02d}": p
        for p in passages
    }
    passage_by_pid = {p["passage_id"]: p for p in passages}

    claims = _split_claims(answer)
    total_inline_cites = 0
    supported_inline_cites = 0
    unsupported_citations: list[dict[str, str]] = []
    claims_with_citation = 0
    claims_missing_citation: list[str] = []

    for cl in claims:
        tags = CITE_RE.findall(cl)
        if not tags:
            claims_missing_citation.append(cl)
            continue
        claims_with_citation += 1
        for tag in tags:
            total_inline_cites += 1
            p = passage_by_tag.get(tag)
            if p is None:
                unsupported_citations.append({"tag": tag, "reason": "unknown_or_unretrieved_tag", "claim": cl})
                continue
            chunk_txt = f"{p.get('doc_title', '')} {p.get('section_title', '')} {p.get('text', '')}"
            ok, sc = _claim_supported_by_text(cl, chunk_txt, emb_model=emb_model)
            if ok:
                supported_inline_cites += 1
            else:
                unsupported_citations.append({"tag": tag, "reason": f"claim_not_supported (score={sc})", "claim": cl})

    # Verify structured citations also map to valid retrieved passages
    invalid_structured = [c.get("passage_id") for c in (citations or []) if c.get("passage_id") not in passage_by_pid]

    # If answer emitted structured citations only (no inline tags), verify against whole answer
    if total_inline_cites == 0 and citations:
        for c in citations:
            total_inline_cites += 1
            p = passage_by_pid.get(c.get("passage_id"))
            if p is None:
                unsupported_citations.append({"tag": str(c.get("passage_id")), "reason": "unretrieved_passage_id", "claim": answer})
                continue
            chunk_txt = f"{p.get('doc_title', '')} {p.get('section_title', '')} {p.get('text', '')}"
            ok, sc = _claim_supported_by_text(answer, chunk_txt, emb_model=emb_model)
            if ok:
                supported_inline_cites += 1
            else:
                unsupported_citations.append({"tag": p["passage_id"], "reason": f"claim_not_supported (score={sc})", "claim": answer})

    precision = (supported_inline_cites / total_inline_cites) if total_inline_cites > 0 else 0.0
    claim_coverage = (claims_with_citation / len(claims)) if claims else 0.0

    return {
        "citation_precision": round(float(precision), 4),
        "claim_citation_coverage": round(float(claim_coverage), 4),
        "total_citations_checked": total_inline_cites,
        "supported_citations": supported_inline_cites,
        "unsupported_citations": unsupported_citations,
        "claims_missing_citation": claims_missing_citation,
        "invalid_structured_citations": invalid_structured,
        "all_citations_valid": (len(unsupported_citations) == 0 and len(invalid_structured) == 0 and total_inline_cites > 0),
    }
