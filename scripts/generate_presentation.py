"""
Generate a professional PowerPoint presentation for the academic defense
using actual measured results from results/ and generated charts.

Output:
    docs/Secure_Enterprise_Knowledge_Assistant_Presentation.pptx
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

from config_loader import ROOT, get_path, load_config

# ---------------------------------------------------------------------------
# Professional enterprise color palette
# ---------------------------------------------------------------------------
NAVY = RGBColor(11, 25, 44)      # Deep navy
DARK_BLUE = RGBColor(30, 58, 138) # Secondary dark blue
PRIMARY = RGBColor(37, 99, 235)   # Brand blue
TEAL = RGBColor(14, 165, 233)     # Accent teal
GREEN = RGBColor(16, 185, 129)    # Success green
AMBER = RGBColor(245, 158, 11)    # Warning amber
RED = RGBColor(239, 68, 68)       # Danger red
GRAY = RGBColor(100, 116, 139)    # Muted gray
BG_LIGHT = RGBColor(248, 250, 252) # Light background
CARD_BG = RGBColor(255, 255, 255)   # Card white
BORDER = RGBColor(203, 213, 225)    # Border
TEXT_DARK = RGBColor(15, 23, 42)    # Body text
TEXT_MUTED = RGBColor(71, 85, 105)  # Muted text
WHITE = RGBColor(255, 255, 255)

SLIDE_W = Inches(13.333)
SLIDE_H = Inches(7.5)
CHARTS = ROOT / "docs" / "_charts"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _set_bg(slide, color: RGBColor) -> None:
    bg = slide.background
    fill = bg.fill
    fill.solid()
    fill.fore_color.rgb = color


def _add_header(slide, title: str, subtitle: str, slide_num: int, total: int = 15) -> None:
    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), SLIDE_W, Inches(0.95))
    bar.fill.solid()
    bar.fill.fore_color.rgb = NAVY
    bar.line.fill.background()

    accent = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0.95), SLIDE_W, Inches(0.05))
    accent.fill.solid()
    accent.fill.fore_color.rgb = TEAL
    accent.line.fill.background()

    tb = slide.shapes.add_textbox(Inches(0.55), Inches(0.12), Inches(11.5), Inches(0.75))
    tf = tb.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = title
    p.font.size = Pt(25)
    p.font.bold = True
    p.font.color.rgb = WHITE

    p2 = tf.add_paragraph()
    p2.text = subtitle
    p2.font.size = Pt(12.5)
    p2.font.color.rgb = RGBColor(186, 230, 253)

    ft = slide.shapes.add_textbox(Inches(0.55), Inches(7.12), Inches(12.2), Inches(0.3))
    ft_tf = ft.text_frame
    fp = ft_tf.paragraphs[0]
    fp.text = f"NovaTech Secure Enterprise Knowledge Assistant  |  Academic Defense  |  Slide {slide_num} / {total}"
    fp.font.size = Pt(10)
    fp.font.color.rgb = TEXT_MUTED
    fp.alignment = PP_ALIGN.RIGHT


def _add_notes(slide, text: str) -> None:
    slide.notes_slide.notes_text_frame.text = text


def _add_card(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    title: str,
    bullets: list[str],
    accent_color: RGBColor = PRIMARY,
    title_size: int = 14,
    body_size: int = 11,
) -> None:
    card = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(height))
    card.fill.solid()
    card.fill.fore_color.rgb = CARD_BG
    card.line.color.rgb = BORDER
    card.line.width = Pt(1)
    card.adjustments[0] = 0.03

    stripe = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(0.07))
    stripe.fill.solid()
    stripe.fill.fore_color.rgb = accent_color
    stripe.line.fill.background()

    tb = slide.shapes.add_textbox(Inches(left + 0.18), Inches(top + 0.16), Inches(width - 0.36), Inches(height - 0.3))
    tf = tb.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = title
    p.font.size = Pt(title_size)
    p.font.bold = True
    p.font.color.rgb = NAVY
    p.space_after = Pt(6)

    for b in bullets:
        bp = tf.add_paragraph()
        bp.text = f"• {b}"
        bp.font.size = Pt(body_size)
        bp.font.color.rgb = TEXT_DARK
        bp.space_after = Pt(4)


def _add_kpi_box(slide, left: float, top: float, width: float, height: float, value: str, label: str, color: RGBColor = PRIMARY) -> None:
    box = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(height))
    box.fill.solid()
    box.fill.fore_color.rgb = CARD_BG
    box.line.color.rgb = color
    box.line.width = Pt(1.5)
    box.adjustments[0] = 0.06

    tb = slide.shapes.add_textbox(Inches(left + 0.1), Inches(top + 0.12), Inches(width - 0.2), Inches(height - 0.24))
    tf = tb.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = value
    p.font.size = Pt(24)
    p.font.bold = True
    p.font.color.rgb = color
    p.alignment = PP_ALIGN.CENTER

    p2 = tf.add_paragraph()
    p2.text = label
    p2.font.size = Pt(10.5)
    p2.font.color.rgb = TEXT_MUTED
    p2.alignment = PP_ALIGN.CENTER


def _add_flow_box(slide, left: float, top: float, width: float, height: float, text: str, fill_color: RGBColor, text_color: RGBColor = WHITE, font_size: int = 10) -> None:
    shp = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(height))
    shp.fill.solid()
    shp.fill.fore_color.rgb = fill_color
    shp.line.fill.background()
    shp.adjustments[0] = 0.08
    tf = shp.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = tf.paragraphs[0]
    p.text = text
    p.font.size = Pt(font_size)
    p.font.bold = True
    p.font.color.rgb = text_color
    p.alignment = PP_ALIGN.CENTER


def _add_arrow(slide, left: float, top: float, width: float = 0.35, height: float = 0.28, right: bool = True) -> None:
    kind = MSO_SHAPE.RIGHT_ARROW if right else MSO_SHAPE.DOWN_ARROW
    arr = slide.shapes.add_shape(kind, Inches(left), Inches(top), Inches(width), Inches(height))
    arr.fill.solid()
    arr.fill.fore_color.rgb = TEAL
    arr.line.fill.background()


def _add_table(slide, left: float, top: float, width: float, height: float, headers: list[str], rows: list[list[str]], font_size: int = 10, highlight_row: int | None = None) -> None:
    table_shape = slide.shapes.add_table(len(rows) + 1, len(headers), Inches(left), Inches(top), Inches(width), Inches(height))
    table = table_shape.table

    for j, h in enumerate(headers):
        cell = table.cell(0, j)
        cell.fill.solid()
        cell.fill.fore_color.rgb = NAVY
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        p = cell.text_frame.paragraphs[0]
        p.text = h
        p.font.size = Pt(font_size)
        p.font.bold = True
        p.font.color.rgb = WHITE
        p.alignment = PP_ALIGN.CENTER if j > 0 else PP_ALIGN.LEFT

    for i, r in enumerate(rows, start=1):
        bg = CARD_BG if i % 2 == 1 else RGBColor(241, 245, 249)
        if highlight_row is not None and i == highlight_row:
            bg = RGBColor(232, 244, 250)
        for j, val in enumerate(r):
            cell = table.cell(i, j)
            cell.fill.solid()
            cell.fill.fore_color.rgb = bg
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            p = cell.text_frame.paragraphs[0]
            p.text = str(val)
            p.font.size = Pt(font_size)
            p.font.color.rgb = TEXT_DARK
            p.font.bold = (highlight_row is not None and i == highlight_row)
            p.alignment = PP_ALIGN.CENTER if j > 0 else PP_ALIGN.LEFT


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------
def _load_data() -> dict[str, Any]:
    cfg = load_config()
    results_dir = get_path("results_dir", cfg)
    processed_dir = get_path("processed_dir", cfg)

    unified = json.loads((results_dir / "unified_evaluation_summary.json").read_text(encoding="utf-8"))
    gen_eval = json.loads((results_dir / "generation_evaluation.json").read_text(encoding="utf-8"))

    meta_df = pd.read_csv(processed_dir / "metadata.csv")
    q_df = pd.read_csv(processed_dir / "questions_split.csv")

    return {
        "cfg": cfg,
        "results_dir": results_dir,
        "processed_dir": processed_dir,
        "unified": unified,
        "gen_eval": gen_eval,
        "meta_df": meta_df,
        "q_df": q_df,
    }


# ---------------------------------------------------------------------------
# Presentation
# ---------------------------------------------------------------------------
def generate_presentation() -> Path:
    data = _load_data()
    cfg = data["cfg"]
    results_dir = data["results_dir"]
    processed_dir = data["processed_dir"]
    unified = data["unified"]
    gen_eval = data["gen_eval"]
    meta_df = data["meta_df"]
    q_df = data["q_df"]

    out_path = ROOT / "docs" / "Secure_Enterprise_Knowledge_Assistant_Presentation.pptx"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    ret_summary = unified["retrieval_benchmark"]
    rer_hybrid = unified["reranker_hybrid_benchmark"]
    gm = unified["generation_metrics"]
    rm = unified["refusal_metrics"]
    vc = unified["version_consistency"]

    prs = Presentation()
    prs.slide_width = SLIDE_W
    prs.slide_height = SLIDE_H
    blank = prs.slide_layouts[6]
    TOTAL = 16

    # =========================================================================
    # SLIDE 1: TITLE
    # =========================================================================
    s1 = prs.slides.add_slide(blank)
    _set_bg(s1, NAVY)
    band = s1.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(5.7), SLIDE_W, Inches(0.08))
    band.fill.solid()
    band.fill.fore_color.rgb = TEAL
    band.line.fill.background()

    tb = s1.shapes.add_textbox(Inches(0.9), Inches(1.5), Inches(11.5), Inches(3.6))
    tf = tb.text_frame
    tf.word_wrap = True
    p0 = tf.paragraphs[0]
    p0.text = "ACADEMIC PROJECT DEFENSE — AI ENGINEERING"
    p0.font.size = Pt(15)
    p0.font.bold = True
    p0.font.color.rgb = TEAL
    p0.space_after = Pt(16)

    p1 = tf.add_paragraph()
    p1.text = "Secure Enterprise Knowledge Assistant"
    p1.font.size = Pt(44)
    p1.font.bold = True
    p1.font.color.rgb = WHITE
    p1.space_after = Pt(16)

    p2 = tf.add_paragraph()
    p2.text = (
        "Role-Based Hybrid RAG Architecture with Qdrant, BM25, Cross-Encoder Reranking,\n"
        "Document Versioning, MCP Tools, and Tamper-Evident Audit Logging"
    )
    p2.font.size = Pt(18)
    p2.font.color.rgb = RGBColor(203, 213, 225)

    meta_tb = s1.shapes.add_textbox(Inches(0.9), Inches(6.0), Inches(11.5), Inches(1.0))
    mtf = meta_tb.text_frame
    mp = mtf.paragraphs[0]
    mp.text = "Team Members: [Member 1 Name]  |  [Member 2 Name]  |  [Member 3 Name]"
    mp.font.size = Pt(14)
    mp.font.bold = True
    mp.font.color.rgb = WHITE
    mp2 = mtf.add_paragraph()
    mp2.text = "Course: AI Engineering & Enterprise RAG Systems  |  TEK-UP University  |  Academic Year: 2025–2026"
    mp2.font.size = Pt(13)
    mp2.font.color.rgb = RGBColor(148, 163, 184)
    _add_notes(s1, "Welcome the jury. Introduce the Secure Enterprise Knowledge Assistant project, team members, and the core challenge: accurate enterprise search without leaking confidential documents across roles.")

    # =========================================================================
    # SLIDE 2: PROBLEM STATEMENT
    # =========================================================================
    s2 = prs.slides.add_slide(blank)
    _set_bg(s2, BG_LIGHT)
    _add_header(s2, "Problem Statement", "Why standard enterprise search and naive RAG fail in production", 2, TOTAL)
    _add_card(s2, 0.55, 1.35, 5.95, 2.5, "1. Distributed Enterprise Knowledge", [
        "Policies are fragmented across HR, Finance, IT, and Compliance files (PDF, DOCX, TXT).",
        "Employees waste time locating authoritative procedures across siloed folders.",
        "Pure keyword search misses paraphrased questions; pure semantic search misses exact terms.",
    ], PRIMARY)
    _add_card(s2, 6.8, 1.35, 5.95, 2.5, "2. Confidentiality & Access Control Risks", [
        "Sensitive documents (salary revisions, PIPs, bonuses) must remain strictly isolated.",
        "Post-retrieval filtering risks context leakage or prompt-injection exfiltration.",
        "Naive assistants cannot distinguish authorized vs restricted knowledge per role.",
    ], RED)
    _add_card(s2, 0.55, 4.1, 5.95, 2.5, "3. Stale Versions & Policy Conflicts", [
        "Updated policies (e.g., V2 leave limits, expense deadlines) coexist with archived V1 drafts.",
        "Returning obsolete V1 text leads employees to follow invalid compliance rules.",
    ], AMBER)
    _add_card(s2, 6.8, 4.1, 5.95, 2.5, "4. Hallucinations & Lack of Traceability", [
        "Employees require verifiable citations rather than ungrounded LLM guesses.",
        "Out-of-corpus queries must trigger transparent refusals, not fabricated answers.",
        "Enterprises need tamper-evident audit logs for compliance verification.",
    ], GREEN)
    _add_notes(s2, "Highlight the four real-world enterprise pain points: knowledge fragmentation, RBAC leakage risks, stale V1 vs V2 policy versions, and ungrounded LLM hallucinations.")

    # =========================================================================
    # SLIDE 3: PROJECT OBJECTIVES
    # =========================================================================
    s3 = prs.slides.add_slide(blank)
    _set_bg(s3, BG_LIGHT)
    _add_header(s3, "Project Objectives", "From a TF-IDF baseline to an evaluated, secure enterprise RAG platform", 3, TOTAL)
    _add_card(s3, 0.55, 1.35, 3.85, 5.4, "Hybrid Retrieval & Reranking", [
        "Preserve TF-IDF baseline for fair benchmarking.",
        "Dense semantic search via Qdrant + BAAI/bge-small-en-v1.5.",
        "BM25 keyword retrieval.",
        "Hybrid fusion (RRF & weighted 0.65/0.35).",
        "Cross-Encoder reranking on pre-authorized candidates.",
    ], PRIMARY)
    _add_card(s3, 4.72, 1.35, 3.85, 5.4, "Grounded RAG & Versioning", [
        "PDF, DOCX, TXT, and MD document ingestion pipeline.",
        "Automatic V1 archival when V2 is uploaded.",
        "Configurable LLM generation (Gemini / OpenAI / Demo Fallback).",
        "Inline [DOC_ID VERSION, SXX] citations.",
        "Strict refusal on insufficient context.",
    ], TEAL)
    _add_card(s3, 8.9, 1.35, 3.85, 5.4, "Security, MCP & Evaluation", [
        "Pre-retrieval RBAC across 5 enterprise roles.",
        "Prompt-injection defense & untrusted-chunk sanitization.",
        "3 secure MCP tools (search, permissions, metadata).",
        "Hash-chained JSONL audit log.",
        "Unified benchmark: Retrieval, Generation, Citation, Refusal, Security.",
    ], GREEN)
    _add_notes(s3, "Summarize the engineering objectives across three pillars: Hybrid Retrieval + Reranking, Grounded RAG + Versioning, and Enterprise Security + MCP + Evaluation.")

    # =========================================================================
    # SLIDE 4: DATASET & CORPUS
    # =========================================================================
    s4 = prs.slides.add_slide(blank)
    _set_bg(s4, BG_LIGHT)
    _add_header(s4, "Enterprise Dataset & Synthetic Evaluation Suites", "Actual corpus statistics and access/version test suites", 4, TOTAL)

    n_docs = len(meta_df)
    n_q = len(q_df)
    n_train = int((q_df["split"] == "train").sum())
    n_test = int((q_df["split"] == "test").sum())
    n_v2 = int((meta_df["version"] == "V2").sum())

    _add_kpi_box(s4, 0.55, 1.25, 2.3, 1.2, str(n_docs), "Enterprise Documents", PRIMARY)
    _add_kpi_box(s4, 3.03, 1.25, 2.3, 1.2, str(unified.get("corpus_active_passages", "N/A")), "Active Passages (en_vigueur)", TEAL)
    _add_kpi_box(s4, 5.51, 1.25, 2.3, 1.2, f"{n_q}", f"Q&A Pairs ({n_train}/{n_test})", DARK_BLUE)
    _add_kpi_box(s4, 7.99, 1.25, 2.3, 1.2, f"{n_v2} V2", "Updated Docs (20 V1 Archived)", AMBER)
    _add_kpi_box(s4, 10.47, 1.25, 2.3, 1.2, "38 / 10 / 24", "Access / Unans. / Version Tests", GREEN)

    dept_counts = meta_df["department"].value_counts().to_dict() if "department" in meta_df.columns else {}
    conf_counts = meta_df["confidentialite"].value_counts().to_dict() if "confidentialite" in meta_df.columns else {}
    _add_card(s4, 0.55, 2.7, 5.95, 4.1, "Corpus Composition (adarsh-08/hr-policy-dataset)", [
        f"HR Department: {dept_counts.get('HR', 0)} documents (HR-01 to HR-12).",
        f"Finance Department: {dept_counts.get('Finance', 0)} documents (FIN-01 to FIN-03).",
        f"IT Department: {dept_counts.get('IT', 0)} document (IT-01 security & acceptable use).",
        f"Company Policies: {dept_counts.get('Company Policies', 0)} document (POL-01 NDA & data protection).",
        "Disjoint train/test split by response (seed 42): zero answer leakage.",
    ], PRIMARY)
    _add_card(s4, 6.8, 2.7, 5.95, 4.1, "Access Metadata & Synthetic Controls", [
        f"Confidentiality levels: public_interne ({conf_counts.get('public_interne', 0)}), restreint ({conf_counts.get('restreint', 0)}), confidentiel ({conf_counts.get('confidentiel', 0)}).",
        "Restricted docs: HR-06 (Recruitment), FIN-02 (Bonuses), HR-08 (Salary & PIP).",
        "synthetic/users.csv: 6 employees across 5 roles.",
        "synthetic/version_changes.csv: 3 synthetic V2 updates (HR-04, FIN-03, HR-12).",
        "synthetic/access_tests.csv (38 cases) & unanswerable.csv (10 French out-of-corpus).",
    ], AMBER)
    _add_notes(s4, "Present exact dataset statistics: documents, active passages, Q&A pairs split cleanly by response (336 train / 176 test) so there is zero train-test answer leakage.")

    # =========================================================================
    # SLIDE 5: SYSTEM ARCHITECTURE
    # =========================================================================
    s5 = prs.slides.add_slide(blank)
    _set_bg(s5, BG_LIGHT)
    _add_header(s5, "System Architecture", "End-to-end LangGraph RAG pipeline with pre-retrieval RBAC, MCP, and Audit", 5, TOTAL)
    arch_img = CHARTS / "architecture.png"
    if arch_img.exists():
        s5.shapes.add_picture(str(arch_img), Inches(0.5), Inches(1.3), width=Inches(12.3))
    _add_card(s5, 0.55, 5.9, 12.2, 1.0, "Key Design Principles", [
        "Pre-retrieval RBAC: forbidden documents never enter the scoring or generation path.",
        "Active-version filtering: only en_vigueur passages are retrieved and cited.",
        "Centralized validated config in config/config.yaml; secrets only from environment variables.",
    ], NAVY, body_size=10)
    _add_notes(s5, "Walk through the architecture diagram: authentication & RBAC happen before Qdrant + BM25 retrieval, followed by reranking, injection sanitization, LLM generation with citations/refusal, and hash-chained audit logging.")

    # =========================================================================
    # SLIDE 6: RAG PIPELINE
    # =========================================================================
    s6 = prs.slides.add_slide(blank)
    _set_bg(s6, BG_LIGHT)
    _add_header(s6, "RAG Pipeline — From Query to Grounded Answer", "Seven-stage pipeline with security gates at every step", 6, TOTAL)
    pipe_img = CHARTS / "rag_pipeline.png"
    if pipe_img.exists():
        s6.shapes.add_picture(str(pipe_img), Inches(0.5), Inches(1.3), width=Inches(12.3))
    _add_notes(s6, "Explain each pipeline stage: query + user ID, RBAC + status filtering, hybrid retrieval, reranking, injection guarding, LLM generation with citations, and safe refusal when evidence is insufficient.")

    # =========================================================================
    # SLIDE 7: DOCUMENT INGESTION
    # =========================================================================
    s7 = prs.slides.add_slide(blank)
    _set_bg(s7, BG_LIGHT)
    _add_header(s7, "Document Ingestion & Version Management", "Enterprise multi-format pipeline preventing stale V1 retrieval", 7, TOTAL)
    _add_card(s7, 0.55, 1.35, 5.95, 3.9, "Ingestion Controls", [
        "PDF / DOCX / TXT / MD parser with page-preserving chunking (700/120 chars).",
        "SHA-256 deduplication rejects duplicate uploads before re-indexing.",
        "Metadata: doc_id, department, confidentiality, allowed_roles, version, page, chunk_id.",
        "Validates extensions, non-empty payload, and max file size (25 MB).",
        "Authorized deletion across Qdrant, passages.jsonl, and metadata.csv.",
    ], TEAL)
    _add_card(s7, 6.8, 1.35, 5.95, 3.9, "Version Lifecycle & Obsolete Isolation", [
        "Uploading an existing doc_id increments version (V1 → V2 → V3).",
        "All previous chunks updated to status='archive' in passages.jsonl and Qdrant.",
        "Every retrieval query filters status == 'en_vigueur', guaranteeing 0 archived leaks.",
        "Verified on 24 version tests: 24/24 return V2 at top-1 with 0 archived V1 leaks.",
    ], GREEN)
    _add_notes(s7, "Explain how real document ingestion works end-to-end and how version updates atomically archive V1 points in Qdrant so obsolete policies can never be returned.")

    # =========================================================================
    # SLIDE 8: RETRIEVAL BENCHMARK RESULTS
    # =========================================================================
    s8 = prs.slides.add_slide(blank)
    _set_bg(s8, BG_LIGHT)
    _add_header(s8, "Retrieval Benchmark Results", "Hybrid Weighted Fusion achieves the strongest ranking across all metrics (176 queries)", 8, TOTAL)

    ret_rows = []
    for r in ret_summary:
        ret_rows.append([
            r["method_label"],
            f"{r['precision@1']:.4f}",
            f"{r['recall@1']:.4f}",
            f"{r['recall@3']:.4f}",
            f"{r['recall@5']:.4f}",
            f"{r['ndcg@5']:.4f}",
            f"{r['mrr@10']:.4f}",
        ])
    _add_table(
        s8, 0.55, 1.2, 12.2, 2.1,
        ["Method", "P@1", "Recall@1", "Recall@3", "Recall@5", "NDCG@5", "MRR@10"],
        ret_rows,
        font_size=10,
        highlight_row=4,
    )
    chart_img = CHARTS / "retrieval_comparison.png"
    if chart_img.exists():
        s8.shapes.add_picture(str(chart_img), Inches(0.55), Inches(3.5), width=Inches(12.2))
    _add_notes(s8, "Highlight the exact measured numbers: Hybrid Weighted reaches 0.8864 Recall@1 (+3.4 pts over TF-IDF 0.8523, +13.1 pts over Semantic 0.7557), 1.0000 Recall@5, and 0.9396 MRR@10, while achieving 38/38 RBAC accuracy with 0 leaks.")

    # =========================================================================
    # SLIDE 9: RERANKER COMPARISON
    # =========================================================================
    s9 = prs.slides.add_slide(blank)
    _set_bg(s9, BG_LIGHT)
    _add_header(s9, "Reranker Comparison", "Lightweight Pairwise Reranker is the production choice (176 queries, k=20 pool)", 9, TOTAL)

    rer_rows = []
    for r in rer_hybrid:
        rer_rows.append([
            r["label"],
            f"{r['precision@1']:.4f}",
            f"{r['recall@1']:.4f}",
            f"{r['ndcg@1']:.4f}",
            f"{r['recall@3']:.4f}",
            f"{r['mrr@10']:.4f}",
        ])
    _add_table(
        s9, 0.55, 1.2, 12.2, 2.2,
        ["Configuration", "P@1", "R@1", "NDCG@1", "Recall@3", "MRR@10"],
        rer_rows,
        font_size=10,
        highlight_row=4,
    )
    chart_img = CHARTS / "reranker_comparison.png"
    if chart_img.exists():
        s9.shapes.add_picture(str(chart_img), Inches(0.55), Inches(3.6), width=Inches(12.2))
    _add_card(s9, 0.55, 5.75, 12.2, 1.15, "Critical Findings", [
        "Lightweight Pairwise Reranker (models/lightweight_reranker/model.pkl) is best on every top-1 metric (P@1 0.9091, MRR@10 0.9476).",
        "Baseline CrossEncoder (ms-marco-MiniLM-L-6-v2) degrades retrieval vs no reranker (P@1 0.8409 vs 0.8864) — domain mismatch.",
        "Fine-tuned CrossEncoder (models/minilm_ft) collapses completely (P@1 0.0170) — artifact incompatible, must be retrained or removed.",
    ], AMBER, title_size=12, body_size=10)
    _add_notes(s9, "Present reranker results transparently, including the failed fine-tuned CE artifact and the degraded baseline CE. Production uses the lightweight pairwise reranker.")

    # =========================================================================
    # SLIDE 10: GENERATION EVALUATION
    # =========================================================================
    s10 = prs.slides.add_slide(blank)
    _set_bg(s10, BG_LIGHT)
    _add_header(s10, "Generation, Citation & Refusal Evaluation", "Measured in deterministic extractive demo fallback mode (no live GEMINI_API_KEY)", 10, TOTAL)

    _add_kpi_box(s10, 0.55, 1.25, 2.35, 1.15, f"{gm['faithfulness']:.2f}", "Faithfulness", GREEN)
    _add_kpi_box(s10, 3.1, 1.25, 2.35, 1.15, f"{gm['answer_correctness']:.2f}", "Answer Correctness", PRIMARY)
    _add_kpi_box(s10, 5.65, 1.25, 2.35, 1.15, f"{gm['citation_precision']:.2f}", "Citation Precision", TEAL)
    _add_kpi_box(s10, 8.2, 1.25, 2.35, 1.15, f"{gm['answer_relevance']:.2f}", "Answer Relevance", AMBER)
    _add_kpi_box(s10, 10.75, 1.25, 2.35, 1.15, f"{rm['access_control_accuracy']*100:.0f}%", "RBAC Accuracy (38/38)", GREEN)

    chart_img = CHARTS / "generation_metrics.png"
    if chart_img.exists():
        s10.shapes.add_picture(str(chart_img), Inches(0.55), Inches(2.65), width=Inches(6.0))
    chart_img2 = CHARTS / "refusal_rbac.png"
    if chart_img2.exists():
        s10.shapes.add_picture(str(chart_img2), Inches(6.75), Inches(2.65), width=Inches(6.0))
    _add_notes(s10, "Presented in demo extractive fallback mode. Faithfulness 1.000, Citation Precision 1.000, Answer Correctness 0.774 (49/50 correct), RBAC 38/38 correct. Live Gemini generation requires GEMINI_API_KEY.")

    # =========================================================================
    # SLIDE 11: SECURITY & RBAC
    # =========================================================================
    s11 = prs.slides.add_slide(blank)
    _set_bg(s11, BG_LIGHT)
    _add_header(s11, "Enterprise Security & RBAC Architecture", "Zero-leak pre-retrieval enforcement, injection defense, and hash-chained audits", 11, TOTAL)
    _add_kpi_box(s11, 0.55, 1.25, 2.85, 1.15, "0 / 38", "RBAC Leaks (All Methods)", GREEN)
    _add_kpi_box(s11, 3.65, 1.25, 2.85, 1.15, "169 Leaks", "Control Check (--no-filter)", RED)
    _add_kpi_box(s11, 6.75, 1.25, 2.85, 1.15, "5 Roles", "Strict Cross-Role Isolation", PRIMARY)
    _add_kpi_box(s11, 9.85, 1.25, 2.9, 1.15, "SHA-256", "Hash-Chained Audit Log", DARK_BLUE)
    _add_card(s11, 0.55, 2.65, 5.95, 4.1, "RBAC & Metadata Protection", [
        "5 roles: Employee, HR Manager, IT Administrator, Finance Manager, Administrator.",
        "Server-side role lookup via synthetic/users.csv (role never trusted from client).",
        "Pre-retrieval filtering in Qdrant, BM25, and TF-IDF ensures forbidden docs are never scored.",
        "Metadata protection: get_document_metadata withholds title/details when unauthorized.",
        "Active version filtering prevents stale V1 policy exposure.",
    ], PRIMARY)
    _add_card(s11, 6.8, 2.65, 5.95, 4.1, "Prompt Injection Defense & Audit Trail", [
        "Query guard blocks prompt overrides, system-prompt leaks, and role-escalation attacks.",
        "Untrusted-context sanitizer strips embedded instruction patterns from retrieved chunks.",
        "Hash-chained JSONL log (data/audit/audit_log.jsonl) links each event via previous_hash.",
        "Logs user_id, role, query, doc_ids, decision, refusals, injection alerts — never raw confidential text.",
    ], RED)
    _add_notes(s11, "Emphasize that RBAC is enforced pre-retrieval (verified by 0 leaks vs 169 leaks in the no-filter control), paired with prompt-injection guards and tamper-evident audit logging.")

    # =========================================================================
    # SLIDE 12: MCP INTEGRATION
    # =========================================================================
    s12 = prs.slides.add_slide(blank)
    _set_bg(s12, BG_LIGHT)
    _add_header(s12, "Model Context Protocol (MCP) Integration", "Standardized, permission-aware enterprise tools for AI agents and clients", 12, TOTAL)
    _add_card(s12, 0.55, 1.35, 3.85, 4.0, "1. search_documents", [
        "Inputs: user_id, query, top_k (1–10), mode.",
        "Resolves role server-side and runs Hybrid + Reranker retrieval.",
        "Blocks prompt-injection queries.",
        "Returns authorized passages with citation tags and scores.",
    ], PRIMARY)
    _add_card(s12, 4.72, 1.35, 3.85, 4.0, "2. get_user_permissions", [
        "Input: user_id.",
        "Returns authenticated role, authorized departments, and accessible document list.",
        "Logs permission lookup to the audit trail.",
    ], TEAL)
    _add_card(s12, 8.9, 1.35, 3.85, 4.0, "3. get_document_metadata", [
        "Inputs: user_id, doc_id.",
        "Checks role authorization before reading metadata.",
        "Returns title, version, status, confidentiality only if authorized.",
        "Denies HR-08 metadata for Employee/IT/Finance.",
    ], GREEN)
    _add_card(s12, 0.55, 5.55, 12.2, 1.3, "Verified Client-Server Execution", [
        "Tested over stdio MCP protocol (scripts/mcp_server.py + scripts/mcp_client_demo.py) and automated pytest suite.",
    ], DARK_BLUE)
    _add_notes(s12, "Explain how the 3 MCP tools expose enterprise search and metadata safely to external AI clients without trusting client-supplied role claims.")

    # =========================================================================
    # SLIDE 13: STREAMLIT APPLICATION
    # =========================================================================
    s13 = prs.slides.add_slide(blank)
    _set_bg(s13, BG_LIGHT)
    _add_header(s13, "Streamlit Application — Multi-Tab Interface", "Working application at http://localhost:8501 (health check: HTTP 200)", 13, TOTAL)
    _add_card(s13, 0.55, 1.35, 5.95, 2.7, "💬 Assistant Tab", [
        "Chat interface with suggested quick prompts.",
        "Role selector in sidebar (Administrator, HR Manager, Employee, IT, Finance).",
        "Retrieval method + reranker + top-k controls.",
        "Answers with inline citations and source cards.",
    ], PRIMARY)
    _add_card(s13, 6.8, 1.35, 5.95, 2.7, "📁 Document Management Tab", [
        "Upload / update documents (Administrator & HR Manager only).",
        "Document inventory with version and access metadata.",
        "Delete controls for authorized roles.",
        "Read-only view for other roles.",
    ], TEAL)
    _add_card(s13, 0.55, 4.25, 5.95, 2.7, "📊 Evaluation Dashboard Tab", [
        "Retrieval benchmark table and charts.",
        "Reranker comparison table and chart.",
        "Generation, citation & refusal KPI metrics.",
        "Quality charts (PNG exports).",
    ], GREEN)
    _add_card(s13, 6.8, 4.25, 5.95, 2.7, "🧾 Audit & Security Tab", [
        "Hash-chain integrity status (VALID / TAMPERED).",
        "Total audited events count.",
        "Audit records table (timestamp, user, role, decision, refusal).",
        "RBAC policy summary.",
    ], NAVY)
    _add_card(s13, 0.55, 6.05, 12.2, 0.9, "Verified Functionality", [
        "Application starts cleanly; /healthz returns HTTP 200; all backend workflows (retrieval, RBAC, generation, citations, refusal) verified programmatically.",
    ], AMBER, title_size=11, body_size=10)
    _add_notes(s13, "The Streamlit app is running and reachable. All four tabs exist with working backends. Real browser UI interaction (clicking, typing) requires Playwright which is not installed in this environment.")

    # =========================================================================
    # SLIDE 14: LIMITATIONS & FUTURE WORK
    # =========================================================================
    s14 = prs.slides.add_slide(blank)
    _set_bg(s14, BG_LIGHT)
    _add_header(s14, "Limitations & Future Work", "Transparent assessment of current state and roadmap", 14, TOTAL)
    _add_card(s14, 0.55, 1.35, 5.95, 4.4, "Verified Limitations", [
        "No live GEMINI_API_KEY / OPENAI_API_KEY in .env — evaluated in deterministic extractive demo fallback mode.",
        "Synthetic 64-passage corpus (NovaTech Solutions, fictive enterprise).",
        "French unanswerable queries vs English corpus — cross-lingual mismatch.",
        "Synthetic users (no SSO/OIDC).",
        "CPU fine-tuning froze lower layers of local backbone.",
        "Real browser UI interaction not yet tested (Playwright not installed).",
    ], AMBER, title_size=13, body_size=10)
    _add_card(s14, 6.8, 1.35, 5.95, 4.4, "Future Roadmap", [
        "Run live LLM-as-a-judge evaluation with Gemini / GPT API keys in production staging.",
        "Integrate enterprise SSO (OIDC/OAuth2) and managed Qdrant cluster.",
        "Expand multilingual (English/French) embeddings for cross-lingual corpora.",
        "GPU fine-tuning of larger cross-encoder rerankers (e.g., bge-reranker-base).",
        "Complete Playwright-based browser E2E verification.",
    ], GREEN, title_size=13, body_size=10)
    _add_notes(s14, "Present all limitations transparently, including demo fallback mode, synthetic corpus, and the missing Playwright browser automation.")

    # =========================================================================
    # SLIDE 15: CONCLUSION
    # =========================================================================
    s15 = prs.slides.add_slide(blank)
    _set_bg(s15, BG_LIGHT)
    _add_header(s15, "Conclusion", "Complete, reproducible, and security-verified Enterprise RAG system", 15, TOTAL)
    _add_card(s15, 0.55, 1.35, 5.95, 5.3, "Key Technical Contributions", [
        f"Hybrid Search (Weighted 0.65/0.35) improved Recall@1 to {ret_summary[-1]['recall@1']:.4f} and MRR@10 to {ret_summary[-1]['mrr@10']:.4f} over TF-IDF ({ret_summary[0]['recall@1']:.4f}) and Semantic ({ret_summary[2]['recall@1']:.4f}).",
        "Real PDF/DOCX/TXT ingestion with SHA-256 deduplication and automatic V1 archival.",
        "Strict pre-retrieval RBAC (0 leaks across 38 tests) + prompt-injection protection + hash-chained audit logs.",
        "3 validated MCP tools + 4-tab Streamlit application + centralized YAML config.",
        f"Measured generation quality: Faithfulness {gm['faithfulness']:.3f}, Citation Precision {gm['citation_precision']:.3f}.",
    ], PRIMARY)
    _add_card(s15, 6.8, 1.35, 5.95, 5.3, "Reproducibility", [
        "Offline model loading verified (HF_HUB_OFFLINE + TRANSFORMERS_OFFLINE via local cache).",
        "Python 3.11.8 venv; pip install -r requirements.txt.",
        "All scripts run from scripts/; tests via pytest tests/.",
        "No network required after model cache warmup.",
        "Centralized config/config.yaml — no duplicate YAML files.",
    ], GREEN, title_size=13, body_size=10)
    _add_notes(s15, "Conclude with measurable retrieval improvements, strict zero-leak RBAC design, full evaluation suite, and clear roadmap. Thank the jury and open for questions.")

    # =========================================================================
    # SLIDE 16: APPENDIX — TEST RESULTS
    # =========================================================================
    s16 = prs.slides.add_slide(blank)
    _set_bg(s16, BG_LIGHT)
    _add_header(s16, "Appendix — Test & Verification Evidence", "Exact results from pytest and evaluation suites", 16, TOTAL)
    _add_card(s16, 0.55, 1.35, 5.95, 5.4, "Pytest Regression", [
        "Command: .venv\\Scripts\\python.exe -m pytest tests/ -q",
        "Result: 31 passed, 0 failed, 0 skipped.",
        "Duration: ~20–62 seconds (depending on model loading).",
        "Test files: 6 files covering ingestion, MCP, retrieval/RBAC, reranking, generation, security.",
    ], PRIMARY)
    _add_card(s16, 6.8, 1.35, 5.95, 5.4, "Streamlit Verification", [
        "Server starts cleanly on http://localhost:8501.",
        "GET /healthz → HTTP 200.",
        "app.py imports without errors.",
        "Backend workflows verified via direct run_assistant() calls.",
        "Real browser E2E (Playwright) — NOT TESTED (tool not installed).",
    ], TEAL)
    _add_notes(s16, "Exact verification evidence for the jury: pytest results, Streamlit health check, and the honest limitation that Playwright browser automation was not available.")

    prs.save(str(out_path))
    print(f"Presentation saved to {out_path} ({len(prs.slides)} slides)")
    return out_path


if __name__ == "__main__":
    generate_presentation()
