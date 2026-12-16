"""
Generate professional chart images for the PowerPoint presentation
using actual benchmark and evaluation results from results/.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

RESULTS_DIR = Path("results")
CHARTS_DIR = Path("docs/_charts")
CHARTS_DIR.mkdir(parents=True, exist_ok=True)

# Professional color palette
NAVY = "#0B192C"
PRIMARY = "#2563EB"
TEAL = "#0EA5E9"
GREEN = "#10B981"
AMBER = "#F59E0B"
RED = "#EF4444"
GRAY = "#64748B"
LIGHT = "#F8FAFC"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "axes.edgecolor": "#CBD5E1",
    "axes.linewidth": 0.8,
    "figure.dpi": 150,
})


def _save(fig, name: str) -> None:
    fig.savefig(CHARTS_DIR / name, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)


# =====================================================================
# 1. RETRIEVAL COMPARISON CHART (Recall@K & MRR@10 across 5 methods)
# =====================================================================
unified = json.loads((RESULTS_DIR / "unified_evaluation_summary.json").read_text(encoding="utf-8"))
ret_summary = unified["retrieval_benchmark"]

methods = [r["method_label"] for r in ret_summary]
recall_1 = [r["recall@1"] for r in ret_summary]
recall_3 = [r["recall@3"] for r in ret_summary]
recall_5 = [r["recall@5"] for r in ret_summary]
mrr_10 = [r["mrr@10"] for r in ret_summary]

x = np.arange(len(methods))
width = 0.2

fig, ax = plt.subplots(figsize=(10, 5.2))
bars1 = ax.bar(x - width, recall_1, width, label="Recall@1", color=PRIMARY, alpha=0.9)
bars2 = ax.bar(x, recall_3, width, label="Recall@3", color=TEAL, alpha=0.9)
bars3 = ax.bar(x + width, recall_5, width, label="Recall@5", color=GREEN, alpha=0.9)

for bars in (bars1, bars2, bars3):
    for b in bars:
        h = b.get_height()
        ax.annotate(f"{h:.3f}", (b.get_x() + b.get_width() / 2, h),
                    ha="center", va="bottom", fontsize=8, rotation=0)

ax2 = ax.twinx()
ax2.plot(x, mrr_10, color=AMBER, marker="o", linewidth=2, markersize=6, label="MRR@10")
for i, v in enumerate(mrr_10):
    ax2.annotate(f"{v:.3f}", (i, v), textcoords="offset points", xytext=(0, 6),
                 ha="center", fontsize=8, color=AMBER, fontweight="bold")

ax.set_xticks(x)
ax.set_xticklabels([m.replace(" (", "\n(") for m in methods], fontsize=9)
ax.set_ylabel("Recall Score", fontsize=11)
ax2.set_ylabel("MRR@10", fontsize=11, color=AMBER)
ax2.tick_params(axis="y", labelcolor=AMBER)
ax.set_ylim(0, 1.05)
ax2.set_ylim(0, 1.05)
ax.set_title("Retrieval Benchmark — Recall@K and MRR@10 (176 test queries)", fontsize=13, fontweight="bold", color=NAVY, pad=15)
ax.grid(axis="y", linestyle="--", alpha=0.3)
ax.legend(loc="upper left", fontsize=9)
ax2.legend(loc="upper right", fontsize=9)
fig.tight_layout()
_save(fig, "retrieval_comparison.png")


# =====================================================================
# 2. RERANKER COMPARISON CHART (P@1 and MRR@10 across 4 configs)
# =====================================================================
rer_results = unified["reranker_hybrid_benchmark"]
configs = [r["label"] for r in rer_results]
p1 = [r["precision@1"] for r in rer_results]
mrr = [r["mrr@10"] for r in rer_results]
ndcg1 = [r["ndcg@1"] for r in rer_results]

x = np.arange(len(configs))
width = 0.25

fig, ax = plt.subplots(figsize=(10, 5.0))
colors = [GRAY, RED, AMBER, GREEN]
bars = ax.bar(x, p1, width, label="Precision@1", color=colors, alpha=0.85)

for i, b in enumerate(bars):
    h = b.get_height()
    ax.annotate(f"{h:.4f}", (b.get_x() + b.get_width() / 2, h),
                ha="center", va="bottom", fontsize=8.5, fontweight="bold")

# Highlight best
best_idx = int(np.argmax(p1))
bars[best_idx].set_edgecolor(GREEN)
bars[best_idx].set_linewidth(2)

ax.set_xticks(x)
ax.set_xticklabels([c.replace("Hybrid + ", "Hybrid +\n").replace("Hybrid Weighted", "Hybrid\nWeighted") for c in configs], fontsize=8.5)
ax.set_ylabel("Precision@1", fontsize=11)
ax.set_ylim(0, 1.0)
ax.set_title("Reranker Comparison — Precision@1 (176 queries, hybrid weighted base)", fontsize=13, fontweight="bold", color=NAVY, pad=15)
ax.grid(axis="y", linestyle="--", alpha=0.3)
ax.axhline(0, color="#000000", linewidth=0.5)
fig.tight_layout()
_save(fig, "reranker_comparison.png")


# =====================================================================
# 3. GENERATION METRICS CHART
# =====================================================================
gm = unified["generation_metrics"]
gen_labels = ["Faithfulness", "Answer Relevance", "Answer Correctness", "Token F1", "ROUGE-L", "Citation Precision", "Claim Citation Coverage"]
gen_values = [
    gm["faithfulness"], gm["answer_relevance"], gm["answer_correctness"],
    gm["answer_correctness_token_f1"], gm["answer_correctness_rouge_l"],
    gm["citation_precision"], gm["claim_citation_coverage"],
]

fig, ax = plt.subplots(figsize=(10, 4.6))
bars = ax.bar(gen_labels, gen_values, color=[PRIMARY, TEAL, GREEN, AMBER, GRAY, RED, "#6366F1"], alpha=0.85)
for b, v in zip(bars, gen_values):
    h = b.get_height()
    ax.annotate(f"{v:.3f}", (b.get_x() + b.get_width() / 2, h),
                ha="center", va="bottom", fontsize=9, fontweight="bold")
ax.set_ylabel("Score", fontsize=11)
ax.set_ylim(0, 1.12)
ax.set_title("Generation Quality Metrics (demo extractive fallback mode)", fontsize=13, fontweight="bold", color=NAVY, pad=15)
ax.grid(axis="y", linestyle="--", alpha=0.3)
plt.setp(ax.get_xticklabels(), rotation=15, ha="right", fontsize=9)
fig.tight_layout()
_save(fig, "generation_metrics.png")


# =====================================================================
# 4. REFUSAL & RBAC CHART
# =====================================================================
rm = unified["refusal_metrics"]
ref_labels = ["Correct Refusal\n(Unanswerable)", "Incorrect Answer\n(Unanswerable)", "Answer Rate\n(Answerable)", "False Refusal\n(Answerable)", "RBAC Access\nAccuracy"]
ref_values = [
    rm["unanswerable_correct_refusal_rate"],
    rm["unanswerable_incorrect_answer_rate"],
    rm["answerable_answer_rate"],
    rm["answerable_false_refusal_rate"],
    rm["access_control_accuracy"],
]

fig, ax = plt.subplots(figsize=(10, 4.4))
colors = [GREEN, RED, PRIMARY, AMBER, TEAL]
bars = ax.bar(ref_labels, ref_values, color=colors, alpha=0.85)
for b, v in zip(bars, ref_values):
    h = b.get_height()
    ax.annotate(f"{v:.2f}", (b.get_x() + b.get_width() / 2, h),
                ha="center", va="bottom", fontsize=9, fontweight="bold")
ax.set_ylabel("Rate", fontsize=11)
ax.set_ylim(0, 1.12)
ax.set_title("Refusal & RBAC Validation (38 access tests, 10 unanswerable)", fontsize=13, fontweight="bold", color=NAVY, pad=15)
ax.grid(axis="y", linestyle="--", alpha=0.3)
plt.setp(ax.get_xticklabels(), rotation=15, ha="right", fontsize=9)
fig.tight_layout()
_save(fig, "refusal_rbac.png")


# =====================================================================
# 5. SYSTEM ARCHITECTURE DIAGRAM
# =====================================================================
fig, ax = plt.subplots(figsize=(11, 6.5))
ax.set_xlim(0, 11)
ax.set_ylim(0, 6.5)
ax.axis("off")

def box(x, y, w, h, text, color, text_color="white", fontsize=9):
    from matplotlib.patches import FancyBboxPatch
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.08,rounding_size=0.12",
                                facecolor=color, edgecolor="white", linewidth=1.5))
    ax.text(x + w/2, y + h/2, text, ha="center", va="center", fontsize=fontsize,
            color=text_color, fontweight="bold", wrap=True)

def arrow(x1, y1, x2, y2, color="#64748B"):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle="->", color=color, lw=2, mutation_scale=20))

# Top flow
box(0.3, 5.2, 2.2, 0.8, "Employee\nUser", NAVY)
arrow(2.55, 5.6, 2.85, 5.6)
box(3.0, 5.2, 2.4, 0.8, "Streamlit UI /\nMCP Client", PRIMARY)
arrow(5.45, 5.6, 5.75, 5.6)
box(5.9, 5.2, 2.4, 0.8, "Server-Side Auth\n& RBAC Filter", RED)
arrow(8.35, 5.6, 8.65, 5.6)
box(8.8, 5.2, 2.2, 0.8, "Hybrid Retrieval\n(Qdrant + BM25)", TEAL)
arrow(11.05, 5.6, 10.7, 5.6)  # will fix below

# Fix: rerank box
box(8.8, 3.8, 2.0, 0.8, "Cross-Encoder\nReranker", AMBER)
arrow(10.85, 5.2, 10.85, 4.6, TEAL)

box(6.4, 3.8, 2.0, 0.8, "Untrusted Context\nSanitizer", GRAY)
arrow(7.9, 5.2, 8.35, 4.2)

box(4.2, 3.8, 2.0, 0.8, "RBAC + Status Filter\n(en_vigueur)", RED)
arrow(6.0, 5.2, 6.45, 4.2)

box(2.0, 3.8, 2.0, 0.8, "Hybrid Fusion\n(0.65/0.35)", PRIMARY)
arrow(4.05, 5.2, 4.15, 4.2)

box(0.3, 3.8, 1.7, 0.8, "LLM Generation\nGemini / Demo", GREEN)
arrow(2.05, 4.2, 2.15, 4.2)

box(0.3, 2.4, 2.2, 0.8, "Answer +\nInline Citations", GREEN)
arrow(2.55, 2.8, 2.55, 2.8)

box(3.0, 2.4, 2.4, 0.8, "Hash-Chained\nAudit Log", NAVY)
arrow(2.55, 2.8, 2.55, 2.8)

ax.text(5.5, 6.3, "Secure Enterprise Knowledge Assistant — System Architecture",
        ha="center", fontsize=14, fontweight="bold", color=NAVY)
_save(fig, "architecture.png")


# =====================================================================
# 6. RAG PIPELINE DIAGRAM
# =====================================================================
fig, ax = plt.subplots(figsize=(11, 5.5))
ax.set_xlim(0, 11)
ax.set_ylim(0, 5.5)
ax.axis("off")

steps = [
    ("1. Query +\nUser ID", NAVY),
    ("2. RBAC Filter\n+ Status Filter", RED),
    ("3. Hybrid Retrieval\n(Qdrant + BM25)", PRIMARY),
    ("4. Cross-Encoder\nReranker", AMBER),
    ("5. Injection Guard", RED),
    ("6. LLM Generation\n+ Citations", GREEN),
    ("7. Refusal if\nInsufficient", NAVY),
]

x_pos = 0.4
box_w = 1.45
gap = 0.25
for i, (lbl, col) in enumerate(steps):
    box(x_pos, 2.2, box_w, 1.1, lbl, col, fontsize=9)
    if i < len(steps) - 1:
        arrow(x_pos + box_w + 0.02, 2.75, x_pos + box_w + gap - 0.02, 2.75)
    x_pos += box_w + gap

ax.text(5.5, 4.9, "RAG Pipeline — Pre-Retrieval RBAC to Grounded Generation",
        ha="center", fontsize=13, fontweight="bold", color=NAVY)

# Bottom details
box(0.4, 0.5, 5.0, 1.2, "Security invariants:\n• Pre-retrieval RBAC (0 leaks)\n• Status = en_vigueur only\n• Prompt-injection sanitization\n• Server-side role resolution", NAVY, fontsize=8.5)
box(5.6, 0.5, 5.0, 1.2, "Generation safeguards:\n• Inline [DOC_ID VERSION, SXX]\n• Citation precision cross-check\n• Safe refusal on no evidence\n• Demo fallback (no API key)", GREEN, fontsize=8.5)
_save(fig, "rag_pipeline.png")


print("All charts generated in docs/_charts/")
for f in sorted(CHARTS_DIR.iterdir()):
    print(f"  {f.name} ({f.stat().st_size} bytes)")
