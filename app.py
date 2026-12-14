"""
Interface web professionnelle pour le Secure Enterprise Knowledge Assistant.

Lancement :
    streamlit run app.py
"""

import json
import os
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
SCRIPTS_DIR = ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from graph import run_assistant  # noqa: E402
from rag import _load_env  # noqa: E402
from retriever import (  # noqa: E402
    PROCESSED,
    get_user_permissions_data,
    load_users,
    search_for_user,
)

st.set_page_config(
    page_title="NovaTech Knowledge Assistant",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

_load_env()

st.markdown(
    """
    <style>
    .block-container {
        padding-top: 1.8rem;
        padding-bottom: 2rem;
        max-width: 1120px;
    }
    .user-banner {
        background: linear-gradient(135deg, #111827 0%, #1E293B 100%);
        border: 1px solid #334155;
        border-radius: 12px;
        padding: 1rem 1.25rem;
        margin-bottom: 1rem;
    }
    .role-pill {
        display: inline-block;
        padding: 0.2rem 0.65rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
        background: rgba(59, 130, 246, 0.18);
        color: #93C5FD;
        border: 1px solid rgba(59, 130, 246, 0.35);
    }
    .conf-badge {
        display: inline-block;
        padding: 0.12rem 0.5rem;
        border-radius: 6px;
        font-size: 0.72rem;
        font-weight: 600;
        margin-left: 0.4rem;
    }
    .conf-public { background: rgba(16, 185, 129, 0.15); color: #6EE7B7; }
    .conf-restreint { background: rgba(245, 158, 11, 0.15); color: #FCD34D; }
    .conf-conf { background: rgba(239, 68, 68, 0.15); color: #FCA5A5; }
    .source-card {
        background: #0F172A;
        border: 1px solid #1E293B;
        border-radius: 10px;
        padding: 0.85rem 1rem;
        margin-bottom: 0.6rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

SUGGESTED_QUESTIONS = [
    ("📅 Congés annuels (V2)", "How many casual leaves do I get per year?"),
    ("🔒 Objectifs PIP (RH confidentiel)", "How are PIP goals defined?"),
    ("💰 Primes annuelles (Finance restreint)", "When are annual bonuses paid out?"),
    ("❓ Question hors sujet", "Quel est le menu de la cantine la semaine prochaine ?"),
]


def _conf_html(conf: str) -> str:
    if conf == "confidentiel":
        return '<span class="conf-badge conf-conf">Confidentiel</span>'
    if conf == "restreint":
        return '<span class="conf-badge conf-restreint">Restreint</span>'
    return '<span class="conf-badge conf-public">Public interne</span>'


def _render_sources(passages: list[dict], show_scores: bool = False) -> None:
    if not passages:
        return
    with st.expander(f"📚 Sources autorisées consultées ({len(passages)})", expanded=False):
        for p in passages:
            title = p.get("doc_title", p["doc_id"])
            conf_badge = _conf_html(p["confidentiality"])
            score_txt = ""
            if show_scores:
                r_score = f" · rerank {p['rerank_score']:.2f}" if "rerank_score" in p else ""
                score_txt = f" · pertinence {p['retrieval_score']:.2f}{r_score}"
            st.markdown(
                f"""
                <div class="source-card">
                    <div><strong>{p['doc_id']} ({p['version']})</strong> — {title} · <em>{p['section_title']}</em>{conf_badge}</div>
                    <div style="font-size:0.8rem;color:#94A3B8;margin:0.25rem 0 0.45rem 0;">Passage {p['passage_id']}{score_txt}</div>
                    <div style="font-size:0.9rem;color:#E2E8F0;line-height:1.45;">{p['text']}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )


def _ask(user_id: str, prompt: str, use_llm: bool, use_reranker: bool, top_k: int) -> dict:
    if use_llm:
        result = run_assistant(
            user_id=user_id,
            query=prompt,
            top_k=top_k,
            use_reranker=use_reranker,
        )
        return {
            "role": "assistant",
            "answered": result.get("answered", False),
            "content": result.get("answer", ""),
            "refusal_reason": result.get("refusal_reason"),
            "passages": result.get("passages", []),
            "mode": "rag",
        }

    res = search_for_user(
        user_id=user_id,
        query=prompt,
        top_k=top_k,
        use_reranker=use_reranker,
    )
    passages = res["passages"]
    if not passages:
        return {
            "role": "assistant",
            "answered": False,
            "content": "Aucun passage autorisé trouvé pour votre rôle.",
            "passages": [],
            "mode": "search",
        }
    top = passages[0]
    return {
        "role": "assistant",
        "answered": True,
        "content": f"**Meilleur passage trouvé ({top['doc_id']} {top['version']} — {top['section_title']}) :**\n\n{top['text']}",
        "passages": passages,
        "mode": "search",
    }


try:
    users = load_users()
except Exception as exc:
    st.error(f"Impossible de charger synthetic/users.csv : {exc}")
    st.stop()

if "messages_by_user" not in st.session_state:
    st.session_state.messages_by_user = {}
if "pending_prompt" not in st.session_state:
    st.session_state.pending_prompt = None

has_gemini = bool(os.getenv("GEMINI_API_KEY"))

with st.sidebar:
    st.markdown("### 👤 Qui êtes-vous ?")
    user_options = {f"{u['name']} — {u['role']}": uid for uid, u in users.items()}
    selected_label = st.selectbox(
        "Changer de profil pour tester les droits",
        list(user_options.keys()),
    )
    user_id = user_options[selected_label]
    user = users[user_id]

    try:
        perms = get_user_permissions_data(user_id)
        accessible_docs = perms["accessible_documents"]
    except FileNotFoundError:
        accessible_docs = []

    restricted_count = max(0, 17 - len(accessible_docs))
    st.markdown(
        f"""
        <div class="user-banner">
            <div style="font-weight:600;font-size:1rem;margin-bottom:0.35rem;">{user['name']}</div>
            <span class="role-pill">{user['role']}</span>
            <div style="font-size:0.82rem;color:#CBD5E1;margin-top:0.6rem;">
                ✅ <strong>{len(accessible_docs)}</strong> documents accessibles<br/>
                🔒 <strong>{restricted_count}</strong> document(s) masqué(s) par RBAC
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.expander(f"📂 Voir mes documents ({len(accessible_docs)})", expanded=False):
        for d in accessible_docs:
            icon = "🔒" if d["confidentiality"] != "public_interne" else "📄"
            st.markdown(f"{icon} **{d['doc_id']}** ({d['version']}) — {d['title']}")

    if st.button("🗑️ Nouvelle conversation", use_container_width=True):
        st.session_state.messages_by_user[user_id] = []
        st.rerun()

    with st.expander("⚙️ Paramètres avancés", expanded=False):
        use_llm = st.toggle("Réponse intelligente Gemini (RAG)", value=has_gemini, disabled=not has_gemini)
        if not has_gemini:
            st.caption("Ajoutez `GEMINI_API_KEY` dans `.env` pour activer Gemini.")
        use_reranker = st.toggle("Reranker Cross-Encoder", value=True)
        top_k = st.slider("Passages contextuels", min_value=1, max_value=8, value=4)
        show_scores = st.toggle("Afficher les scores techniques", value=False)

st.title("🛡️ NovaTech Knowledge Assistant")
st.caption(
    f"Connecté en tant que **{user['name']}** ({user['role']}) · "
    "Réponses basées uniquement sur les documents autorisés et en vigueur"
)

tab_chat, tab_audit = st.tabs(["💬 Assistant", "📊 Sécurité & Performance"])

with tab_chat:
    st.markdown("**Exemples rapides — cliquez pour tester :**")
    cols = st.columns(len(SUGGESTED_QUESTIONS))
    for col, (label, q_text) in zip(cols, SUGGESTED_QUESTIONS):
        if col.button(label, use_container_width=True):
            st.session_state.pending_prompt = q_text

    history = st.session_state.messages_by_user.setdefault(user_id, [])

    if not history and not st.session_state.pending_prompt:
        st.info(
            "Posez une question ci-dessous ou cliquez sur un exemple ci-dessus. "
            "Essayez de changer de profil dans la barre latérale (**Employee** vs **HR Manager** vs **Finance Manager**) "
            "pour voir le contrôle d'accès en action."
        )

    for msg in history:
        with st.chat_message(msg["role"]):
            if msg["role"] == "assistant" and not msg.get("answered", True):
                st.warning("🔒 Accès refusé ou information absente des documents autorisés")
            st.markdown(msg["content"])
            if msg["role"] == "assistant":
                _render_sources(msg.get("passages", []), show_scores=show_scores)

    typed_prompt = st.chat_input("Posez votre question sur les politiques RH, Finance ou IT...")
    prompt = typed_prompt or st.session_state.pending_prompt
    st.session_state.pending_prompt = None

    if prompt:
        history.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            with st.spinner("Recherche sécurisée et rédaction de la réponse..."):
                try:
                    reply = _ask(
                        user_id=user_id,
                        prompt=prompt,
                        use_llm=use_llm,
                        use_reranker=use_reranker,
                        top_k=top_k,
                    )
                except Exception as exc:
                    reply = {
                        "role": "assistant",
                        "answered": False,
                        "content": f"Une erreur est survenue : {exc}",
                        "passages": [],
                    }

            if not reply.get("answered", True):
                st.warning("🔒 Accès refusé ou information absente des documents autorisés")
            st.markdown(reply["content"])
            _render_sources(reply.get("passages", []), show_scores=show_scores)

        history.append(reply)

with tab_audit:
    st.subheader("Matrice d'accès par document (RBAC)")
    meta_path = PROCESSED / "metadata.csv"
    if meta_path.exists():
        meta = pd.read_csv(meta_path)[
            ["doc_id", "title", "department", "version", "confidentialite", "roles_autorises"]
        ].rename(
            columns={
                "doc_id": "Document",
                "title": "Titre",
                "department": "Département",
                "version": "Version",
                "confidentialite": "Confidentialité",
                "roles_autorises": "Rôles autorisés",
            }
        )
        st.dataframe(meta, use_container_width=True, hide_index=True)

    report_path = ROOT / "data" / "eval" / "e2e_report.json"
    if report_path.exists():
        st.subheader("Résultats d'évaluation du système")
        report = json.loads(report_path.read_text(encoding="utf-8"))
        rerank_m = report.get("test_split_with_reranker", {})
        acc_m = report.get("access_tests", {})
        ver_m = report.get("version_tests", {})

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Fuites RBAC", str(acc_m.get("leaks", 0)), "0 toléré")
        c2.metric("Tests d'accès", f"{acc_m.get('retrieval_ok', 0)}/{acc_m.get('total', 0)}")
        c3.metric("Documents V2 en tête", f"{ver_m.get('top1_v2', 0)}/{ver_m.get('total', 0)}")
        c4.metric(
            "Précision Top-1 (Reranker)",
            f"{rerank_m.get('recall@1_passage', 0) * 100:.1f}%",
            f"+{(rerank_m.get('recall@1_passage', 0) - report.get('test_split_retriever_only', {}).get('recall@1_passage', 0)) * 100:.1f}% vs baseline",
        )
