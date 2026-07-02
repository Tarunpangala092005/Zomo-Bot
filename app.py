import html
import json
import streamlit as st
import pandas as pd
from dotenv import load_dotenv
import os

from rag_pipeline import build_rag_chain, get_similar_tickets

# ── Env ───────────────────────────────────────────────────────────────────────
load_dotenv()   # FIX: reads from .env (dot-prefixed file in project root)
_ENV_KEY = os.getenv("GOOGLE_API_KEY", "")

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="ZomoBot – AI Support Agent",
    page_icon="🍔",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── CSS ───────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Syne:wght@400;600;700;800&family=DM+Sans:ital,wght@0,300;0,400;0,500;1,300&display=swap');

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
    background-color: #f0f4ff;
    color: #0d1b3e;
}
.stApp { background: linear-gradient(135deg, #e8eeff 0%, #f0f4ff 50%, #dce8ff 100%); }
#MainMenu, footer, header { visibility: hidden; }
.block-container { padding-top: 1.5rem; }

[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0d2f6e 0%, #0a1f4d 100%);
    border-right: 1px solid #1a3a80;
}
[data-testid="stSidebar"] .stMarkdown,
[data-testid="stSidebar"] .stMarkdown p,
[data-testid="stSidebar"] label { color: #c8d8f8 !important; }
[data-testid="stSidebar"] .stMarkdown h1,
[data-testid="stSidebar"] .stMarkdown h2,
[data-testid="stSidebar"] .stMarkdown h3 {
    font-family: 'Syne', sans-serif; color: #ffffff !important;
}
[data-testid="stSidebar"] hr { border-color: #1a3a80; }

.hero-header {
    background: linear-gradient(135deg, #1a56db 0%, #1e40af 40%, #1e3a8a 100%);
    border-radius: 16px; padding: 24px 32px; margin-bottom: 20px;
    position: relative; overflow: hidden;
    box-shadow: 0 4px 24px rgba(26,86,219,0.25);
}
.hero-header::before {
    content: '🍔'; position: absolute; right: 24px; top: 50%;
    transform: translateY(-50%); font-size: 64px; opacity: 0.15;
}
.hero-header h1 {
    font-family: 'Syne', sans-serif; font-size: 2rem;
    font-weight: 800; color: white; margin: 0;
}
.hero-header p { color: rgba(255,255,255,0.82); margin: 4px 0 0 0; font-size: 0.95rem; }

.chat-container {
    background: #ffffff; border: 1px solid #c7d7f5; border-radius: 16px;
    padding: 20px; min-height: 400px; max-height: 500px;
    overflow-y: auto; margin-bottom: 16px;
    box-shadow: 0 2px 12px rgba(26,86,219,0.07);
}
.msg-user { display: flex; justify-content: flex-end; margin: 10px 0; }
.msg-user .bubble {
    background: linear-gradient(135deg, #1a56db, #1e40af); color: white;
    padding: 12px 16px; border-radius: 18px 18px 4px 18px;
    max-width: 70%; font-size: 0.92rem;
    box-shadow: 0 2px 8px rgba(26,86,219,0.25);
}
.msg-bot { display: flex; justify-content: flex-start; margin: 10px 0; gap: 10px; }
.bot-avatar {
    width: 32px; height: 32px;
    background: linear-gradient(135deg, #1a56db, #1e3a8a);
    border-radius: 50%; display: flex; align-items: center;
    justify-content: center; font-size: 16px; flex-shrink: 0;
}
.msg-bot .bubble {
    background: #f0f4ff; border: 1px solid #c7d7f5; color: #0d1b3e;
    padding: 12px 16px; border-radius: 18px 18px 18px 4px; max-width: 70%;
}

.priority-badge {
    display: inline-block; padding: 2px 10px; border-radius: 99px;
    font-size: 0.75rem; font-weight: 600; margin-left: 8px;
}
.badge-l1 { background: #e8f5e9; color: #2e7d32; border: 1px solid #a5d6a7; }
.badge-l2 { background: #ffebee; color: #c62828; border: 1px solid #ef9a9a; }

.source-card {
    background: #f8faff; border: 1px solid #c7d7f5;
    border-left: 3px solid #1a56db; border-radius: 8px;
    padding: 10px 14px; margin: 6px 0; font-size: 0.82rem;
}
.source-card .src-id { color: #1a56db; font-weight: 600; }
.similarity-badge {
    float: right; background: #e8f5e9; color: #2e7d32;
    border: 1px solid #a5d6a7; border-radius: 99px;
    padding: 1px 8px; font-size: 0.72rem; font-weight: 600;
}

.stat-card {
    background: #ffffff; border: 1px solid #c7d7f5; border-radius: 12px;
    padding: 16px; text-align: center;
    box-shadow: 0 2px 8px rgba(26,86,219,0.07);
}
.stat-card .stat-num {
    font-family: 'Syne', sans-serif; font-size: 1.8rem;
    font-weight: 800; color: #1a56db;
}
.stat-card .stat-label { font-size: 0.78rem; color: #6b8ccc; }

.cat-pill {
    display: inline-block; background: rgba(255,255,255,0.12);
    border: 1px solid rgba(255,255,255,0.2); border-radius: 99px;
    padding: 4px 12px; font-size: 0.78rem; color: #c8d8f8; margin: 3px;
}
.api-status {
    background: rgba(255,255,255,0.1); border: 1px solid rgba(255,255,255,0.2);
    border-radius: 8px; padding: 10px 14px; font-size: 0.83rem; color: #c8d8f8;
}
.api-status.ok  { border-left: 3px solid #4caf50; }
.api-status.err { border-left: 3px solid #ef5350; }

.feedback-row { display: flex; gap: 6px; margin-top: 6px; }
</style>
""", unsafe_allow_html=True)


# ── Session state ─────────────────────────────────────────────────────────────
def _init_state():
    defaults = {
        "messages": [],
        "quick_query": "",
        "auto_send": False,        # FIX: flag to auto-send quick queries
        "last_sources": [],
        "last_scores": [],
        "feedback": {},
        "api_key": _ENV_KEY,
        "loaded_api_key": "",      # tracks which key the pipeline was built with
        "sending": False,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

_init_state()


# ── Helpers ───────────────────────────────────────────────────────────────────
def _export_chat() -> str:
    return json.dumps(st.session_state.messages, indent=2, ensure_ascii=False)


def _record_feedback(msg_idx: int, value: str):
    st.session_state.feedback[msg_idx] = value
    try:
        import csv, pathlib
        path = pathlib.Path("feedback.csv")
        write_header = not path.exists()
        with open(path, "a", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            if write_header:
                w.writerow(["msg_idx", "feedback", "query", "response"])
            # Use enumerate instead of .index() to handle duplicate messages correctly
            user_msg = next(
                (m["content"] for i, m in enumerate(st.session_state.messages)
                 if i == msg_idx - 1), ""
            )
            bot_msg = (
                st.session_state.messages[msg_idx]["content"]
                if msg_idx < len(st.session_state.messages) else ""
            )
            w.writerow([msg_idx, value, user_msg, bot_msg])
    except Exception:
        pass


def _run_rag_query(user_input: str):
    """Core RAG invocation — separated for reuse by both Send button and auto-send."""
    chain = st.session_state.rag_chain
    vectorstore = st.session_state.vectorstore

    scored = get_similar_tickets(vectorstore, user_input, k=3)
    st.session_state.last_sources = [d for d, _ in scored]
    st.session_state.last_scores = [s for _, s in scored]

    result = chain.invoke({"input": user_input})
    answer = result.get("answer", "")

    if not answer.strip():
        answer = (
            "I couldn't find a close match in our ticket history for your query. "
            "Let me escalate this to a human agent who can assist you further. "
            "Is there anything else I can help you with? 😊"
        )
    return answer


# ── Load CSV independently of API key (for dataset tab) ──────────────────────
@st.cache_data
def _load_csv_only():
    try:
        df = pd.read_csv("support_tickets.csv")
        df.columns = df.columns.str.strip()
        return df
    except Exception:
        return None


_standalone_df = _load_csv_only()

# FIX: warn clearly in sidebar if CSV is missing instead of silent degradation
if _standalone_df is None:
    st.sidebar.warning("⚠️ support_tickets.csv not found. Place it in the same folder as app.py.")


# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🍔 ZomoBot")
    st.markdown("*AI-Powered Support Agent*")
    st.markdown("---")

    if _ENV_KEY:
        st.markdown('<div class="api-status ok">🔒 Gemini API key loaded from .env</div>', unsafe_allow_html=True)
        st.session_state.api_key = _ENV_KEY
    else:
        key_input = st.text_input(
            "Gemini API Key",
            type="password",
            placeholder="AIza...",
            value=st.session_state.api_key,
            help="Get yours at https://aistudio.google.com/app/apikey",
        )
        if key_input:
            # If the key changed, invalidate the cached pipeline
            if key_input != st.session_state.api_key:
                for k in ("rag_chain", "vectorstore", "dataframe"):
                    st.session_state.pop(k, None)
                st.session_state.loaded_api_key = ""
            st.session_state.api_key = key_input
            st.markdown('<div class="api-status ok">🔒 API key set for this session</div>', unsafe_allow_html=True)
        else:
            st.markdown('<div class="api-status err">⚠️ Enter your Gemini API key above</div>', unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("### 📋 Quick issues")
    quick_queries = [
        "My order was not delivered but I was charged",
        "I want a refund for wrong food",
        "App is crashing when I try to order",
        "Payment failed but money was deducted",
    ]
    for q in quick_queries:
        if st.button(q, key=f"quick_{hash(q)}", use_container_width=True):
            # FIX: set auto_send flag so the query fires immediately without manual Send click
            st.session_state.quick_query = q
            st.session_state.auto_send = True
            st.rerun()

    st.markdown("---")
    st.markdown("### 🏷️ Categories")
    if _standalone_df is not None:
        cats = sorted(_standalone_df["category"].unique().tolist())
    else:
        cats = ["Refund", "Delivery", "Food Quality", "Payment", "Account", "Restaurant", "App Issues"]
    for c in cats:
        st.markdown(f'<span class="cat-pill">📌 {c}</span>', unsafe_allow_html=True)

    st.markdown("---")
    if st.session_state.messages:
        st.download_button(
            "⬇️ Export chat",
            data=_export_chat(),
            file_name="zomobot_chat.json",
            mime="application/json",
            use_container_width=True,
        )


# ── Hero ──────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="hero-header">
    <h1>ZomoBot — AI Support Agent</h1>
    <p>Real semantic search · FAISS + Google Embeddings · Gemini 2.5 Flash · 200 tickets indexed</p>
</div>
""", unsafe_allow_html=True)

# ── Stat cards (dynamic category count) ──────────────────────────────────────
c1, c2, c3, c4 = st.columns(4)
_num_cats = len(_standalone_df["category"].unique()) if _standalone_df is not None else "—"
_num_tickets = len(_standalone_df) if _standalone_df is not None else 200
with c1: st.markdown(f'<div class="stat-card"><div class="stat-num">{_num_tickets}</div><div class="stat-label">Indexed tickets</div></div>', unsafe_allow_html=True)
with c2: st.markdown(f'<div class="stat-card"><div class="stat-num">{_num_cats}</div><div class="stat-label">Issue categories</div></div>', unsafe_allow_html=True)
with c3: st.markdown('<div class="stat-card"><div class="stat-num">FAISS</div><div class="stat-label">Vector store</div></div>', unsafe_allow_html=True)
with c4: st.markdown('<div class="stat-card"><div class="stat-num">Gemini 2.5</div><div class="stat-label">Inference engine</div></div>', unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# ── Build RAG chain (rebuild only when API key changes) ───────────────────────
cached_df = None
if st.session_state.api_key:
    try:
        key_changed = st.session_state.api_key != st.session_state.get("loaded_api_key", "")
        if "rag_chain" not in st.session_state or key_changed:
            with st.spinner("Building FAISS index... Embedding 200 tickets in batches (free-tier: ~2 min). Please wait."):
                chain, vectorstore, df = build_rag_chain(st.session_state.api_key)
                st.session_state.rag_chain = chain
                st.session_state.vectorstore = vectorstore
                st.session_state.dataframe = df
                st.session_state.loaded_api_key = st.session_state.api_key
        cached_df = st.session_state.dataframe
    except Exception as e:
        st.error(f"Initialization Failed: {e}")

# ── Tabs ──────────────────────────────────────────────────────────────────────
tab1, tab2 = st.tabs(["💬 Chat support", "📊 Dataset explorer"])

with tab1:
    # Chat window
    chat_html = '<div class="chat-container">'
    if not st.session_state.messages:
        chat_html += """
        <div style="text-align:center;padding:40px 20px;color:#6b8ccc;">
            <div style="font-size:48px;margin-bottom:12px;">🍔</div>
            <p><strong style="color:#0d1b3e;">Hi! I'm ZomoBot.</strong><br>
            Describe your issue below and I'll find the best resolution from our ticket history.</p>
        </div>"""
    else:
        for i, msg in enumerate(st.session_state.messages):
            if msg["role"] == "user":
                # Escape HTML to prevent XSS from user input
                safe_content = html.escape(msg["content"])
                chat_html += f'<div class="msg-user"><div class="bubble">{safe_content}</div></div>'
            else:
                fb = st.session_state.feedback.get(i, "")
                fb_html = ""
                if fb == "up":
                    fb_html = '<span style="font-size:0.75rem;color:#2e7d32;">👍 Helpful</span>'
                elif fb == "down":
                    fb_html = '<span style="font-size:0.75rem;color:#c62828;">👎 Not helpful</span>'
                # FIX: escape bot content too — prevents prompt-injection XSS
                safe_bot_content = html.escape(msg["content"])
                chat_html += (
                    f'<div class="msg-bot"><div class="bot-avatar">🤖</div>'
                    f'<div><div class="bubble">{safe_bot_content}</div>{fb_html}</div></div>'
                )
    chat_html += "</div>"
    st.markdown(chat_html, unsafe_allow_html=True)

    # Feedback buttons for last bot message
    bot_indices = [i for i, m in enumerate(st.session_state.messages) if m["role"] == "assistant"]
    if bot_indices:
        last_bot_idx = bot_indices[-1]
        if last_bot_idx not in st.session_state.feedback:
            fb_col1, fb_col2, fb_col3 = st.columns([1, 1, 8])
            with fb_col1:
                if st.button("👍", key="fb_up", help="This was helpful"):
                    _record_feedback(last_bot_idx, "up")
                    st.rerun()
            with fb_col2:
                if st.button("👎", key="fb_down", help="Not helpful"):
                    _record_feedback(last_bot_idx, "down")
                    st.rerun()

    # Source documents expander
    if st.session_state.last_sources:
        with st.expander("🔍 Retrieved source tickets (semantic similarity match)", expanded=False):
            for doc, score in zip(st.session_state.last_sources, st.session_state.last_scores):
                m = doc.metadata
                badge_cls = "badge-l2" if m.get("priority") == "L2" else "badge-l1"
                # FIX: labelled as "semantic similarity" — more accurate than "confidence match"
                pct = f"{score * 100:.1f}%"
                st.markdown(f"""
                <div class="source-card">
                    <span class="src-id">{html.escape(m.get('ticket_id','—'))} · {html.escape(m.get('category','—'))}</span>
                    <span class="priority-badge {badge_cls}">{html.escape(m.get('priority','—'))}</span>
                    <span class="similarity-badge">semantic similarity {pct}</span>
                    <div style="color:#4b6cb7;margin-top:4px;font-size:0.8rem;">
                        Q: {html.escape(m.get('query',''))}
                    </div>
                    <div style="color:#555;margin-top:2px;font-size:0.78rem;">
                        Status: {html.escape(m.get('status','—'))} · Rating: {html.escape(m.get('rating','—'))}/5
                    </div>
                </div>""", unsafe_allow_html=True)

    # Input row
    col_input, col_btn, col_clear = st.columns([6, 1, 1])
    with col_input:
        current = st.session_state.quick_query or ""
        user_input = st.text_input(
            "Message",
            value=current,
            placeholder="Describe your issue...",
            label_visibility="collapsed",
            disabled=st.session_state.sending,
        )
    with col_btn:
        send = st.button("Send 🚀", use_container_width=True, disabled=st.session_state.sending)
    with col_clear:
        if st.button("Clear 🗑️", use_container_width=True):
            st.session_state.messages = []
            st.session_state.last_sources = []
            st.session_state.last_scores = []
            st.session_state.feedback = {}
            st.session_state.quick_query = ""
            st.session_state.auto_send = False
            st.rerun()

    # FIX: auto_send flag triggers send automatically for quick queries
    should_send = send or st.session_state.get("auto_send", False)

    if should_send and user_input.strip():
        # Reset auto_send flag immediately so it doesn't loop
        st.session_state.auto_send = False

        if not st.session_state.api_key:
            st.error("Please enter your Gemini API key in the sidebar.")
        elif "rag_chain" not in st.session_state:
            st.error("RAG engine pipeline is not fully loaded yet. Please verify your API token.")
        else:
            st.session_state.messages.append({"role": "user", "content": user_input})
            st.session_state.quick_query = ""
            st.session_state.sending = True

            with st.spinner("Searching past tickets semantically..."):
                try:
                    answer = _run_rag_query(user_input)
                    st.session_state.messages.append({"role": "assistant", "content": answer})
                except Exception as e:
                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": f"Something went wrong on my end: {html.escape(str(e)[:200])}. Please try again or check your API key.",
                    })
                finally:
                    st.session_state.sending = False

            st.rerun()


with tab2:
    st.markdown("### 📊 Dataset explorer")
    # Use standalone CSV load — no API key required for browsing data
    display_df = cached_df if cached_df is not None else _standalone_df
    if display_df is None:
        st.info("Could not load support_tickets.csv. Make sure the file is in the same directory as app.py.")
    else:
        try:
            col_a, col_b = st.columns([2, 1])
            with col_a:
                cat_filter = st.selectbox(
                    "Filter by category",
                    ["All"] + sorted(display_df["category"].unique().tolist()),
                )
            with col_b:
                pri_filter = st.selectbox(
                    "Filter by priority",
                    ["All", "L1", "L2"],
                )

            filtered = display_df.copy()
            if cat_filter != "All":
                filtered = filtered[filtered["category"] == cat_filter]
            if pri_filter != "All":
                filtered = filtered[filtered["priority"] == pri_filter]

            st.caption(f"Showing {len(filtered)} of {len(display_df)} tickets")
            st.dataframe(filtered, use_container_width=True, height=320)

            col_c, col_d = st.columns(2)
            with col_c:
                st.markdown("**Tickets by category**")
                st.bar_chart(display_df["category"].value_counts())
            with col_d:
                st.markdown("**Tickets by priority**")
                st.bar_chart(display_df["priority"].value_counts())

        except Exception as e:
            st.error(f"Error loading dataset: {e}")