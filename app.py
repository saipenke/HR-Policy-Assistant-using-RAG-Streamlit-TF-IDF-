"""
HR Policy Assistant — Streamlit App
Run:  streamlit run app.py
"""

import os
import streamlit as st
from rag import HRRetriever, generate_answer

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="HR Policy Assistant",
    page_icon="🏢",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Serif+Display&family=DM+Sans:wght@300;400;500;600&display=swap');

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}

/* ── Header banner ── */
.hr-header {
    background: linear-gradient(135deg, #1A1714 0%, #2D3748 100%);
    color: white;
    padding: 2rem 2.5rem;
    border-radius: 16px;
    margin-bottom: 2rem;
    display: flex;
    align-items: center;
    gap: 1.2rem;
}
.hr-header h1 {
    font-family: 'DM Serif Display', serif;
    font-size: 1.9rem;
    font-weight: 400;
    margin: 0;
    letter-spacing: -0.5px;
}
.hr-header p { margin: 0.3rem 0 0; color: #AAA; font-size: 0.88rem; }

/* ── Answer card ── */
.answer-card {
    background: #F8F7F4;
    border-left: 4px solid #2D5BE3;
    border-radius: 0 12px 12px 0;
    padding: 1.2rem 1.5rem;
    font-size: 1.02rem;
    line-height: 1.75;
    color: #1A1714;
    margin: 1rem 0;
}

/* ── Source tag ── */
.source-tag {
    display: inline-block;
    background: #EEF2FD;
    color: #2D5BE3;
    border: 1px solid #C5D5FB;
    border-radius: 20px;
    padding: 3px 12px;
    font-size: 0.78rem;
    font-weight: 600;
    margin: 3px 4px 3px 0;
}

/* ── Confidence bar ── */
.conf-row {
    display: flex; align-items: center; gap: 10px;
    margin: 0.6rem 0 1.2rem;
    font-size: 0.82rem; color: #7A7570;
}
.conf-bar-wrap {
    flex: 1; background: #E8E4DE; border-radius: 99px; height: 6px;
}
.conf-bar {
    height: 6px; border-radius: 99px;
    background: linear-gradient(90deg, #2D5BE3, #5B8AF5);
}

/* ── Chunk detail row ── */
.chunk-row {
    display: flex; justify-content: space-between; align-items: center;
    padding: 8px 12px;
    background: #F5F2ED;
    border-radius: 8px;
    margin-bottom: 6px;
    font-size: 0.82rem;
}
.chunk-score { color: #1A7F5A; font-weight: 700; }

/* ── Stat box ── */
.stat-box {
    background: #F5F2ED;
    border-radius: 12px;
    padding: 1rem;
    text-align: center;
    margin-bottom: 0.8rem;
}
.stat-num {
    font-family: 'DM Serif Display', serif;
    font-size: 2rem;
    color: #1A1714;
    line-height: 1;
}
.stat-lbl { font-size: 0.75rem; color: #7A7570; margin-top: 4px; }

/* ── Sample pill button override ── */
div[data-testid="column"] button {
    border-radius: 20px !important;
    font-size: 0.8rem !important;
    padding: 0.3rem 1rem !important;
    background: #EEF2FD !important;
    color: #2D5BE3 !important;
    border: 1px solid #C5D5FB !important;
}
div[data-testid="column"] button:hover {
    background: #dde8fd !important;
}

/* Hide streamlit branding */
#MainMenu {visibility: hidden;}
footer {visibility: hidden;}
</style>
""", unsafe_allow_html=True)


# ── Load retriever (cached across reruns) ─────────────────────────────────────
BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
STORE_FILE = os.path.join(BASE_DIR, "vector_store.pkl")

@st.cache_resource(show_spinner="Loading HR policy knowledge base…")
def load_retriever():
    return HRRetriever()

# Check vector store exists
if not os.path.exists(STORE_FILE):
    st.error("⚠️  **vector_store.pkl not found.**  "
             "Please run `python ingest.py` first, then refresh this page.")
    st.stop()

retriever = load_retriever()


# ── Header ────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="hr-header">
  <span style="font-size:2.4rem">🏢</span>
  <div>
    <h1>HR Policy Assistant</h1>
    <p>Retrieval Augmented Generation · 30 Company Policies · Ask anything about HR</p>
  </div>
</div>
""", unsafe_allow_html=True)


# ── Layout: main | sidebar ────────────────────────────────────────────────────
col_main, col_side = st.columns([2.2, 1], gap="large")

# ════════════════════════════ SIDEBAR ════════════════════════════
with col_side:
    st.markdown("### 📊 System Info")
    s1, s2 = st.columns(2)
    with s1:
        st.markdown(f'<div class="stat-box"><div class="stat-num">30</div><div class="stat-lbl">Policies</div></div>', unsafe_allow_html=True)
    with s2:
        st.markdown(f'<div class="stat-box"><div class="stat-num">{retriever.total_chunks}</div><div class="stat-lbl">Chunks</div></div>', unsafe_allow_html=True)
    s3, s4 = st.columns(2)
    with s3:
        st.markdown(f'<div class="stat-box"><div class="stat-num">642</div><div class="stat-lbl">Vocab</div></div>', unsafe_allow_html=True)
    with s4:
        st.markdown(f'<div class="stat-box"><div class="stat-num">Top‑3</div><div class="stat-lbl">Retrieval</div></div>', unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("### 📄 Loaded Policies")
    for title in retriever.all_titles:
        st.markdown(f"<div style='font-size:0.8rem;color:#7A7570;padding:4px 0;border-bottom:1px solid #E8E4DE'>● {title}</div>", unsafe_allow_html=True)


# ════════════════════════════ MAIN PANEL ════════════════════════════
with col_main:
    st.markdown("### 💬 Ask a Policy Question")

    # ── Sample questions ──
    SAMPLES = [
        "How many annual leave days?",
        "Can I work from home?",
        "What are office hours?",
        "Notice period for resignation?",
        "Travel reimbursement deadline?",
        "Maternity leave entitlement?",
    ]

    st.markdown("**Quick questions — click to fill:**")
    r1 = st.columns(3)
    r2 = st.columns(3)

    # Store clicked sample in session state
    if "prefill" not in st.session_state:
        st.session_state.prefill = ""

    for i, sample in enumerate(SAMPLES):
        col = r1[i] if i < 3 else r2[i - 3]
        with col:
            if st.button(sample, key=f"sample_{i}"):
                st.session_state.prefill = sample

    st.markdown("")

    # ── Text input ──
    question = st.text_area(
        "Your question",
        value=st.session_state.prefill,
        placeholder="e.g. How many sick leave days do I get without a medical certificate?",
        height=110,
        label_visibility="collapsed",
    )

    submitted = st.button("🔍  Search Policies", type="primary", use_container_width=True)

    # ── Result ──
    if submitted:
        q = question.strip()
        if not q:
            st.warning("Please type a question before searching.")
        else:
            with st.spinner("Retrieving relevant policies…"):
                retrieved = retriever.retrieve(q)
                result    = generate_answer(q, retrieved)

            # Confidence bar
            conf = result["confidence"]
            bar_color = "#2D5BE3" if conf >= 40 else "#F59E0B"
            st.markdown(f"""
            <div class="conf-row">
              <span>Match confidence</span>
              <div class="conf-bar-wrap">
                <div class="conf-bar" style="width:{min(conf,100)}%;background:{bar_color}"></div>
              </div>
              <span><b>{conf}%</b></span>
            </div>
            """, unsafe_allow_html=True)

            # Answer
            st.markdown("**Answer**")
            st.markdown(f'<div class="answer-card">{result["answer"]}</div>', unsafe_allow_html=True)

            # Sources
            if result["sources"]:
                tags = "".join(f'<span class="source-tag">📄 {s}</span>' for s in result["sources"])
                st.markdown(f"<div style='margin-top:0.6rem'>{tags}</div>", unsafe_allow_html=True)

            # Retrieved chunks expander
            st.markdown("")
            with st.expander("🔎 View retrieved chunks"):
                for chunk in result["retrieved"]:
                    score_pct = round(chunk["score"] * 100, 1)
                    st.markdown(f"""
                    <div class="chunk-row">
                      <span>{chunk['title']}</span>
                      <span class="chunk-score">{score_pct}% match</span>
                    </div>
                    """, unsafe_allow_html=True)
                    st.caption(chunk["text"])
                    st.markdown("")

    elif not submitted and st.session_state.prefill:
        # Auto-clear prefill after it's been placed in the box
        st.session_state.prefill = ""
