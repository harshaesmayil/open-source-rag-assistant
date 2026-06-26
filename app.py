import streamlit as st
import json
from rag import load_pdf, chunk_text, build_index, search
from evaluate import get_answer, estimate_cost, relevance_score, groundedness_check, hallucination_check
from guardrails import validate_input, build_context, log_query

st.set_page_config(page_title="Apple 10-K RAG Assistant", layout="wide")

st.markdown("""
    <style>
    .main { background-color: #0f1117; }
    .block-container { padding-top: 2rem; }
    .stTextInput > div > div > input {
        background-color: #1e2130;
        color: white;
        border: 1px solid #4a90d9;
        border-radius: 8px;
        padding: 10px;
    }
    .stButton > button {
        background-color: #4a90d9;
        color: white;
        border: none;
        border-radius: 8px;
        padding: 8px 20px;
        font-weight: bold;
    }
    .stButton > button:hover {
        background-color: #357abd;
    }
    .answer-box {
        background-color: #1e2130;
        border-left: 4px solid #4a90d9;
        padding: 15px;
        border-radius: 8px;
        margin: 10px 0;
        color: white;
    }
    .question-box {
        background-color: #1a1f2e;
        border-left: 4px solid #f0a500;
        padding: 10px 15px;
        border-radius: 8px;
        margin: 10px 0;
        color: #f0a500;
        font-weight: bold;
    }
    .source-box {
        background-color: #161b27;
        border: 1px solid #2d3450;
        padding: 8px 12px;
        border-radius: 6px;
        margin: 4px 0;
        color: #aab4d4;
        font-size: 0.9em;
    }
    </style>
""", unsafe_allow_html=True)

st.markdown("<h1 style='color:#4a90d9;'>🍎 Apple 10-K Financial Assistant</h1>", unsafe_allow_html=True)
st.markdown("<p style='color:#aab4d4;'>Ask questions about Apple's 2024 annual report powered by RAG + Qwen.</p>", unsafe_allow_html=True)

@st.cache_resource
def setup():
    pages = load_pdf("data/Apple-10-Q4-2024.pdf")
    chunks = chunk_text(pages)
    index, embeddings = build_index(chunks)
    return chunks, index

chunks, index = setup()

if "history" not in st.session_state:
    st.session_state.history = []
if "log" not in st.session_state:
    st.session_state.log = []

st.success("Document loaded and indexed. Ask your question below.")

question = st.text_input("Your question:", placeholder="e.g. What was Apple's net income in 2024?")

col_ask, col_clear = st.columns([1, 5])
with col_ask:
    ask_clicked = st.button("Ask", key="ask_btn")
with col_clear:
    if st.button("Clear History", key="clear_btn"):
        st.session_state.history = []
        st.session_state.log = []
        st.rerun()

if ask_clicked:
    valid, message = validate_input(question)
    if not valid:
        st.error(f"🚫 {message}")
    else:
        with st.spinner("Searching and generating answer..."):
            results = search(question, index, chunks)
            context = build_context(results)
            answer, latency = get_answer(question, context)
            total_tokens, cost = estimate_cost(context, answer)
            groundedness = groundedness_check(answer, results)
            flagged = hallucination_check(answer, results)
            relevance = relevance_score(results)
            entry = log_query(question, answer, latency, total_tokens, cost, groundedness)
            st.session_state.log.append(entry)

        st.session_state.history.append({
            "question": question,
            "answer": answer,
            "latency": latency,
            "cost": cost,
            "groundedness": groundedness,
            "flagged": flagged,
            "relevance": relevance,
            "sources": results
        })

if st.session_state.history:
    st.markdown("<h3 style='color:#4a90d9; margin-top:2rem;'>Conversation History</h3>", unsafe_allow_html=True)
    for i, item in enumerate(reversed(st.session_state.history)):
        st.markdown(f"<div class='question-box'>Q: {item['question']}</div>", unsafe_allow_html=True)
        st.markdown(f"<div class='answer-box'>{item['answer']}</div>", unsafe_allow_html=True)

        st.markdown("<p style='color:#aab4d4; margin-top:10px;'>Sources:</p>", unsafe_allow_html=True)
        for r in item["sources"]:
            st.markdown(f"<div class='source-box'>📄 Page {r['page']} — distance: {r['distance']:.2f}</div>", unsafe_allow_html=True)

        if item["flagged"]:
            st.warning("⚠️ Potentially unsupported sentences detected")
            for s in item["flagged"]:
                st.write(f"- {s}")
        else:
            st.success("✅ No hallucinations detected")

        st.markdown("<hr style='border-color:#2d3450;'>", unsafe_allow_html=True)

with st.sidebar:
    st.markdown("<h2 style='color:#4a90d9;'>Evaluation Metrics</h2>", unsafe_allow_html=True)
    if st.session_state.history:
        latest = st.session_state.history[-1]
        st.metric("⏱ Latency", f"{latest['latency']}s")
        st.metric("🎯 Groundedness", f"{latest['groundedness']}")
        st.metric("💰 Est. Cost", f"${latest['cost']:.6f}")

        st.markdown("<h4 style='color:#aab4d4; margin-top:1rem;'>Relevance Scores</h4>", unsafe_allow_html=True)
        for r in latest["relevance"]:
            st.write(f"📄 Page {r['page']} | Score: {r['score']}")

    st.markdown("---")
    if st.session_state.log:
        log_json = json.dumps(st.session_state.log, indent=2)
        st.download_button(
            label="⬇️ Download Query Log",
            data=log_json,
            file_name="query_log.json",
            mime="application/json"
        )