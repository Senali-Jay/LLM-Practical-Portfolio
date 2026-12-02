import html

import streamlit as st

from corrective_rag import Config, run_baseline, run_corrective_rag
from ingest import ingest_pdf, list_documents
from rag_pipeline import build_messages, retrieve, stream_answer

st.set_page_config(
    page_title="University AI Assistant",
    page_icon="🎓",
    layout="centered",
    initial_sidebar_state="expanded",
)

MODE_CORRECTIVE = "Corrective RAG (Group 3)"
MODE_RERANK = "Reranked RAG"
MODE_BASIC = "Basic RAG (baseline)"

# ---------- Navy ChatGPT-style theme ----------
st.markdown(
    """
<style>
    .stApp { background: #0B1426; }

    #MainMenu, footer { visibility: hidden; }
    [data-testid="stToolbar"] { display: flex !important; }

    [data-testid="stSidebarCollapsedControl"],
    [data-testid="collapsedControl"],
    [data-testid="stExpandSidebarButton"] {
        display: flex !important;
        visibility: visible !important;
        opacity: 1 !important;
}
    header[data-testid="stHeader"] { background: transparent; }

    .block-container,
    [data-testid="stMainBlockContainer"],
    [data-testid="stBottomBlockContainer"] {
        max-width: 820px;
    }
    .block-container { padding-top: 2rem; padding-bottom: 7rem; }

    [data-testid="stSidebar"] {
        background: #081020;
        border-right: 1px solid #16264A;
    }

    [data-testid="stChatMessage"] {
        background: transparent;
        padding: 0.5rem 0;
    }

    .user-row { display: flex; justify-content: flex-end; margin: 0.8rem 0; }
    .user-bubble {
        background: #1B2D55;
        color: #E6EDF7;
        padding: 0.7rem 1.1rem;
        border-radius: 18px 18px 4px 18px;
        max-width: 80%;
        line-height: 1.55;
    }

    [data-testid="stChatInput"] {
        border-radius: 26px;
        border: 1px solid #25375F;
        background: #101C36;
    }

    .hero { text-align: center; margin-top: 18vh; }
    .hero h1 { font-size: 2.1rem; color: #E6EDF7; margin-bottom: 0.3rem; }
    .hero p { color: #8FA3C7; }

    .src-title { font-weight: 600; color: #E6EDF7; }
    .src-meta { color: #8FA3C7; font-size: 0.85rem; }
</style>
""",
    unsafe_allow_html=True,
)


def display_name(path):
    """Remove the hash prefix that ingest.py adds to saved file names."""
    prefix, _, rest = path.name.partition("_")
    return rest if len(prefix) == 12 and rest else path.name


def show_sources(sources):
    if not sources:
        return
    with st.expander(f"Sources ({len(sources)})"):
        for i, s in enumerate(sources, start=1):
            score = f" | relevance {s['score']:.2f}" if s.get("score") is not None else ""
            hop = f" | found by hop {s['hop']}" if s.get("hop") else ""
            st.markdown(
                f"<div class='src-title'>[Source {i}] {html.escape(s['document'])}</div>"
                f"<div class='src-meta'>Page {s['page']}{score}{hop}</div>",
                unsafe_allow_html=True,
            )
            st.caption(s["text"][:300] + ("..." if len(s["text"]) > 300 else ""))


def show_details(details):
    if not details:
        return
    with st.expander("How this answer was produced"):
        st.markdown(
            f"- Retrieval check: **{details['grade']}**\n"
            f"- Evidence check: **{details['verdict']}**\n"
            f"- Retries: **{details['retries']}**\n"
            f"- Model calls: **{details['llm_calls']}**\n"
            f"- Time: **{details['latency']} s**"
        )
        for line in details["steps"]:
            st.caption("• " + line)
        if details["timings"]:
            st.caption("Time per stage (s): " + ", ".join(f"{k} {v}" for k, v in details["timings"].items()))


def show_user(text):
    safe = html.escape(text).replace("\n", "<br>")
    st.markdown(
        f"<div class='user-row'><div class='user-bubble'>{safe}</div></div>",
        unsafe_allow_html=True,
    )


def details_from(result):
    return {k: result[k] for k in ("grade", "verdict", "retries", "llm_calls", "latency", "steps", "timings")}


if "messages" not in st.session_state:
    st.session_state.messages = []

# ---------- Sidebar ----------
with st.sidebar:
    st.markdown("### 🎓 University AI")

    if st.button("＋ New chat", use_container_width=True, type="primary"):
        st.session_state.messages = []
        st.rerun()

    st.divider()
    st.markdown("**Knowledge base**")

    uploaded_files = st.file_uploader(
        "Upload university PDF documents",
        type=["pdf"],
        accept_multiple_files=True,
    )

    if st.button("Process documents", use_container_width=True):
        if uploaded_files:
            progress = st.progress(0)
            for i, uploaded_file in enumerate(uploaded_files):
                try:
                    with st.spinner(f"Processing {uploaded_file.name}..."):
                        message = ingest_pdf(uploaded_file)
                    st.success(message)
                except Exception as e:
                    st.error(f"Failed: {uploaded_file.name} ({e})")
                progress.progress((i + 1) / len(uploaded_files))
        else:
            st.warning("Please select PDF files first.")

    st.divider()
    documents = list_documents()
    st.markdown(f"**Stored documents ({len(documents)})**")
    if documents:
        for doc in documents:
            st.write(f"📄 {display_name(doc)}")
    else:
        st.caption("No PDFs stored yet.")

    st.divider()
    mode = st.selectbox("Pipeline", [MODE_CORRECTIVE, MODE_RERANK, MODE_BASIC])

    cfg = None
    with st.expander("Settings"):
        if mode == MODE_CORRECTIVE:
            defaults = Config()
            use_hyde = st.toggle("Query expansion: HyDE", value=True)
            use_variants = st.toggle("Query expansion: alternative queries", value=True)
            use_compression = st.toggle("Contextual compression", value=True)
            use_checker = st.toggle("Retrieval checker and retry", value=True)
            use_multihop = st.toggle("Multi-hop retrieval", value=True)
            use_verifier = st.toggle("Evidence verification", value=True)
            high = st.slider("Retrieval is good if best score is at least", -5.0, 10.0, defaults.high_threshold, 0.5)
            low = st.slider("Retrieval is poor if best score is below", -10.0, 5.0, defaults.low_threshold, 0.5)
            retries = st.slider("Maximum retries", 0, 2, defaults.max_retries)
            hops = st.slider("Maximum extra hops", 1, 2, defaults.max_hops)
            top_k = st.slider("Chunks kept after reranking", 2, 8, defaults.top_k)
            cfg = Config(
                use_hyde=use_hyde, use_variants=use_variants, use_compression=use_compression,
                use_checker=use_checker, use_multihop=use_multihop, use_verifier=use_verifier,
                high_threshold=high, low_threshold=low, max_retries=retries, max_hops=hops, top_k=top_k,
            )
        elif mode == MODE_RERANK:
            fetch_k = st.slider("Chunks to retrieve", 3, 20, 10)
            top_k = st.slider("Chunks sent to the model", 1, 8, 3)
        else:
            top_k = st.slider("Chunks sent to the model", 1, 8, 3)

# ---------- Conversation ----------
if not st.session_state.messages:
    st.markdown(
        "<div class='hero'><h1>How can I help you today?</h1>"
        "<p>Ask anything about your university documents.</p></div>",
        unsafe_allow_html=True,
    )

for message in st.session_state.messages:
    if message["role"] == "user":
        show_user(message["content"])
    else:
        with st.chat_message("assistant", avatar="🎓"):
            st.markdown(message["content"])
            show_sources(message.get("sources"))
            show_details(message.get("details"))

question = st.chat_input("Ask a question about the university...")

if question:
    st.session_state.messages.append({"role": "user", "content": question})
    show_user(question)

    with st.chat_message("assistant", avatar="🎓"):
        try:
            details = None

            if mode == MODE_CORRECTIVE:
                with st.status("Running the corrective pipeline...", expanded=True) as status:
                    result = run_corrective_rag(question, cfg, on_step=lambda m: st.write("• " + m))
                    status.update(label="Finished", state="complete", expanded=False)
                answer, sources, details = result["answer"], result["sources"], details_from(result)
                st.markdown(answer)
                if result["abstained"]:
                    st.caption("The assistant abstained because the documents did not give enough evidence.")

            elif mode == MODE_BASIC:
                with st.spinner("Searching university documents..."):
                    result = run_baseline(question, top_k)
                answer, sources, details = result["answer"], result["sources"], details_from(result)
                st.markdown(answer)

            else:
                with st.spinner("Searching university documents..."):
                    sources = retrieve(question, True, fetch_k, top_k)
                if not sources:
                    answer = "No university documents are indexed yet. Upload a PDF in the sidebar first."
                    st.markdown(answer)
                else:
                    answer = st.write_stream(stream_answer(build_messages(question, sources)))

            show_sources(sources)
            show_details(details)

            st.session_state.messages.append(
                {"role": "assistant", "content": answer, "sources": sources, "details": details}
            )
        except Exception as e:
            st.error(f"Error: {e}")
            st.caption("Check that Ollama is running (http://localhost:11434).")
