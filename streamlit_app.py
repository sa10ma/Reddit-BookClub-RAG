#notes as of current: LLM takes too long to answer, terminal stops long at loading weights from all-miniLM
#notes: high scores retrieved for irrelevant queries but final llm response is not enof context

import streamlit as st
from s07_prompting import get_retriever, build_strict_prompt, ask_llm

st.set_page_config(
    page_title="The Bluest Eye — Literary RAG Assistant",
    page_icon="📖",
    layout="wide",
)

# -------------------------------------------------------------------
# Warm Light Literary Theme Styling
# -------------------------------------------------------------------
st.markdown(
    """
    <style>
    /* Main canvas & warm cream background */
    .stApp {
        background-color: #FAF7F2;
        color: #1F2421;
    }

    /* Sidebar styling */
    section[data-testid="stSidebar"] {
        background-color: #F1ECE1;
        border-right: 1px solid #DFD7C8;
    }
    section[data-testid="stSidebar"] * {
        color: #1F2421 !important;
    }

    /* Headers and body text */
    h1, h2, h3, h4, p, label, .stMarkdown {
        color: #1F2421 !important;
    }

    /* Sample prompt buttons */
    div.stButton > button {
        background-color: #FFFFFF;
        color: #2B3A42 !important;
        border: 1px solid #D4CBB8;
        border-radius: 8px;
        transition: all 0.15s ease-in-out;
    }
    div.stButton > button:hover {
        background-color: #EDE6D6;
        border-color: #4A6FA5;
        color: #1B2A41 !important;
    }

    /* Primary action button */
    div.stButton > button[kind="primary"] {
        background-color: #3B6998;
        color: #FFFFFF !important;
        border: none;
        font-weight: 600;
    }
    div.stButton > button[kind="primary"]:hover {
        background-color: #2D5379;
        color: #FFFFFF !important;
    }

    /* Text area input */
    textarea {
        background-color: #FFFFFF !important;
        color: #1F2421 !important;
        border: 1px solid #CFC6B4 !important;
        border-radius: 8px !important;
    }

    /* Expander cards & code blocks */
    div[data-testid="stExpander"] {
        background-color: #FFFFFF;
        border: 1px solid #DFD7C8;
        border-radius: 8px;
    }
    pre, code {
        background-color: #F4F0E8 !important;
        color: #1F2421 !important;
    }

    /* Metric cards */
    div[data-testid="stMetric"] {
        background-color: #FFFFFF;
        padding: 12px 16px;
        border-radius: 8px;
        border: 1px solid #DFD7C8;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("📖 *The Bluest Eye* — Literary RAG Assistant")
st.caption(
    "Grounded question-answering over Toni Morrison's *The Bluest Eye* using Parent-Child Hybrid Retrieval (BM25 + MiniLM)."
)

# -------------------------------------------------------------------
# Sidebar: Retrieval & Context Assembly Controls
# -------------------------------------------------------------------
with st.sidebar:
    st.header("Retrieval & Context Settings")
    alpha = st.slider(
        "Hybrid Weight (alpha: 0 = BM25, 1 = Semantic)",
        min_value=0.0,
        max_value=1.0,
        value=0.5,
        step=0.1,
    )
    top_k = st.slider("Top-K Child Hits to Retrieve", min_value=1, max_value=10, value=3)
    max_context_chunks = st.slider(
        "Max Context Sources", min_value=1, max_value=6, value=3
    )
    word_budget = st.slider(
        "Context Word Budget", min_value=150, max_value=1200, value=500, step=50
    )
    expand_to_parent = st.checkbox("Expand Child Hits to Parent Paragraphs", value=True)
    deduplicate_parents = st.checkbox("Deduplicate Parent Paragraphs", value=True)

# -------------------------------------------------------------------
# Sample Prompts
# -------------------------------------------------------------------
SAMPLE_PROMPTS = [
    "Why do Claudia and Frieda plant marigold seeds in the prologue?",
    "How does Pecola feel about her eyes, and why does she want blue eyes?",
    "What happens when Pecola goes to Mr. Yacobowski's grocery store to buy Mary Janes?",
    "How does Soaphead Church claim to grant Pecola's wish for blue eyes?",
    "What happens when Frieda, Claudia, and Pecola visit Mrs. Breedlove at the Fisher family's house?",
    "What happens to Pecola in the sequel or second book written by Toni Morrison?",
]

st.subheader("Sample Prompts")
cols = st.columns(2)
for idx, sample in enumerate(SAMPLE_PROMPTS):
    if cols[idx % 2].button(sample, key=f"sample_{idx}", use_container_width=True):
        st.session_state["user_prompt"] = sample

# -------------------------------------------------------------------
# Prompt Input Form
# -------------------------------------------------------------------
if "user_prompt" not in st.session_state:
    st.session_state["user_prompt"] = SAMPLE_PROMPTS[0]

query = st.text_area(
    "Enter your question about *The Bluest Eye*:",
    key="user_prompt",
    height=90,
    placeholder="Ask a question grounded in the text...",
)

run_clicked = st.button("Ask RAG Pipeline", type="primary")

# -------------------------------------------------------------------
# Pipeline Execution & Display
# -------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading ChromaDB, BM25, and embedding model...")
def load_cached_retriever(alpha_val: float):
    return get_retriever(
        db_path="./chroma_db",
        collection_name="bluest_eye_rag",
        alpha=alpha_val,
        bm25_k1=1.5,
        bm25_b=0.75,
    )

if run_clicked:
    if not query.strip():
        st.warning("Please enter a question or select a sample prompt.")
    else:
        with st.spinner("Retrieving passages, assembling context, and querying LLM..."):
            retriever = load_cached_retriever(alpha)

            raw_hits = retriever.search_hybrid(
                query=query.strip(),
                top_k=top_k,
                alpha=alpha,
                expand_to_parent=expand_to_parent,
            )

            if not raw_hits:
                st.info("The provided sources do not contain enough information to answer this question.")
            else:
                context_pkg = retriever.build_context(
                    retrieved_chunks=raw_hits,
                    max_context_chunks=max_context_chunks,
                    max_chunks_per_document=1,
                    deduplicate_parents=deduplicate_parents,
                    word_budget=word_budget,
                )

                selected_chunks = context_pkg["selected_chunks"]
                context_text = context_pkg["context_text"]
                used_words = context_pkg["used_words"]

                if not context_text:
                    llm_answer = (
                        "The provided sources do not contain enough information to answer this question."
                    )
                    full_prompt = "(No context passed the relevance gate; LLM call skipped.)"
                else:
                    full_prompt = build_strict_prompt(query.strip(), context_text)
                    llm_answer = ask_llm(full_prompt)

                # 1. LLM Answer
                st.divider()
                st.subheader("LLM Answer")
                st.markdown(llm_answer)

                # Summary metrics bar
                m1, m2, m3 = st.columns(3)
                m1.metric("Selected Sources", len(selected_chunks))
                m2.metric("Context Words Used", f"{used_words} / {word_budget}")
                m3.metric("Hybrid Alpha", f"{alpha:.1f}")

                # 2. Retrieved & Selected Sources
                st.divider()
                st.subheader("Sources Used")
                if not selected_chunks:
                    st.write("No sources passed context selection.")
                else:
                    for i, src in enumerate(selected_chunks, start=1):
                        chapter = src.get("chapter", "Unknown Chapter")
                        doc_type = src.get("type", "unknown")
                        parent_id = src.get("parent_id", "N/A")
                        chunk_id = src.get("chunk_id", "N/A")
                        score = src.get("score", 0.0)
                        entities = src.get("entities", [])
                        if isinstance(entities, list):
                            entities_str = ", ".join(str(e) for e in entities) if entities else "None"
                        else:
                            entities_str = str(entities) if entities else "None"

                        header = (
                            f"Source {i} — {chapter} ({doc_type.upper()}) | "
                            f"Parent: {parent_id} | Child: {chunk_id} | Score: {score:.4f}"
                        )
                        with st.expander(header, expanded=True):
                            st.caption(f"**Entities:** {entities_str}")
                            st.markdown(f"**Context Text Sent to LLM:**\n\n{src.get('text', '')}")
                            if expand_to_parent and src.get("child_text"):
                                st.markdown(f"**Matched Child Snippet:**\n\n> {src['child_text']}")

                # 3. Exact Context & Prompt Built for the LLM
                st.divider()
                st.subheader("Context Built & Sent to LLM")
                with st.expander("View Assembled Context String (`context_text`)", expanded=True):
                    st.code(context_text if context_text else "(Empty context)", language="text")

                with st.expander("View Full Strict Prompt Sent to LLM", expanded=False):
                    st.code(full_prompt, language="text")