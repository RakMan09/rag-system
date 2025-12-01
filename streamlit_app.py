"""Simplified Streamlit app - 80% less code."""

import streamlit as st
from time import time

from research_assistant import IntelligentResearchAssistant
from sample_documents import get_sample_documents
from streamlit_ui import (
    render_page_header,
    render_sidebar_settings,
    render_query_input,
    render_answer_tab,
    render_sources_tab,
    render_info_tab,
    render_query_history
)

# ============================================================================
# PAGE SETUP
# ============================================================================

render_page_header()

# ============================================================================
# LOAD ASSISTANT
# ============================================================================

@st.cache_resource
def load_assistant():
    """Load and cache assistant."""
    st.write("Loading Research Assistant...")
    assistant = IntelligentResearchAssistant(use_hnsw=False)
    st.write("✅ Assistant loaded!")
    return assistant

# Initialize session state
if "assistant" not in st.session_state:
    st.session_state.assistant = load_assistant()

if "history" not in st.session_state:
    st.session_state.history = []

if "demo_data_loaded" not in st.session_state:
    st.session_state.demo_data_loaded = False

# ============================================================================
# LOAD DEMO DATA
# ============================================================================

if not st.session_state.demo_data_loaded:
    st.info("📚 Loading demo documents...")
    sample_docs = get_sample_documents()
    st.session_state.assistant.add_documents(sample_docs)
    st.session_state.assistant.build_indexes()
    st.session_state.demo_data_loaded = True
    st.success("✅ Demo data loaded and indexed!")

# ============================================================================
# SIDEBAR
# ============================================================================

settings = render_sidebar_settings()
k = settings["k"]
show_sources = settings["show_sources"]

# ============================================================================
# MAIN INTERFACE
# ============================================================================

st.markdown("---")

query, search_button = render_query_input()

st.markdown("---")

# ============================================================================
# PROCESS QUERY
# ============================================================================

if search_button and query:
    st.session_state.history.append(query)
    
    with st.spinner("🔄 Searching and synthesizing answer..."):
        start_time = time()
        try:
            result = st.session_state.assistant.query(query=query, k=k, verbose=False)
            elapsed_time = time() - start_time
        except Exception as e:
            st.error(f"❌ Error: {str(e)}")
            import traceback
            st.error(traceback.format_exc())
            st.stop()
    
    st.success(f"✅ Answer found in {elapsed_time:.2f} seconds")
    
    # Display results in tabs
    tab1, tab2, tab3 = st.tabs([
        "💡 Answer",
        f"📚 Sources ({len(result['context_chunks'])})",
        "ℹ️ Info"
    ])
    
    with tab1:
        render_answer_tab(result["answer"])
    
    with tab2:
        render_sources_tab(result["context_chunks"], show_sources)
    
    with tab3:
        render_info_tab(elapsed_time, result["context_chunks"], query, result["answer"])

# ============================================================================
# QUERY HISTORY
# ============================================================================

if render_query_history(st.session_state.history):
    st.session_state.history = []
    st.rerun()

# ============================================================================
# FOOTER
# ============================================================================

st.markdown("---")
st.markdown("*Built with SentenceTransformers, FAISS, and Streamlit*")