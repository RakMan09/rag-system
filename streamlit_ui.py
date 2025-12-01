"""Modular Streamlit UI components."""

import streamlit as st
from typing import List, Dict
from data_models import Chunk

def render_page_header():
    """Render page header."""
    st.set_page_config(
        page_title="Research Assistant",
        page_icon="🔍",
        layout="wide"
    )
    st.title("🔍 Intelligent Research Assistant")
    st.markdown("_Fast, accurate answers from your documents_")

def render_sidebar_settings() -> Dict:
    """Render sidebar settings and return values."""
    with st.sidebar:
        st.title("⚙️ Settings")
        st.subheader("Retrieval Settings")
        
        k = st.slider(
            "Number of results",
            min_value=1,
            max_value=10,
            value=3,
            help="How many documents to retrieve"
        )
        
        show_sources = st.checkbox(
            "Show full sources",
            value=True,
            help="Display detailed source information"
        )
        
        return {"k": k, "show_sources": show_sources}

def render_query_input() -> tuple:
    """Render query input and return query and search button state."""
    col1, col2 = st.columns([4, 1])
    
    with col1:
        query = st.text_input(
            "Ask your question",
            placeholder="e.g., What is Retrieval-Augmented Generation?",
            key="query_input"
        )
    
    with col2:
        search_button = st.button("🔍 Search", use_container_width=True, key="search_btn")
    
    return query, search_button

def render_answer_tab(answer: str):
    """Render answer tab."""
    st.subheader("Generated Answer")
    st.markdown(answer)
    
    col1, col2, col3 = st.columns(3)
    with col1:
        if st.button("📋 Copy Answer", key="copy_answer"):
            st.info("✅ Copy the text from the answer above")
    with col2:
        if st.button("💾 Save to File", key="save_answer"):
            with open("/tmp/answer.txt", "w") as f:
                f.write(answer)
            st.success("✅ Answer saved")
    with col3:
        if st.button("🆕 New Query", key="new_query"):
            st.rerun()

def render_sources_tab(context_chunks: List[Chunk], show_sources: bool):
    """Render sources tab."""
    st.subheader(f"Retrieved Sources ({len(context_chunks)} chunks)")
    
    if show_sources:
        for i, chunk in enumerate(context_chunks, 1):
            with st.expander(f"📄 Source {i}: {chunk.parentdocid}", expanded=(i == 1)):
                col1, col2 = st.columns(2)
                with col1:
                    st.write(f"**Document:** {chunk.parentdocid}")
                    st.write(f"**Chunk ID:** {chunk.chunkid}")
                with col2:
                    st.metric("Length", f"{len(chunk.text)} chars")
                
                st.markdown("**Content:**")
                st.text_area(f"Source {i}", chunk.text, height=150, disabled=True, key=f"source_{i}")
    else:
        for i, chunk in enumerate(context_chunks, 1):
            st.write(f"{i}. **{chunk.parentdocid}** - {chunk.text[:100]}...")

def render_info_tab(elapsed_time: float, context_chunks: List[Chunk], query: str, answer: str):
    """Render info tab."""
    st.subheader("Query Statistics")
    
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Response Time", f"{elapsed_time:.2f}s")
    col2.metric("Sources Retrieved", len(context_chunks))
    col3.metric("Query Length", f"{len(query)} chars")
    col4.metric("Answer Length", f"{len(answer)} chars")
    
    st.markdown("**Retrieved Documents:**")
    for chunk in context_chunks:
        st.write(f"- {chunk.parentdocid}")

def render_query_history(history: List[str]):
    """Render query history in sidebar."""
    with st.sidebar:
        st.markdown("---")
        st.subheader("📜 Query History")
        
        if history:
            st.write(f"_Last {min(5, len(history))} queries_")
            for i, prev_query in enumerate(history[-5:], 1):
                st.write(f"{i}. {prev_query[:50]}...")
            
            if st.button("🗑️ Clear History", key="clear_history"):
                return True  # Signal to clear
        else:
            st.write("_No queries yet_")
    
    return False