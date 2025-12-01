"""Answer synthesis module."""

from typing import List
from data_models import Chunk
from utils import extract_key_sentences
from config import MAX_INFO_ITEMS, MAX_SENTENCES_PER_CHUNK

def synthesize_answer(query: str, context_chunks: List[Chunk]) -> str:
    """Synthesize answer from retrieved chunks."""
    if not context_chunks:
        return "❌ I don't have enough information to answer this question."
    
    # Extract key information
    key_info = []
    for chunk in context_chunks:
        relevant_text = extract_key_sentences(
            chunk.text,
            query,
            max_sentences=MAX_SENTENCES_PER_CHUNK
        )
        if relevant_text.strip():
            key_info.append(relevant_text)
    
    if not key_info:
        return "❌ I couldn't find specific information relevant to your query."
    
    # Build answer
    answer_parts = ["Based on the available documents:\n"]
    
    for info in key_info[:MAX_INFO_ITEMS]:
        answer_parts.append(f"• {info}")
    
    # Add sources
    sources = list(set([chunk.parentdocid for chunk in context_chunks[:3]]))
    if sources:
        answer_parts.append(f"\n\nSources: {', '.join(sources)}")
    
    return "\n".join(answer_parts)