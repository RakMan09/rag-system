"""Utility functions for RAG system."""

import re
from typing import List, Dict
import numpy as np
from config import CHUNK_SIZE, CHUNK_OVERLAP
from data_models import Chunk

# ============================================================================
# TEXT PROCESSING
# ============================================================================

def chunk_text(text: str, chunksize: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> List[Dict]:
    """Split text into overlapping chunks."""
    words = text.split()
    chunks = []
    
    for i in range(0, len(words), chunksize - overlap):
        piece = " ".join(words[i:i+chunksize])
        if piece.strip():
            chunks.append({
                "text": piece,
                "startword": i,
                "endword": i + chunksize
            })
    
    return chunks

def split_into_sentences(text: str) -> List[str]:
    """Split text into sentences."""
    sentences = re.split(r'(?<=[.!?])\s+', text)
    return [s.strip() for s in sentences if s.strip()]

# ============================================================================
# EMBEDDING UTILITIES
# ============================================================================

def embed_texts(model, texts: List[str], batch_size: int = 16) -> np.ndarray:
    """Generate embeddings for texts."""
    if model is None:
        raise RuntimeError("Embedding model is unavailable. Install sentence-transformers and load the model before indexing or querying.")
    
    embeddings = model.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=False,
        convert_to_numpy=True,
        normalize_embeddings=True
    )
    
    return embeddings

# ============================================================================
# TEXT ANALYSIS
# ============================================================================

STOP_WORDS = {
    'what', 'is', 'the', 'a', 'an', 'how', 'why', 'when', 'where',
    'who', 'which', 'are', 'do', 'does', 'can', 'could', 'would', 'should',
    'for', 'and', 'or', 'of', 'to', 'in', 'with', 'by', 'from', 'be', 'been',
    'have', 'has', 'had', 'was', 'were', 'be', 'this', 'that', 'these', 'those'
}

def extract_keywords(query: str) -> set:
    """Extract keywords from query."""
    query_words = set(query.lower().split())
    keywords = query_words - STOP_WORDS
    
    if not keywords:
        keywords = query_words
    
    return keywords

def score_sentence(sentence: str, keywords: set) -> int:
    """Score sentence based on keyword overlap."""
    sentence_lower = sentence.lower()
    score = sum(1 for kw in keywords if kw in sentence_lower)
    return score

def extract_key_sentences(
    text: str,
    query: str,
    max_sentences: int = 2
) -> str:
    """Extract most relevant sentences from text based on query keywords."""
    sentences = split_into_sentences(text)
    keywords = extract_keywords(query)
    
    # Score sentences
    scored_sentences = []
    for sent in sentences:
        if not sent.strip():
            continue
        score = score_sentence(sent, keywords)
        if score > 0:
            scored_sentences.append((score, sent))
    
    # Return top sentences
    if not scored_sentences:
        return ' '.join(sentences[:max_sentences])
    
    scored_sentences.sort(reverse=True, key=lambda x: x)
    top_sentences = [sent for _, sent in scored_sentences[:max_sentences]]
    
    return ' '.join(top_sentences)