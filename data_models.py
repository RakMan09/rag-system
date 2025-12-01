"""Data models for RAG system."""

from dataclasses import dataclass, field
import numpy as np
from typing import Optional

@dataclass
class Document:
    """Document class."""
    docid: str
    title: str
    content: str
    source: str = "unknown"
    doctype: str = "documentation"
    
    def __repr__(self):
        return f"Document(id={self.docid}, title={self.title[:30]}...)"

@dataclass
class Chunk:
    """Chunk class."""
    chunkid: str
    parentdocid: str
    text: str
    startidx: int = 0
    endidx: int = 0
    embedding: Optional[np.ndarray] = None
    
    def __repr__(self):
        return f"Chunk(id={self.chunkid}, text={self.text[:40]}...)"
    
    def has_embedding(self) -> bool:
        """Check if chunk has embedding."""
        return self.embedding is not None and len(self.embedding) > 0