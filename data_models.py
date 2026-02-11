"""Data models for Academic Research Copilot RAG system."""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np


@dataclass
class Document:
    """Canonical document object used in indexing and retrieval."""

    docid: str
    title: str
    content: str
    source: str = "unknown"
    doctype: str = "documentation"
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def id(self) -> str:
        """Alias for compatibility with systems expecting `id`."""
        return self.docid

    def to_dict(self) -> Dict[str, Any]:
        return {
            "docid": self.docid,
            "title": self.title,
            "content": self.content,
            "source": self.source,
            "doctype": self.doctype,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, payload: Dict[str, Any]) -> "Document":
        return cls(
            docid=payload["docid"],
            title=payload.get("title", ""),
            content=payload.get("content", ""),
            source=payload.get("source", "unknown"),
            doctype=payload.get("doctype", "documentation"),
            metadata=payload.get("metadata", {}),
        )

    def __repr__(self) -> str:
        return f"Document(id={self.docid}, title={self.title[:30]}...)"


@dataclass
class Chunk:
    """Chunk object stored in memory and referenced by FAISS metadata mapping."""

    chunkid: str
    parentdocid: str
    text: str
    startidx: int = 0
    endidx: int = 0
    embedding: Optional[np.ndarray] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def id(self) -> str:
        return self.chunkid

    @property
    def doc_id(self) -> str:
        return self.parentdocid

    def has_embedding(self) -> bool:
        return self.embedding is not None and len(self.embedding) > 0

    def to_dict(self, include_embedding: bool = False) -> Dict[str, Any]:
        payload = {
            "chunkid": self.chunkid,
            "parentdocid": self.parentdocid,
            "text": self.text,
            "startidx": self.startidx,
            "endidx": self.endidx,
            "metadata": self.metadata,
        }
        if include_embedding and self.embedding is not None:
            payload["embedding"] = self.embedding.tolist()
        return payload

    @classmethod
    def from_dict(cls, payload: Dict[str, Any]) -> "Chunk":
        embedding = payload.get("embedding")
        return cls(
            chunkid=payload["chunkid"],
            parentdocid=payload["parentdocid"],
            text=payload.get("text", ""),
            startidx=int(payload.get("startidx", 0)),
            endidx=int(payload.get("endidx", 0)),
            embedding=np.array(embedding, dtype=np.float32) if embedding is not None else None,
            metadata=payload.get("metadata", {}),
        )

    def __repr__(self) -> str:
        return f"Chunk(id={self.chunkid}, text={self.text[:40]}...)"


@dataclass
class PaperMetadata:
    """Academic paper metadata from external sources such as ArXiv."""

    arxiv_id: str
    title: str
    authors: List[str]
    year: Optional[int]
    abstract: str
    url: str
    pdf_url: str
    venue: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "arxiv_id": self.arxiv_id,
            "title": self.title,
            "authors": self.authors,
            "year": self.year,
            "abstract": self.abstract,
            "url": self.url,
            "pdf_url": self.pdf_url,
            "venue": self.venue,
        }

    @classmethod
    def from_dict(cls, payload: Dict[str, Any]) -> "PaperMetadata":
        return cls(
            arxiv_id=payload.get("arxiv_id", ""),
            title=payload.get("title", ""),
            authors=list(payload.get("authors", [])),
            year=payload.get("year"),
            abstract=payload.get("abstract", ""),
            url=payload.get("url", ""),
            pdf_url=payload.get("pdf_url", ""),
            venue=payload.get("venue"),
        )


@dataclass
class SourceChunkCitation:
    """Citation linking answer claims to retrieved chunk evidence."""

    doc_id: str
    chunk_id: str
    quote: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {"doc_id": self.doc_id, "chunk_id": self.chunk_id, "quote": self.quote}


@dataclass
class RetrievalResult:
    """Search result pair for chunk and distance score."""

    chunk: Chunk
    distance: float


@dataclass
class Answer:
    """Structured answer object for UI and evaluation."""

    text: str
    sources: List[Dict[str, Any]] = field(default_factory=list)
    citations: List[SourceChunkCitation] = field(default_factory=list)
    followups: List[str] = field(default_factory=list)
    confidence: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "text": self.text,
            "sources": self.sources,
            "citations": [c.to_dict() for c in self.citations],
            "followups": self.followups,
            "confidence": self.confidence,
        }
