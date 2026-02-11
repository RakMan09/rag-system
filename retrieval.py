"""Retrieval module for Academic Research Copilot (FAISS + metadata mapping)."""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import faiss
import numpy as np

from data_models import Chunk


class SimpleRetriever:
    """FAISS-based retriever supporting incremental additions and persistence."""

    def __init__(self):
        self.index: Optional[faiss.Index] = None
        self.metadata: List[Dict[str, str]] = []
        self.chunk_store: Dict[str, Chunk] = {}

    def _chunks_with_embeddings(self, chunks: List[Chunk]) -> List[Chunk]:
        return [chunk for chunk in chunks if chunk.has_embedding()]

    def build_index(self, chunks: List[Chunk]) -> None:
        """Build FAISS index from chunks (replaces existing index)."""
        self.index = None
        self.metadata = []
        self.chunk_store = {}
        self.add_chunks(chunks)

    def add_chunks(self, chunks: List[Chunk]) -> int:
        """Incrementally add chunks into FAISS index and metadata store."""
        valid_chunks = self._chunks_with_embeddings(chunks)
        if not valid_chunks:
            return 0

        self.chunk_store.update({c.chunkid: c for c in valid_chunks})
        embeddings = np.array([c.embedding for c in valid_chunks], dtype="float32")

        if self.index is None:
            dim = embeddings.shape[1]
            self.index = faiss.IndexFlatL2(dim)

        self.index.add(embeddings)
        self.metadata.extend(
            {"chunkid": c.chunkid, "parentdocid": c.parentdocid, "text": c.text} for c in valid_chunks
        )
        return len(valid_chunks)

    def load_index(self, index: Optional[faiss.Index], metadata: List[Dict[str, str]], chunk_store: Dict[str, Chunk]) -> None:
        """Load preexisting index and metadata mapping from persistence layer."""
        self.index = index
        self.metadata = metadata or []
        self.chunk_store = chunk_store or {}

    def search(self, query_embedding: np.ndarray, k: int = 5) -> List[Tuple[str, float]]:
        """Search for top-k similar chunks."""
        if self.index is None or self.index.ntotal == 0:
            return []

        query_embedding = query_embedding.reshape(1, -1).astype("float32")
        top_k = min(k, self.index.ntotal)
        distances, indices = self.index.search(query_embedding, top_k)

        results: List[Tuple[str, float]] = []
        for idx, dist in zip(indices[0], distances[0]):
            if 0 <= idx < len(self.metadata):
                chunkid = self.metadata[idx]["chunkid"]
                results.append((chunkid, float(dist)))
        return results
