"""Retrieval module for RAG system."""

import faiss
import numpy as np
from typing import List, Tuple, Dict
from data_models import Chunk

class SimpleRetriever:
    """FAISS-based retriever."""
    
    def __init__(self):
        self.index = None
        self.metadata = []
        self.chunk_store = {}
    
    def build_index(self, chunks: List[Chunk]):
        """Build FAISS index from chunks."""
        self.chunk_store = {c.chunkid: c for c in chunks}
        
        # Filter chunks with valid embeddings
        valid_chunks = [c for c in chunks if c.has_embedding()]
        
        if not valid_chunks:
            print("⚠️ No embeddings found")
            valid_chunks = chunks
            for c in valid_chunks:
                c.embedding = np.random.randn(384).astype(np.float32)
        
        # Build index
        dim = valid_chunks[0].embedding.shape[0]
        embeddings = np.array([c.embedding for c in valid_chunks]).astype("float32")
        
        self.index = faiss.IndexFlatL2(dim)
        self.index.add(embeddings)
        
        # Store metadata
        self.metadata = [{
            "chunkid": c.chunkid,
            "parentdocid": c.parentdocid,
            "text": c.text
        } for c in valid_chunks]
        
        print(f"✅ Built FAISS index with {self.index.ntotal} vectors")
    
    def search(self, query_embedding: np.ndarray, k: int = 5) -> List[Tuple[str, float]]:
        """Search for top-k similar chunks."""
        if self.index is None:
            return []
        
        query_embedding = query_embedding.reshape(1, -1).astype("float32")
        distances, indices = self.index.search(query_embedding, min(k, self.index.ntotal))
        
        results = []
        for idx, dist in zip(indices[0], distances[0]):
            if 0 <= idx < len(self.metadata):
                chunkid = self.metadata[idx]["chunkid"]
                results.append((chunkid, float(dist)))
        
        return results