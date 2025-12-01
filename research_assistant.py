"""Refactored research assistant - Clean, modular version."""

from typing import Dict, List
import numpy as np

try:
    from sentence_transformers import SentenceTransformer
    HAS_SENTENCE_TRANSFORMERS = True
except ImportError:
    HAS_SENTENCE_TRANSFORMERS = False

from config import EMBEDDING_MODEL, VERBOSE
from data_models import Document, Chunk
from utils import chunk_text, embed_texts
from retrieval import SimpleRetriever
from synthesis import synthesize_answer

class IntelligentResearchAssistant:
    """Complete research assistant."""
    
    def __init__(self, embedding_model: str = EMBEDDING_MODEL, use_hnsw: bool = False):
        """Initialize the research assistant."""
        print(f"🚀 Loading embedding model: {embedding_model}")
        
        if HAS_SENTENCE_TRANSFORMERS:
            self.model = SentenceTransformer(embedding_model)
        else:
            print("⚠️ Using random embeddings (sentence-transformers not installed)")
            self.model = None
        
        self.use_hnsw = use_hnsw
        self.documents: Dict[str, Document] = {}
        self.chunks: List[Chunk] = []
        self.retriever = SimpleRetriever()
        self.mode = "demo"
        self.metadata = []
        self.index = None
        
        print("✅ Research Assistant initialized")
    
    def add_documents(self, documents: Dict[str, Document]):
        """Add documents to the assistant."""
        self.documents.update(documents)
        print(f"✅ Added {len(documents)} documents")
    
    def build_indexes(self):
        """Build retrieval indexes from documents."""
        print("\n" + "="*60)
        print("BUILDING INDEXES")
        print("="*60)
        
        # Step 1: Chunk documents
        print("\n1️⃣ Chunking documents...")
        all_chunks = []
        
        for docid, doc in self.documents.items():
            chunk_dicts = chunk_text(doc.content)
            for i, chunk_dict in enumerate(chunk_dicts):
                chunk = Chunk(
                    chunkid=f"{docid}_chunk{i}",
                    parentdocid=docid,
                    text=chunk_dict["text"],
                    startidx=chunk_dict["startword"],
                    endidx=chunk_dict["endword"],
                    embedding=None
                )
                all_chunks.append(chunk)
        
        print(f"✅ Created {len(all_chunks)} chunks")
        self.chunks = all_chunks
        
        # Step 2: Embed chunks
        print("\n2️⃣ Embedding chunks...")
        texts = [c.text for c in all_chunks]
        embeddings = embed_texts(self.model, texts)
        
        for chunk, emb in zip(all_chunks, embeddings):
            chunk.embedding = emb
        
        print(f"✅ Generated embeddings")
        
        # Step 3: Build retrieval index
        print("\n3️⃣ Building retrieval indexes...")
        self.retriever.build_index(all_chunks)
        self.index = self.retriever.index
        self.metadata = self.retriever.metadata
        self.mode = "production"
        
        print("✅ Indexes ready")
        print("="*60 + "\n")
    
    def query(self, query: str, k: int = 3, verbose: bool = VERBOSE) -> Dict:
        """Answer a user query."""
        result = {
            "query": query,
            "answer": "",
            "context_chunks": [],
            "retriever_sources": {}
        }
        
        if verbose:
            print("\n" + "="*60)
            print(f"QUERY: {query}")
            print("="*60)
        
        # Step 1: Embed query
        if verbose:
            print("\n🔍 RETRIEVAL: Searching for relevant documents...")
        
        query_embedding = embed_texts(self.model, [query]).astype("float32")
        
        # Step 2: Retrieve context
        retrieved_ids = self.retriever.search(query_embedding, k)
        context_chunks = []
        
        for chunkid, distance in retrieved_ids:
            if chunkid in self.retriever.chunk_store:
                chunk = self.retriever.chunk_store[chunkid]
                context_chunks.append(chunk)
                result["retriever_sources"][chunkid] = "FAISS"
        
        result["context_chunks"] = context_chunks
        
        if verbose:
            print(f"✅ Found {len(context_chunks)} relevant chunks")
            for i, chunk in enumerate(context_chunks[:3], 1):
                print(f" {i}. {chunk.parentdocid}: {chunk.text[:80]}...")
        
        # Step 3: Synthesize answer
        if verbose:
            print("\n✍️ SYNTHESIS: Generating answer...")
        
        answer = synthesize_answer(query, context_chunks)
        result["answer"] = answer
        
        if verbose:
            print("✅ Answer generated")
        
        return result