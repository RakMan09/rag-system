"""Academic Research Copilot research assistant orchestration layer."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional

try:
    from sentence_transformers import SentenceTransformer

    HAS_SENTENCE_TRANSFORMERS = True
except ImportError:
    HAS_SENTENCE_TRANSFORMERS = False

from config import (
    COLLECTIONS_DIR,
    DEFAULT_COLLECTION,
    EMBEDDING_MODEL,
    VERBOSE,
    get_config_dict,
)
from data_models import Answer, Chunk, Document
from llm.openai_client import OpenAILLMClient
from retrieval import SimpleRetriever
from storage.index_store import load_faiss_index, load_json, save_faiss_index, save_json
from synthesis import synthesize_answer
from synthesis_llm import synthesize_answer_with_llm
from utils import chunk_text, embed_texts


class IntelligentResearchAssistant:
    """Research assistant supporting persistent collections and grounded generation."""

    def __init__(self, embedding_model: str = EMBEDDING_MODEL, use_hnsw: bool = False):
        self.embedding_model_name = embedding_model
        self.use_hnsw = use_hnsw
        self.documents: Dict[str, Document] = {}
        self.chunks: List[Chunk] = []
        self.retriever = SimpleRetriever()
        self.mode = "production"
        self.collection_name = DEFAULT_COLLECTION
        self.collection_path = self._collection_path(DEFAULT_COLLECTION)
        self.metadata = []
        self.index = None
        self.embedding_error: Optional[str] = None

        self.model = None
        if HAS_SENTENCE_TRANSFORMERS:
            try:
                self.model = SentenceTransformer(embedding_model)
            except Exception as exc:  # noqa: BLE001
                self.embedding_error = f"Embedding model failed to load: {exc}"
        else:
            self.embedding_error = "sentence-transformers is not installed"

        self.load_collection(DEFAULT_COLLECTION)

    @property
    def embeddings_ready(self) -> bool:
        return self.model is not None

    def _collection_path(self, name: str) -> Path:
        safe_name = name.strip().replace("/", "_").replace("..", "_")
        return COLLECTIONS_DIR / safe_name

    def _collection_files(self, name: Optional[str] = None) -> Dict[str, Path]:
        collection = name or self.collection_name
        base = self._collection_path(collection)
        return {
            "base": base,
            "faiss": base / "faiss.index",
            "documents": base / "documents.json",
            "chunks": base / "chunks.json",
            "config": base / "config.json",
            "logs": base / "logs",
        }

    def create_collection(self, name: str) -> None:
        files = self._collection_files(name)
        files["base"].mkdir(parents=True, exist_ok=True)
        files["logs"].mkdir(parents=True, exist_ok=True)
        if not files["documents"].exists():
            save_json([], files["documents"])
        if not files["chunks"].exists():
            save_json([], files["chunks"])
        save_json({**get_config_dict(), "collection": name}, files["config"])
        self.load_collection(name)

    def load_collection(self, name: str) -> None:
        files = self._collection_files(name)
        files["base"].mkdir(parents=True, exist_ok=True)
        files["logs"].mkdir(parents=True, exist_ok=True)

        raw_docs = load_json(files["documents"], default=[]) or []
        raw_chunks = load_json(files["chunks"], default=[]) or []

        documents = {item["docid"]: Document.from_dict(item) for item in raw_docs if "docid" in item}
        chunks = [Chunk.from_dict(item) for item in raw_chunks if "chunkid" in item]
        chunk_store = {chunk.chunkid: chunk for chunk in chunks}

        index = load_faiss_index(files["faiss"])
        metadata = [{"chunkid": c.chunkid, "parentdocid": c.parentdocid, "text": c.text} for c in chunks]

        self.documents = documents
        self.chunks = chunks
        self.collection_name = name
        self.collection_path = files["base"]
        self.retriever.load_index(index=index, metadata=metadata, chunk_store=chunk_store)
        self.index = self.retriever.index
        self.metadata = self.retriever.metadata

    def list_collections(self) -> List[str]:
        if not COLLECTIONS_DIR.exists():
            return [DEFAULT_COLLECTION]
        names = sorted([p.name for p in COLLECTIONS_DIR.iterdir() if p.is_dir()])
        return names or [DEFAULT_COLLECTION]

    def persist_collection(self) -> None:
        files = self._collection_files(self.collection_name)
        save_json([doc.to_dict() for doc in self.documents.values()], files["documents"])
        save_json([chunk.to_dict(include_embedding=False) for chunk in self.chunks], files["chunks"])
        save_json({**get_config_dict(), "collection": self.collection_name}, files["config"])
        save_faiss_index(self.retriever.index, files["faiss"])

    def add_documents(self, documents: Dict[str, Document]) -> None:
        """Backward-compatible add method used by existing demo flow."""
        self.documents.update(documents)

    def _chunk_documents(self, docs: List[Document]) -> List[Chunk]:
        chunks: List[Chunk] = []
        for doc in docs:
            chunk_dicts = chunk_text(doc.content)
            for i, chunk_dict in enumerate(chunk_dicts):
                chunks.append(
                    Chunk(
                        chunkid=f"{doc.docid}_chunk{i}",
                        parentdocid=doc.docid,
                        text=chunk_dict["text"],
                        startidx=chunk_dict["startword"],
                        endidx=chunk_dict["endword"],
                        metadata={"title": doc.title, "source": doc.source, **(doc.metadata or {})},
                    )
                )
        return chunks

    def ingest_documents(self, docs: List[Document]) -> int:
        """Incrementally ingest documents into collection and persist artifacts."""
        if not self.embeddings_ready:
            raise RuntimeError(
                "sentence-transformers embedding model is unavailable. Install dependencies and retry."
            )

        if not docs:
            return 0

        incoming_doc_ids = {doc.docid for doc in docs}
        has_overlap = any(doc_id in self.documents for doc_id in incoming_doc_ids)

        for doc in docs:
            self.documents[doc.docid] = doc

        # Upsert behavior for existing documents: rebuild to avoid duplicate vectors.
        if has_overlap:
            changed_chunks = len(self._chunk_documents(docs))
            self.build_indexes()
            return changed_chunks

        new_chunks = self._chunk_documents(docs)
        texts = [chunk.text for chunk in new_chunks]
        embeddings = embed_texts(self.model, texts)

        for chunk, emb in zip(new_chunks, embeddings):
            chunk.embedding = emb

        added = self.retriever.add_chunks(new_chunks)
        self.chunks.extend(new_chunks)
        self.index = self.retriever.index
        self.metadata = self.retriever.metadata

        self.persist_collection()
        return added

    def build_indexes(self) -> None:
        """Backward-compatible full rebuild from current documents map."""
        if not self.embeddings_ready:
            raise RuntimeError(
                "sentence-transformers embedding model is unavailable. Install dependencies and retry."
            )

        docs = list(self.documents.values())
        rebuilt_chunks = self._chunk_documents(docs)
        texts = [chunk.text for chunk in rebuilt_chunks]
        embeddings = embed_texts(self.model, texts)
        for chunk, emb in zip(rebuilt_chunks, embeddings):
            chunk.embedding = emb

        self.chunks = rebuilt_chunks
        self.retriever.build_index(rebuilt_chunks)
        self.index = self.retriever.index
        self.metadata = self.retriever.metadata
        self.persist_collection()

    def list_documents(self) -> List[Document]:
        return list(self.documents.values())

    def _retrieve(self, query: str, k: int) -> List[Chunk]:
        if not self.embeddings_ready:
            raise RuntimeError(
                "sentence-transformers embedding model is unavailable. Install dependencies and retry."
            )

        query_embedding = embed_texts(self.model, [query]).astype("float32")
        retrieved_ids = self.retriever.search(query_embedding, k)

        context_chunks: List[Chunk] = []
        for chunkid, _distance in retrieved_ids:
            chunk = self.retriever.chunk_store.get(chunkid)
            if chunk is not None:
                context_chunks.append(chunk)
        return context_chunks

    def _build_sources(self, chunks: List[Chunk]) -> List[Dict[str, str]]:
        sources: Dict[str, Dict[str, str]] = {}
        for chunk in chunks:
            doc = self.documents.get(chunk.parentdocid)
            if doc is None:
                continue
            url = ""
            pdf_url = ""
            year = ""
            if doc.metadata:
                url = doc.metadata.get("url", "")
                pdf_url = doc.metadata.get("pdf_url", "")
                year = str(doc.metadata.get("year", ""))
            sources[doc.docid] = {
                "docid": doc.docid,
                "title": doc.title,
                "source": doc.source,
                "url": url,
                "pdf_url": pdf_url,
                "year": year,
            }
        return list(sources.values())

    def _make_openai_client(self, model_name: Optional[str]):
        return OpenAILLMClient(model=model_name)

    def query(
        self,
        query: str,
        k: int = 3,
        verbose: bool = VERBOSE,
        use_llm: bool = True,
        strict_grounding: bool = True,
        llm_model: Optional[str] = None,
    ) -> Dict:
        """Answer a query with retrieval + grounded synthesis."""
        result: Dict = {
            "query": query,
            "answer": "",
            "context_chunks": [],
            "retriever_sources": {},
            "answer_obj": None,
            "sources": [],
        }

        context_chunks = self._retrieve(query=query, k=k)
        result["context_chunks"] = context_chunks

        for chunk in context_chunks:
            result["retriever_sources"][chunk.chunkid] = "FAISS"

        if use_llm:
            try:
                llm_client = self._make_openai_client(llm_model)
                answer_obj = synthesize_answer_with_llm(
                    llm_client=llm_client,
                    question=query,
                    retrieved_chunks=context_chunks,
                    strict_grounding=strict_grounding,
                )
            except Exception as exc:  # noqa: BLE001
                fallback = synthesize_answer(query, context_chunks)
                answer_obj = Answer(
                    text=f"{fallback}\n\n(LLM synthesis unavailable: {exc})",
                    citations=[],
                    confidence="low",
                )
        else:
            answer_obj = Answer(
                text=synthesize_answer(query, context_chunks),
                citations=[],
                confidence="medium",
            )

        result["answer_obj"] = answer_obj
        result["answer"] = answer_obj.text
        result["sources"] = self._build_sources(context_chunks)

        if verbose:
            print(f"Query completed: {query}")
            print(f"Retrieved {len(context_chunks)} chunks")

        return result
