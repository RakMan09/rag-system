# Academic Research Copilot

Academic Research Copilot is a tool-augmented Retrieval-Augmented Generation (RAG) system for academic research workflows.
It lets you ingest papers from ArXiv, build a persistent local vector index, ask grounded questions with citations, and evaluate retrieval quality with a built-in benchmark runner.

## What This Project Is

This project upgrades a minimal RAG prototype into a practical research assistant with:
- Paper ingestion pipeline (ArXiv first)
- Persistent collections (documents, chunks, FAISS index, logs)
- Grounded LLM answer synthesis with inline citations
- Streamlit interface for research and evaluation
- Evaluation harness with retrieval metrics and human ratings

It is designed for local-first experimentation and reproducible RAG development.

## Core Capabilities

### 1) Research Mode
- Ingest papers by query using ArXiv API
- Filter ingestion by publication year range
- Store papers and index data in named collections
- Ask natural-language questions over ingested corpus
- Get grounded answers with inline evidence markers (`[C1]`, `[C2]`)
- Inspect evidence chunks and source links
- Export a Markdown research brief

### 2) Evaluation Mode
- Run batch benchmarks from JSON files
- Compute per-question metrics:
  - `recall_at_k`
  - `citations_count`
  - `latency_seconds`
- Review question-level outputs
- Add human ratings:
  - helpfulness (1-5)
  - citations supported (bool)
- Save eval runs to JSONL logs

### 3) Persistence
Each collection persists to disk and survives restarts:
- FAISS index
- document store
- chunk store
- config snapshot
- eval logs

## Tech Stack

- Language: Python 3.10+
- UI: Streamlit
- Vector Search: FAISS (`faiss-cpu`)
- Embeddings: `sentence-transformers` (`all-MiniLM-L6-v2`)
- LLM: OpenAI API (`openai` package)
- HTTP/API: `requests` (ArXiv Atom API)
- DataFrames/Eval: `pandas`
- Serialization: JSON / JSONL

## Project Structure

```text
academic-research-copilot/
  config.py
  data_models.py
  utils.py
  retrieval.py
  research_assistant.py
  synthesis.py
  synthesis_llm.py
  streamlit_app.py
  streamlit_ui.py
  tools/
    arxiv_client.py
  llm/
    client.py
    openai_client.py
  storage/
    index_store.py
  eval/
    runner.py
    benchmarks/
      demo.json
  data/
    collections/
      <collection_name>/
        faiss.index
        documents.json
        chunks.json
        config.json
        logs/
```

## End-to-End Flow

### A) Ingestion Flow
1. User enters ArXiv query in sidebar.
2. `tools/arxiv_client.py` calls ArXiv Atom API.
3. Results are parsed into `PaperMetadata`.
4. `PaperMetadata` is converted to `Document`.
5. `research_assistant.py` chunks documents (`utils.chunk_text`).
6. Embeddings are generated with `sentence-transformers`.
7. Chunks are added to FAISS (`retrieval.py`).
8. Documents/chunks/index/config are persisted to collection folder.

### B) QA Flow
1. User asks a question.
2. Query is embedded.
3. Top-k chunks are retrieved from FAISS.
4. `synthesis_llm.py` builds grounded prompt with labeled chunks (`[C1]...[Cn]`).
5. OpenAI model returns structured JSON answer.
6. Inline citations and citation objects are returned to UI.
7. Answer/Evidence/Papers/Export tabs render results.

### C) Evaluation Flow
1. User selects benchmark JSON.
2. `eval/runner.py` runs each question through assistant query flow.
3. Metrics are computed per row.
4. User adds human ratings in UI.
5. Logs are written to `data/collections/<name>/logs/eval_*.jsonl`.

## Setup

### 1) Clone

```bash
git clone https://github.com/RakMan09/academic-research-copilot.git
cd academic-research-copilot
```

### 2) Create virtual environment

macOS/Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Windows:

```powershell
python -m venv .venv
.venv\Scripts\activate
```

### 3) Install dependencies

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### 4) Set environment variables

Required:

```bash
export OPENAI_API_KEY="your_real_key"
```

Optional:

```bash
export OPENAI_MODEL="gpt-4o-mini"
```

Optional (to increase Hugging Face model download limits):

```bash
export HF_TOKEN="your_hf_token"
```

### 5) Run app

```bash
python -m streamlit run streamlit_app.py --server.fileWatcherType none
```

## How To Use

### Research Session
1. Choose existing collection or create a new one.
2. Ingest from ArXiv (`query`, `max papers`, `year range`).
3. Set retrieval `top-k`, strict grounding toggle, model name.
4. Ask question.
5. Validate citations in Evidence tab.
6. Export brief from Export tab.

### Evaluation Session
1. Open Evaluation tab.
2. Select benchmark (`eval/benchmarks/demo.json`).
3. Run batch.
4. Review aggregate metrics and row outputs.
5. Submit ratings and save logs.

## Benchmark Format

`eval/benchmarks/demo.json` format:

```json
[
  {
    "id": "q1",
    "question": "What does retrieval-augmented generation do?",
    "expected_sources": ["rag"],
    "notes": "Checks retrieval from sample corpus"
  }
]
```

## Data Persistence Details

Collection root:

`data/collections/<collection_name>/`

Files:
- `faiss.index`: vector index
- `documents.json`: serialized `Document` objects
- `chunks.json`: serialized `Chunk` objects
- `config.json`: config snapshot
- `logs/`: evaluation logs (`eval_*.jsonl`)

## Grounding and Citation Behavior

- Strict grounding ON:
  - Model must cite evidence chunks.
  - If evidence is insufficient, assistant refuses and asks for more ingestion.
- Strict grounding OFF:
  - Assistant still attempts citations but is less restrictive.

## Troubleshooting

### ArXiv returns HTTP 429
- Reduce `max papers` (start with 2-3)
- Wait 1-2 minutes before retry
- Retry with narrower query

### Streamlit watcher / torch warning
Run with:

```bash
python -m streamlit run streamlit_app.py --server.fileWatcherType none
```

### Wrong Python environment (Anaconda bleed-through)
Check:

```bash
which python
which pip
which streamlit
```

Expected for venv usage:
- `python` and `pip` under `.venv/...`
- Prefer `python -m streamlit` to avoid path confusion

### Embeddings unavailable
- Ensure `sentence-transformers` installed in active `.venv`
- Restart app after install

### OPENAI_API_KEY errors
- Verify key exported in same terminal session before launch

## Limitations

- Ingestion currently uses metadata + abstract (no PDF full-text parser in MVP)
- ArXiv is primary source; Semantic Scholar not yet integrated
- Citation quality depends on model adherence to structured output

## Recommended Next Enhancements

- Semantic Scholar adapter
- PDF full-text ingestion and section-aware chunking
- Reranking stage before synthesis
- Automatic citation quote-span verification
- Optional SQLite experiment tracking backend

## Final Local Verification Checklist

Run these before pushing:

```bash
python -m compileall .
python -m streamlit run streamlit_app.py --server.fileWatcherType none
```

In UI verify:
1. Create/select collection
2. ArXiv ingestion succeeds
3. Question answering returns citations
4. Evidence tab maps citations to chunks
5. Evaluation tab runs benchmark and saves logs
6. Export tab downloads Markdown brief
