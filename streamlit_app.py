"""Academic Research Copilot Streamlit application."""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path
from time import time
from typing import Dict, List

import pandas as pd
import streamlit as st

from config import APP_ICON, APP_SUBTITLE, APP_TITLE, DEFAULT_COLLECTION
from eval.runner import run_benchmark
from research_assistant import IntelligentResearchAssistant
from sample_documents import get_sample_documents
from tools.arxiv_client import search_arxiv, to_document

CITATION_PATTERN = re.compile(r"\[(C\d+)\]")

st.set_page_config(page_title=APP_TITLE, page_icon=APP_ICON, layout="wide")


@st.cache_resource
def load_assistant() -> IntelligentResearchAssistant:
    return IntelligentResearchAssistant()


def ensure_session_state() -> None:
    if "assistant" not in st.session_state:
        st.session_state.assistant = load_assistant()
    if "history" not in st.session_state:
        st.session_state.history = []
    if "last_result" not in st.session_state:
        st.session_state.last_result = None
    if "eval_df" not in st.session_state:
        st.session_state.eval_df = None
    if "eval_logs" not in st.session_state:
        st.session_state.eval_logs = None


def _collection_logs_dir(assistant: IntelligentResearchAssistant) -> Path:
    logs_dir = assistant.collection_path / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    return logs_dir


def _append_jsonl(path: Path, rows: List[Dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def _answer_with_links(answer_text: str) -> str:
    def repl(match: re.Match) -> str:
        label = match.group(1)
        return f"<a href='#evidence-{label}'>[{label}]</a>"

    return CITATION_PATTERN.sub(repl, answer_text)


def _paper_rows(assistant: IntelligentResearchAssistant) -> List[Dict]:
    rows: List[Dict] = []
    for doc in assistant.list_documents():
        meta = doc.metadata or {}
        raw_year = meta.get("year", "")
        year = str(raw_year) if raw_year is not None else ""
        rows.append(
            {
                "doc_id": doc.docid,
                "title": doc.title,
                "authors": ", ".join(meta.get("authors", [])) if isinstance(meta.get("authors"), list) else "",
                "year": year,
                "source": doc.source,
                "url": meta.get("url", ""),
                "pdf_url": meta.get("pdf_url", ""),
            }
        )
    return rows


def _load_demo_docs_once(assistant: IntelligentResearchAssistant) -> None:
    if assistant.list_documents():
        return
    sample_docs = list(get_sample_documents().values())
    try:
        assistant.ingest_documents(sample_docs)
    except RuntimeError:
        # If embeddings are unavailable, leave collection empty and show warning in UI.
        pass


def _utc_now_iso() -> str:
    """Return timezone-aware UTC timestamp in ISO format."""
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def render_sidebar(assistant: IntelligentResearchAssistant):
    with st.sidebar:
        st.header("Collections")
        collection_names = assistant.list_collections()
        current_index = collection_names.index(assistant.collection_name) if assistant.collection_name in collection_names else 0
        selected_collection = st.selectbox("Select collection", collection_names, index=current_index)
        if selected_collection != assistant.collection_name:
            assistant.load_collection(selected_collection)
            st.session_state.last_result = None

        new_collection_name = st.text_input("Create new collection", placeholder="e.g., transformers-2025")
        if st.button("Create collection", width="stretch") and new_collection_name.strip():
            assistant.create_collection(new_collection_name.strip())
            st.success(f"Created collection: {new_collection_name.strip()}")
            st.rerun()

        st.divider()
        st.header("Ingest from ArXiv")
        arxiv_query = st.text_input("Paper query", placeholder="retrieval-augmented generation")
        max_papers = st.slider("Max papers", min_value=1, max_value=30, value=5)
        year_from = st.number_input("Year from", min_value=1990, max_value=2100, value=2020, step=1)
        year_to = st.number_input("Year to", min_value=1990, max_value=2100, value=2026, step=1)

        if st.button("Ingest from ArXiv", width="stretch"):
            if not arxiv_query.strip():
                st.error("Enter a query before ingesting.")
            elif not assistant.embeddings_ready:
                st.error("Embeddings are unavailable. Install sentence-transformers and restart.")
            else:
                with st.spinner("Fetching papers from ArXiv..."):
                    try:
                        papers = search_arxiv(
                            query=arxiv_query.strip(),
                            max_results=max_papers,
                            year_from=int(year_from),
                            year_to=int(year_to),
                        )
                        documents = [to_document(paper) for paper in papers]
                        added = assistant.ingest_documents(documents)
                        st.success(f"Ingested {len(documents)} papers and added {added} chunks.")
                    except Exception as exc:  # noqa: BLE001
                        st.error(f"ArXiv ingestion failed: {exc}")

        st.divider()
        st.header("Retrieval & LLM")
        top_k = st.slider("Top-k chunks", min_value=1, max_value=10, value=3)
        strict_grounding = st.toggle("Strict grounding", value=True)
        llm_model = st.text_input("LLM model", value="gpt-4o-mini")

        st.divider()
        st.caption("Academic Research Copilot")

    return {
        "top_k": top_k,
        "strict_grounding": strict_grounding,
        "llm_model": llm_model,
    }


def render_research_mode(assistant: IntelligentResearchAssistant, settings: Dict) -> None:
    st.subheader("Research Mode")

    if not assistant.embeddings_ready:
        st.error(
            "sentence-transformers model is unavailable. Ingestion and retrieval are disabled until dependencies/model load succeed."
        )

    query_col, action_col = st.columns([5, 1])
    with query_col:
        query = st.text_input("Ask a research question", placeholder="What are recent approaches to grounded RAG evaluation?")
    with action_col:
        ask = st.button("Ask", width="stretch")

    if ask and query.strip():
        if not assistant.embeddings_ready:
            st.stop()

        st.session_state.history.append(query.strip())
        with st.spinner("Retrieving evidence and generating grounded answer..."):
            started = time()
            try:
                result = assistant.query(
                    query=query.strip(),
                    k=settings["top_k"],
                    use_llm=True,
                    strict_grounding=settings["strict_grounding"],
                    llm_model=settings["llm_model"],
                )
            except Exception as exc:  # noqa: BLE001
                st.error(f"Query failed: {exc}")
                return
            latency = time() - started

        result["latency_seconds"] = latency
        st.session_state.last_result = result

    result = st.session_state.last_result
    tabs = st.tabs(["Answer", "Evidence", "Papers", "Export", "Evaluation"])

    with tabs[0]:
        if not result:
            st.info("Run a query to generate an answer.")
        else:
            answer_obj = result.get("answer_obj")
            st.markdown(_answer_with_links(result.get("answer", "")), unsafe_allow_html=True)
            st.caption(f"Latency: {result.get('latency_seconds', 0.0):.2f}s")
            if answer_obj and answer_obj.confidence:
                st.caption(f"Confidence: {answer_obj.confidence}")
            if answer_obj and answer_obj.followups:
                st.write("Suggested follow-ups:")
                for followup in answer_obj.followups:
                    st.write(f"- {followup}")

    with tabs[1]:
        if not result:
            st.info("No evidence to display yet.")
        else:
            chunks = result.get("context_chunks", [])
            sources_by_doc = {src["docid"]: src for src in result.get("sources", [])}
            for idx, chunk in enumerate(chunks, start=1):
                label = f"C{idx}"
                source = sources_by_doc.get(chunk.parentdocid, {})
                st.markdown(f"<a id='evidence-{label}'></a>", unsafe_allow_html=True)
                with st.expander(f"[{label}] {source.get('title', chunk.parentdocid)}", expanded=(idx == 1)):
                    st.write(f"Doc ID: `{chunk.parentdocid}`")
                    st.write(f"Chunk ID: `{chunk.chunkid}`")
                    if source.get("url"):
                        st.markdown(f"Paper URL: [{source['url']}]({source['url']})")
                    if source.get("pdf_url"):
                        st.markdown(f"PDF URL: [{source['pdf_url']}]({source['pdf_url']})")
                    st.text_area(f"Chunk {idx}", chunk.text, height=180, disabled=True, key=f"ev_{chunk.chunkid}")

    with tabs[2]:
        paper_rows = _paper_rows(assistant)
        if not paper_rows:
            st.info("No papers ingested yet.")
        else:
            st.dataframe(pd.DataFrame(paper_rows), width="stretch")

    with tabs[3]:
        if not result:
            st.info("Run a query first to export a brief.")
        else:
            sources = result.get("sources", [])
            citations = getattr(result.get("answer_obj"), "citations", []) or []
            brief_lines = [
                f"# {APP_TITLE}",
                "",
                f"Generated: {_utc_now_iso()}",
                "",
                "## Question",
                result.get("query", ""),
                "",
                "## Grounded Answer",
                result.get("answer", ""),
                "",
                "## Citations",
            ]
            if citations:
                for c in citations:
                    brief_lines.append(f"- {c.doc_id} :: {c.chunk_id}")
            else:
                brief_lines.append("- No structured citations parsed.")

            brief_lines.extend(["", "## Sources"])
            for src in sources:
                brief_lines.append(f"- {src['docid']}: {src['title']} ({src.get('url', '')})")

            brief_text = "\n".join(brief_lines)
            st.download_button(
                label="Download research brief (.md)",
                data=brief_text.encode("utf-8"),
                file_name="papersense_research_brief.md",
                mime="text/markdown",
            )
            st.code(brief_text, language="markdown")

    with tabs[4]:
        render_evaluation_mode(assistant, settings)


def render_evaluation_mode(assistant: IntelligentResearchAssistant, settings: Dict) -> None:
    st.subheader("Evaluation Mode")

    benchmark_dir = Path("eval/benchmarks")
    benchmark_files = sorted([p for p in benchmark_dir.glob("*.json")])
    benchmark_options = [str(p) for p in benchmark_files]

    if not benchmark_options:
        st.warning("No benchmark JSON files found in eval/benchmarks/.")
        return

    selected_benchmark = st.selectbox("Benchmark file", benchmark_options)

    if st.button("Run batch", key="run_batch", width="content"):
        with st.spinner("Running benchmark..."):
            try:
                df, logs = run_benchmark(assistant=assistant, benchmark_path=selected_benchmark, k=settings["top_k"])
                st.session_state.eval_df = df
                st.session_state.eval_logs = logs
            except Exception as exc:  # noqa: BLE001
                st.error(f"Benchmark failed: {exc}")
                return

    df = st.session_state.eval_df
    logs = st.session_state.eval_logs
    if df is None or logs is None:
        st.info("Run a benchmark to see metrics and submit ratings.")
        return

    st.dataframe(df, width="stretch")
    metric_cols = st.columns(3)
    metric_cols[0].metric("Mean Recall@k", f"{df['recall_at_k'].mean():.3f}")
    metric_cols[1].metric("Mean Citations", f"{df['citations_count'].mean():.2f}")
    metric_cols[2].metric("Mean Latency (s)", f"{df['latency_seconds'].mean():.2f}")

    st.markdown("### Human Ratings")
    ratings_payload: List[Dict] = []
    for row in logs:
        qid = row.get("id", "")
        with st.expander(f"Rate {qid}: {row.get('question', '')}"):
            helpfulness = st.slider(
                "Helpfulness (1-5)",
                min_value=1,
                max_value=5,
                value=3,
                key=f"help_{qid}",
            )
            citations_supported = st.checkbox(
                "Citations supported by evidence",
                value=True,
                key=f"supported_{qid}",
            )
            ratings_payload.append(
                {
                    "id": qid,
                    "question": row.get("question", ""),
                    "helpfulness": helpfulness,
                    "citations_supported": citations_supported,
                    "timestamp": _utc_now_iso(),
                }
            )

    if st.button("Save evaluation logs", key="save_eval_logs"):
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        out_path = _collection_logs_dir(assistant) / f"eval_{timestamp}.jsonl"

        merged_rows: List[Dict] = []
        ratings_by_id = {r["id"]: r for r in ratings_payload}
        for row in logs:
            combined = dict(row)
            combined["human_rating"] = ratings_by_id.get(row.get("id", ""), {})
            merged_rows.append(combined)

        _append_jsonl(out_path, merged_rows)
        st.success(f"Saved evaluation logs to {out_path}")


def render_header() -> None:
    st.title(APP_TITLE)
    st.caption(APP_SUBTITLE)


def main() -> None:
    ensure_session_state()
    assistant: IntelligentResearchAssistant = st.session_state.assistant

    # Preserve existing behavior by bootstrapping demo docs when collection is empty.
    _load_demo_docs_once(assistant)

    render_header()
    settings = render_sidebar(assistant)
    render_research_mode(assistant, settings)


if __name__ == "__main__":
    main()
