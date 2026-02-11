"""Evaluation runner for Academic Research Copilot."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Dict, List, Tuple

import pandas as pd


def _normalize_expected_sources(payload: Dict) -> List[str]:
    values = payload.get("expected_sources", [])
    if isinstance(values, list):
        return [str(v) for v in values]
    return []


def run_benchmark(assistant, benchmark_path: str, k: int = 3) -> Tuple[pd.DataFrame, List[Dict]]:
    """Run benchmark questions and return dataframe + raw log rows."""
    path = Path(benchmark_path)
    with path.open("r", encoding="utf-8") as f:
        benchmark = json.load(f)

    rows: List[Dict] = []
    for item in benchmark:
        qid = item.get("id", "")
        question = item.get("question", "")
        expected_sources = _normalize_expected_sources(item)

        started = time.time()
        result = assistant.query(question, k=k, use_llm=True, strict_grounding=True)
        ended = time.time()

        retrieved_doc_ids = [chunk.parentdocid for chunk in result.get("context_chunks", [])]
        matched = set(expected_sources).intersection(set(retrieved_doc_ids))
        recall = (len(matched) / len(expected_sources)) if expected_sources else 0.0

        answer_obj = result.get("answer_obj")
        citations_count = len(getattr(answer_obj, "citations", []) or [])

        rows.append(
            {
                "id": qid,
                "question": question,
                "expected_sources": expected_sources,
                "retrieved_doc_ids": retrieved_doc_ids,
                "matched_sources": sorted(matched),
                "recall_at_k": recall,
                "citations_count": citations_count,
                "latency_seconds": round(ended - started, 3),
                "answer": result.get("answer", ""),
                "notes": item.get("notes", ""),
            }
        )

    dataframe = pd.DataFrame(rows)
    return dataframe, rows
