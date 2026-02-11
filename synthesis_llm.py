"""Grounded LLM synthesis with explicit chunk citations."""

from __future__ import annotations

import json
import re
from typing import Dict, List, Tuple

from data_models import Answer, Chunk, SourceChunkCitation
from llm.client import LLMClient

CITATION_PATTERN = re.compile(r"\[(C\d+)\]")


def _build_prompt(question: str, retrieved_chunks: List[Chunk], strict_grounding: bool) -> Tuple[str, Dict[str, Chunk]]:
    label_to_chunk: Dict[str, Chunk] = {}
    labeled_chunks: List[str] = []

    for idx, chunk in enumerate(retrieved_chunks, start=1):
        label = f"C{idx}"
        label_to_chunk[label] = chunk
        title = chunk.metadata.get("title", "") if chunk.metadata else ""
        labeled_chunks.append(
            f"[{label}] doc_id={chunk.parentdocid} chunk_id={chunk.chunkid} title={title}\n"
            f"text=\"\"\"{chunk.text}\"\"\""
        )

    grounding_instruction = (
        "Strict grounding is ON. If evidence is insufficient, you must refuse and explain what papers to ingest next."
        if strict_grounding
        else "Strict grounding is OFF. Still cite evidence and avoid unsupported claims."
    )

    prompt = (
        "You are Academic Research Copilot, an academic research copilot.\n"
        "Use only the evidence chunks below.\n"
        f"{grounding_instruction}\n\n"
        "Return valid JSON with keys: answer, citations, followups, confidence.\n"
        "- citations must be a list of objects with doc_id, chunk_id, quote.\n"
        "- confidence must be one of: low, medium, high.\n"
        "- Include inline citation labels like [C1], [C2] in answer text for factual claims.\n"
        "- If refusing, set confidence='low' and citations=[].\n\n"
        f"Question: {question}\n\n"
        "Evidence Chunks:\n"
        + "\n\n".join(labeled_chunks)
    )
    return prompt, label_to_chunk


def _fallback_answer(raw_text: str, label_to_chunk: Dict[str, Chunk], strict_grounding: bool) -> Answer:
    labels = CITATION_PATTERN.findall(raw_text or "")
    citations: List[SourceChunkCitation] = []
    for label in labels:
        chunk = label_to_chunk.get(label)
        if chunk is not None:
            citations.append(SourceChunkCitation(doc_id=chunk.parentdocid, chunk_id=chunk.chunkid))

    if strict_grounding and not citations:
        refusal = (
            "I don't have enough evidence in the ingested papers to answer. "
            "Try ingesting more papers about this topic."
        )
        return Answer(text=refusal, citations=[], followups=["Ingest more relevant papers from ArXiv."], confidence="low")

    return Answer(text=raw_text.strip(), citations=citations, confidence="medium")


def synthesize_answer_with_llm(
    llm_client: LLMClient,
    question: str,
    retrieved_chunks: List[Chunk],
    strict_grounding: bool = True,
) -> Answer:
    """Generate a grounded answer with citations mapped to retrieved chunks."""
    if not retrieved_chunks:
        refusal = (
            "I don't have enough evidence in the ingested papers to answer. "
            "Try ingesting more papers about this topic."
        )
        return Answer(text=refusal, citations=[], followups=["Ingest relevant papers from ArXiv first."], confidence="low")

    prompt, label_to_chunk = _build_prompt(question, retrieved_chunks, strict_grounding)
    raw = llm_client.generate(prompt)

    try:
        parsed = json.loads(raw)
        answer_text = str(parsed.get("answer", "")).strip()
        citation_payloads = parsed.get("citations", []) if isinstance(parsed, dict) else []
        citations: List[SourceChunkCitation] = []

        for item in citation_payloads:
            doc_id = item.get("doc_id")
            chunk_id = item.get("chunk_id")
            quote = item.get("quote")
            if not doc_id or not chunk_id:
                continue
            citations.append(SourceChunkCitation(doc_id=doc_id, chunk_id=chunk_id, quote=quote))

        if strict_grounding and (not citations or not answer_text):
            refusal = (
                "I don't have enough evidence in the ingested papers to answer. "
                "Try ingesting more papers about this topic."
            )
            return Answer(text=refusal, citations=[], followups=["Ingest more targeted papers for this question."], confidence="low")

        followups = parsed.get("followups", []) if isinstance(parsed.get("followups", []), list) else []
        confidence = parsed.get("confidence") if isinstance(parsed, dict) else None
        return Answer(
            text=answer_text or raw.strip(),
            citations=citations,
            followups=[str(f) for f in followups],
            confidence=str(confidence) if confidence else None,
        )
    except json.JSONDecodeError:
        return _fallback_answer(raw, label_to_chunk, strict_grounding)
