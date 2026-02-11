"""ArXiv ingestion client using Atom feed API."""

from __future__ import annotations

import hashlib
import random
import time
from typing import Dict, List, Optional
import xml.etree.ElementTree as ET

import requests

from config import DATA_DIR
from data_models import Document, PaperMetadata
from storage.index_store import load_json, save_json

ARXIV_API_URL = "https://export.arxiv.org/api/query"
ARXIV_NS = {"atom": "http://www.w3.org/2005/Atom"}
CACHE_PATH = DATA_DIR / "arxiv_cache.json"
CACHE_TTL_SECONDS = 60 * 60 * 6
REQUEST_HEADERS = {
    "User-Agent": "AcademicResearchCopilot/1.0 (+https://github.com/RakMan09/academic-research-copilot)"
}


def _cache_key(query: str, max_results: int, year_from: Optional[int], year_to: Optional[int]) -> str:
    raw = f"{query}|{max_results}|{year_from}|{year_to}".encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _extract_arxiv_id(id_url: str) -> str:
    value = id_url.rsplit("/", 1)[-1]
    return value.split("v")[0]


def _parse_year(published: str) -> Optional[int]:
    if not published:
        return None
    try:
        return int(published[:4])
    except ValueError:
        return None


def _load_cache() -> Dict[str, Dict]:
    return load_json(CACHE_PATH, default={}) or {}


def _save_cache(cache: Dict[str, Dict]) -> None:
    save_json(cache, CACHE_PATH)


def _filter_year(papers: List[PaperMetadata], year_from: Optional[int], year_to: Optional[int]) -> List[PaperMetadata]:
    filtered: List[PaperMetadata] = []
    for paper in papers:
        if year_from is not None and (paper.year is None or paper.year < year_from):
            continue
        if year_to is not None and (paper.year is None or paper.year > year_to):
            continue
        filtered.append(paper)
    return filtered


def _request_with_retries(params: Dict[str, str], timeout_seconds: int) -> requests.Response:
    retries = 5
    base_delay = 1.5
    for attempt in range(retries):
        response = requests.get(ARXIV_API_URL, params=params, headers=REQUEST_HEADERS, timeout=timeout_seconds)
        if response.status_code != 429:
            response.raise_for_status()
            return response

        retry_after = response.headers.get("Retry-After")
        if retry_after and retry_after.isdigit():
            delay = float(retry_after)
        else:
            delay = base_delay * (2**attempt) + random.uniform(0.0, 0.8)
        time.sleep(delay)

    raise RuntimeError(
        "ArXiv API is rate-limiting requests (HTTP 429). "
        "Please wait 1-2 minutes, reduce max papers, and retry."
    )


def search_arxiv(
    query: str,
    max_results: int = 10,
    year_from: Optional[int] = None,
    year_to: Optional[int] = None,
    timeout_seconds: int = 30,
) -> List[PaperMetadata]:
    """Search ArXiv and return parsed paper metadata objects."""
    cache = _load_cache()
    key = _cache_key(query, max_results, year_from, year_to)

    cached = cache.get(key)
    now = int(time.time())
    if cached and now - int(cached.get("ts", 0)) < CACHE_TTL_SECONDS:
        return [PaperMetadata.from_dict(item) for item in cached.get("papers", [])]

    params = {
        "search_query": f"all:{query}",
        "start": "0",
        "max_results": str(max_results),
        "sortBy": "relevance",
        "sortOrder": "descending",
    }

    response = _request_with_retries(params=params, timeout_seconds=timeout_seconds)

    root = ET.fromstring(response.text)
    papers: List[PaperMetadata] = []

    for entry in root.findall("atom:entry", ARXIV_NS):
        id_text = (entry.findtext("atom:id", default="", namespaces=ARXIV_NS) or "").strip()
        title = " ".join((entry.findtext("atom:title", default="", namespaces=ARXIV_NS) or "").split())
        abstract = " ".join((entry.findtext("atom:summary", default="", namespaces=ARXIV_NS) or "").split())
        published = (entry.findtext("atom:published", default="", namespaces=ARXIV_NS) or "").strip()

        links = entry.findall("atom:link", ARXIV_NS)
        pdf_url = ""
        html_url = id_text
        for link in links:
            href = link.attrib.get("href", "")
            title_attr = link.attrib.get("title", "")
            rel = link.attrib.get("rel", "")
            if title_attr == "pdf" or (rel == "related" and href.endswith(".pdf")):
                pdf_url = href
            if rel == "alternate":
                html_url = href

        authors = []
        for author in entry.findall("atom:author", ARXIV_NS):
            name = (author.findtext("atom:name", default="", namespaces=ARXIV_NS) or "").strip()
            if name:
                authors.append(name)

        if not id_text or not title:
            continue

        arxiv_id = _extract_arxiv_id(id_text)
        papers.append(
            PaperMetadata(
                arxiv_id=arxiv_id,
                title=title,
                authors=authors,
                year=_parse_year(published),
                abstract=abstract,
                url=html_url,
                pdf_url=pdf_url,
            )
        )

    papers = _filter_year(papers, year_from=year_from, year_to=year_to)
    cache[key] = {"ts": now, "papers": [p.to_dict() for p in papers]}
    _save_cache(cache)
    return papers


def to_document(paper: PaperMetadata) -> Document:
    """Convert paper metadata to indexable Document."""
    year_text = str(paper.year) if paper.year is not None else "unknown"
    authors_text = ", ".join(paper.authors[:8])
    content = (
        f"Title: {paper.title}\n"
        f"Authors: {authors_text}\n"
        f"Year: {year_text}\n"
        f"ArXiv ID: {paper.arxiv_id}\n"
        f"URL: {paper.url}\n"
        f"PDF: {paper.pdf_url}\n\n"
        f"Abstract:\n{paper.abstract}"
    )
    return Document(
        docid=f"arxiv:{paper.arxiv_id}",
        title=paper.title,
        content=content,
        source="arxiv",
        doctype="paper",
        metadata=paper.to_dict(),
    )
