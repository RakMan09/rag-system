"""Persistence helpers for FAISS index and JSON artifacts."""

import json
from pathlib import Path
from typing import Any, Optional

import faiss


def save_faiss_index(index: Optional[faiss.Index], path: Path) -> None:
    """Persist a FAISS index to disk when present."""
    if index is None:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(path))


def load_faiss_index(path: Path) -> Optional[faiss.Index]:
    """Load a FAISS index if the file exists."""
    if not path.exists():
        return None
    return faiss.read_index(str(path))


def save_json(obj: Any, path: Path) -> None:
    """Save object as UTF-8 JSON with indentation."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def load_json(path: Path, default: Any = None) -> Any:
    """Load JSON if present, otherwise return default."""
    if not path.exists():
        return default
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)
