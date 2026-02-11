"""Configuration management for Academic Research Copilot RAG system."""

import os
from pathlib import Path

# Project paths
PROJECT_ROOT = Path(__file__).parent
DATA_DIR = PROJECT_ROOT / "data"
COLLECTIONS_DIR = DATA_DIR / "collections"
MODELS_DIR = PROJECT_ROOT / "models"
DEFAULT_COLLECTION = "default"

# Ensure directories exist
DATA_DIR.mkdir(exist_ok=True)
COLLECTIONS_DIR.mkdir(exist_ok=True)
MODELS_DIR.mkdir(exist_ok=True)
(COLLECTIONS_DIR / DEFAULT_COLLECTION / "logs").mkdir(parents=True, exist_ok=True)

# ============================================================================
# EMBEDDING CONFIGURATION
# ============================================================================
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
EMBEDDING_DIM = 384

# ============================================================================
# CHUNKING CONFIGURATION
# ============================================================================
CHUNK_SIZE = 500  # Words per chunk
CHUNK_OVERLAP = 50  # Overlap between chunks

# ============================================================================
# RETRIEVAL CONFIGURATION
# ============================================================================
DEFAULT_K = 3  # Default number of results
MAX_K = 10  # Maximum number of results

# ============================================================================
# SYNTHESIS CONFIGURATION
# ============================================================================
MAX_SENTENCES_PER_CHUNK = 2
MAX_INFO_ITEMS = 3

# ============================================================================
# STREAMLIT CONFIGURATION
# ============================================================================
APP_TITLE = "Academic Research Copilot"
APP_SUBTITLE = "Grounded answers with citations from ingested academic papers"
APP_ICON = "📚"

# ============================================================================
# LLM CONFIGURATION
# ============================================================================
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
LLM_TIMEOUT_SECONDS = 45
LLM_MAX_RETRIES = 3

# ============================================================================
# LOGGING CONFIGURATION
# ============================================================================
LOG_LEVEL = "INFO"
VERBOSE = False

# ============================================================================
# Mode configuration
# ============================================================================
MODE = "production"  # "demo" or "production"


def get_config_dict():
    """Return all configuration as a dictionary."""
    return {
        "embedding_model": EMBEDDING_MODEL,
        "embedding_dim": EMBEDDING_DIM,
        "chunk_size": CHUNK_SIZE,
        "chunk_overlap": CHUNK_OVERLAP,
        "default_k": DEFAULT_K,
        "max_k": MAX_K,
        "max_sentences_per_chunk": MAX_SENTENCES_PER_CHUNK,
        "max_info_items": MAX_INFO_ITEMS,
        "mode": MODE,
        "default_collection": DEFAULT_COLLECTION,
    }
