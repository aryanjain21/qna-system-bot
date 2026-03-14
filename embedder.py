"""
Embedding generation using a local SentenceTransformer model.

No API key is required. The model (~90 MB) is downloaded automatically
from HuggingFace on the first run and cached locally.

Default model: all-MiniLM-L6-v2
  - 384-dimensional dense vectors
  - Fast inference, good semantic similarity performance
  - License: Apache 2.0
"""
import logging
from typing import List

from sentence_transformers import SentenceTransformer

from config import EMBEDDING_MODEL

logger = logging.getLogger(__name__)

# Singleton model instance — loaded once and reused across calls
_model: SentenceTransformer = None


def _get_model() -> SentenceTransformer:
    """Lazily load and cache the SentenceTransformer model."""
    global _model
    if _model is None:
        logger.info("Loading embedding model: %s  (first run may download ~90 MB)", EMBEDDING_MODEL)
        _model = SentenceTransformer(EMBEDDING_MODEL)
        logger.info("Embedding model loaded.")
    return _model


def embed_texts(texts: List[str]) -> List[List[float]]:
    """
    Generate embedding vectors for a list of text strings.

    Args:
        texts: List of strings to embed. Empty strings are replaced with a
               single space to avoid library errors.

    Returns:
        List of float lists, one per input text.
    """
    model = _get_model()
    # Guard against empty strings which can cause issues in some versions
    safe_texts = [t if t.strip() else " " for t in texts]
    embeddings = model.encode(
        safe_texts,
        batch_size=64,
        show_progress_bar=False,
        convert_to_numpy=True,
    )
    return embeddings.tolist()


def embed_query(query: str) -> List[float]:
    """
    Embed a single query string.

    Convenience wrapper around :func:`embed_texts` for single-item use.
    """
    return embed_texts([query])[0]
