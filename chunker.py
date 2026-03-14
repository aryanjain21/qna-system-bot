"""
Text chunking utilities.

Splits long page text into overlapping word-based chunks that are small
enough to embed efficiently and meaningful enough to carry context.

Strategy: sliding window over the word list.
  - CHUNK_SIZE  = number of words per chunk  (~500 words ≈ 2-3 paragraphs)
  - CHUNK_OVERLAP = number of words shared between adjacent chunks (~50)
"""
from dataclasses import dataclass
from typing import Generator, List

from config import CHUNK_OVERLAP, CHUNK_SIZE


@dataclass
class Chunk:
    """A text chunk derived from a crawled page."""
    chunk_id: str    # Globally unique identifier
    doc_id: str      # Parent page identifier
    url: str         # Source URL
    title: str       # Page title
    text: str        # Chunk text content


# ── Internal helpers ─────────────────────────────────────────────────────────

def _sliding_window(
    text: str,
    chunk_size: int = CHUNK_SIZE,
    overlap: int = CHUNK_OVERLAP,
) -> Generator[str, None, None]:
    """
    Yield consecutive word-based chunks with a sliding window.

    Args:
        text:       Input text to split.
        chunk_size: Maximum words per chunk.
        overlap:    Number of words to repeat at the start of each new chunk.

    Yields:
        Chunk text strings.
    """
    words = text.split()
    if not words:
        return

    start = 0
    while start < len(words):
        end = min(start + chunk_size, len(words))
        yield " ".join(words[start:end])
        if end >= len(words):
            break
        start += chunk_size - overlap  # advance by (chunk_size - overlap) words


# ── Public API ────────────────────────────────────────────────────────────────

def chunk_page(doc_id: str, url: str, title: str, text: str) -> List[Chunk]:
    """
    Split a single page's text into overlapping :class:`Chunk` objects.

    Args:
        doc_id: Unique identifier for the parent page (e.g. MD5 of URL).
        url:    Canonical URL of the page.
        title:  Page title.
        text:   Full cleaned text from the page.

    Returns:
        A list of :class:`Chunk` objects ready for embedding.
    """
    chunks: List[Chunk] = []
    for i, chunk_text in enumerate(_sliding_window(text)):
        chunks.append(
            Chunk(
                chunk_id=f"{doc_id}_chunk_{i}",
                doc_id=doc_id,
                url=url,
                title=title,
                text=chunk_text,
            )
        )
    return chunks
