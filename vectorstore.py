"""
ChromaDB vector store interface.

Handles storing, upserting, and querying document chunks using cosine
similarity. Data is persisted to disk so the knowledge base survives
restarts without re-ingestion.
"""
import logging
from typing import Any, Dict, List, Optional

import chromadb

from config import CHROMA_DB_PATH, COLLECTION_NAME, TOP_K
from chunker import Chunk

logger = logging.getLogger(__name__)

# Singletons — created once per process
_client: Any = None
_collection: Any = None


def _get_client() -> chromadb.PersistentClient:
    global _client
    if _client is None:
        logger.info("Initialising ChromaDB at: %s", CHROMA_DB_PATH)
        _client = chromadb.PersistentClient(path=CHROMA_DB_PATH)
    return _client


def _get_collection():
    global _collection
    if _collection is None:
        client = _get_client()
        _collection = client.get_or_create_collection(
            name=COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
        )
        logger.info(
            "Collection '%s' ready (%d chunks stored).",
            COLLECTION_NAME,
            _collection.count(),
        )
    return _collection


# ── Public write API ──────────────────────────────────────────────────────────

def add_chunks(chunks: List[Chunk], embeddings: List[List[float]]) -> None:
    """
    Add (or update) a batch of chunks in the vector store.

    Uses *upsert* so the function is idempotent — running ingest twice
    will not create duplicate entries.

    Args:
        chunks:     List of :class:`~chunker.Chunk` objects.
        embeddings: Corresponding embedding vectors (same order).
    """
    collection = _get_collection()
    collection.upsert(
        ids=[c.chunk_id for c in chunks],
        embeddings=embeddings,
        documents=[c.text for c in chunks],
        metadatas=[
            {"url": c.url, "title": c.title, "doc_id": c.doc_id}
            for c in chunks
        ],
    )
    logger.debug("Upserted %d chunks into the collection.", len(chunks))


# ── Public read API ───────────────────────────────────────────────────────────

def query(embedding: List[float], top_k: int = TOP_K) -> List[Dict[str, Any]]:
    """
    Find the *top_k* most similar chunks for a query embedding.

    Args:
        embedding: Query vector produced by :func:`embedder.embed_query`.
        top_k:     Number of results to return.

    Returns:
        List of dicts with keys ``text``, ``url``, ``title``, ``distance``.
        Sorted by ascending cosine distance (most similar first).
        Returns an empty list if the collection is empty.
    """
    collection = _get_collection()
    total = collection.count()
    if total == 0:
        logger.warning("Collection is empty — run `python ingest.py` first.")
        return []

    results = collection.query(
        query_embeddings=[embedding],
        n_results=min(top_k, total),
        include=["documents", "metadatas", "distances"],
    )

    output: List[Dict[str, Any]] = []
    for doc, meta, dist in zip(
        results["documents"][0],
        results["metadatas"][0],
        results["distances"][0],
    ):
        output.append(
            {
                "text": doc,
                "url": meta.get("url", ""),
                "title": meta.get("title", ""),
                "distance": dist,
            }
        )
    return output


def count() -> int:
    """Return the total number of chunks stored in the collection."""
    return _get_collection().count()


def reset_collection() -> None:
    """
    Delete and re-create the collection, removing all stored chunks.

    Use with caution — you will need to re-run ``ingest.py`` afterwards.
    """
    global _collection
    client = _get_client()
    try:
        client.delete_collection(COLLECTION_NAME)
        logger.info("Deleted collection '%s'.", COLLECTION_NAME)
    except Exception:
        pass  # Collection may not exist yet
    _collection = None
    _get_collection()  # Re-create empty collection
    logger.info("Collection reset successfully.")
