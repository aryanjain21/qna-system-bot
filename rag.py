"""
RAG (Retrieval-Augmented Generation) pipeline.

Orchestrates the full question-answering flow:
  1. Embed the user query
  2. Retrieve the most semantically similar chunks from the vector store
  3. Pass chunks as context to the LLM to generate a grounded answer
  4. Return the answer together with deduplicated source URLs
"""
import logging
from typing import Any, Dict, List

from config import TOP_K
from embedder import embed_query
from llm import generate_answer
from vectorstore import query as vector_query

logger = logging.getLogger(__name__)


def answer_question(question: str, top_k: int = TOP_K) -> Dict[str, Any]:
    """
    Run the full RAG pipeline for a user question.

    Args:
        question: The user's natural-language question.
        top_k:    Number of chunks to retrieve for context (overrides TOP_K).

    Returns:
        A dict with:
          - ``answer``      (str)  — generated answer text
          - ``sources``     (list) — list of ``{"url": ..., "title": ...}`` dicts
          - ``chunks_used`` (int)  — number of context chunks passed to the LLM
    """
    question = question.strip()
    if not question:
        return {
            "answer": "Please provide a non-empty question.",
            "sources": [],
            "chunks_used": 0,
        }

    logger.info("Processing question: %r", question)

    # ── Step 1: Embed the query ──────────────────────────────────────────────
    query_embedding = embed_query(question)

    # ── Step 2: Retrieve relevant chunks ────────────────────────────────────
    results = vector_query(embedding=query_embedding, top_k=top_k)

    if not results:
        return {
            "answer": (
                "The knowledge base appears to be empty. "
                "Please run the ingestion pipeline first:\n\n"
                "    python ingest.py"
            ),
            "sources": [],
            "chunks_used": 0,
        }

    logger.info("Retrieved %d context chunks.", len(results))

    # ── Step 3: Generate answer from context ─────────────────────────────────
    answer = generate_answer(context_chunks=results, question=question)

    # ── Step 4: Collect unique source URLs (preserving relevance order) ──────
    seen_urls: set = set()
    sources: List[Dict[str, str]] = []
    for chunk in results:
        url = chunk.get("url", "")
        if url and url not in seen_urls:
            seen_urls.add(url)
            sources.append({"url": url, "title": chunk.get("title", url)})

    return {
        "answer": answer,
        "sources": sources,
        "chunks_used": len(results),
    }
