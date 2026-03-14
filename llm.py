"""
LLM interface supporting multiple providers.

Supported providers (set LLM_PROVIDER in .env):
  - "openai"  — OpenAI Chat Completions API (requires OPENAI_API_KEY)
  - "ollama"  — Local Ollama server (free, no API key; install from ollama.com)
  - "none"    — No LLM; returns the top retrieved chunk directly (good for testing)

The answer is generated ONLY from the supplied context — the model is
instructed not to use its own knowledge to prevent hallucination.
"""
import logging
from typing import List, Dict, Any

import requests as http_requests

from config import (
    LLM_PROVIDER,
    OPENAI_API_KEY,
    OPENAI_BASE_URL,
    OPENAI_MODEL,
    OLLAMA_BASE_URL,
    OLLAMA_MODEL,
)

logger = logging.getLogger(__name__)

# System instruction sent to every LLM call
_SYSTEM_PROMPT = (
    "You are a precise support assistant. "
    "Answer the user's question using ONLY the context passages provided below. "
    "If the answer is not contained in the context, respond with exactly: "
    "'I couldn't find information about that in the available documentation.' "
    "Do not use your general knowledge. Be concise and factual."
)


# ── Provider implementations ─────────────────────────────────────────────────

def _openai_generate(context: str, question: str) -> str:
    """Call the OpenAI Chat Completions API."""
    if not OPENAI_API_KEY:
        raise ValueError(
            "OPENAI_API_KEY is not set. "
            "Add it to your .env file or set LLM_PROVIDER=ollama / LLM_PROVIDER=none."
        )
    try:
        from openai import OpenAI
        client = OpenAI(api_key=OPENAI_API_KEY, base_url=OPENAI_BASE_URL)
        response = client.chat.completions.create(
            model=OPENAI_MODEL,
            messages=[
                {"role": "system", "content": _SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": f"Context:\n{context}\n\nQuestion: {question}",
                },
            ],
            temperature=0.2,
            max_tokens=512,
        )
        return response.choices[0].message.content.strip()
    except Exception as exc:
        logger.error("OpenAI generation failed: %s", exc)
        raise


def _ollama_generate(context: str, question: str) -> str:
    """Call a locally running Ollama server."""
    full_prompt = (
        f"{_SYSTEM_PROMPT}\n\n"
        f"Context:\n{context}\n\n"
        f"Question: {question}\n\n"
        f"Answer:"
    )
    try:
        resp = http_requests.post(
            f"{OLLAMA_BASE_URL}/api/generate",
            json={
                "model": OLLAMA_MODEL,
                "prompt": full_prompt,
                "stream": False,
            },
            timeout=120,
        )
        resp.raise_for_status()
        return resp.json().get("response", "").strip()
    except Exception as exc:
        logger.error("Ollama generation failed: %s", exc)
        raise


# ── Public API ────────────────────────────────────────────────────────────────

def generate_answer(context_chunks: List[Dict[str, Any]], question: str) -> str:
    """
    Build a prompt from retrieved chunks and generate an answer.

    Args:
        context_chunks: Ordered list of result dicts from the vector store,
                        each containing at least ``text``, ``url``, ``title``.
        question:       The user's question string.

    Returns:
        A generated answer string, or a fallback message if no LLM is set.
    """
    if not context_chunks:
        return (
            "I couldn't find relevant information to answer your question. "
            "Please ensure the knowledge base has been ingested (`python ingest.py`)."
        )

    # Build numbered context block from top chunks
    context_parts = [
        f"[Source {i}: {chunk['title']}]\n{chunk['text']}"
        for i, chunk in enumerate(context_chunks, 1)
    ]
    context = "\n\n---\n\n".join(context_parts)

    provider = LLM_PROVIDER.strip().lower()
    if provider == "openai":
        return _openai_generate(context, question)
    elif provider == "ollama":
        return _ollama_generate(context, question)
    else:
        # "none" mode — surface the best matching chunk directly
        logger.info("LLM_PROVIDER='none': returning top retrieved chunk as answer.")
        top = context_chunks[0]
        return (
            f"Here is the most relevant passage from the knowledge base:\n\n"
            f"{top['text']}\n\n"
            f"Source: {top['url']}"
        )
