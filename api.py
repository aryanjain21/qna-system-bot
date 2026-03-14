"""
FastAPI application — the Q&A bot REST API.

Endpoints:
  POST /ask      — Answer a question using the RAG pipeline
  GET  /health   — Liveness check
  GET  /stats    — Knowledge base statistics

Run with:
    python api.py
    # or
    uvicorn api:app --reload --port 8000

Interactive docs available at:
    http://localhost:8000/docs   (Swagger UI)
    http://localhost:8000/redoc  (ReDoc)
"""
import logging
import sys
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from config import API_HOST, API_PORT, TOP_K
from rag import answer_question
from vectorstore import count as db_count

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger(__name__)


# ── Pydantic models ──────────────────────────────────────────────────────────

class AskRequest(BaseModel):
    question: str = Field(
        ...,
        min_length=1,
        max_length=1000,
        description="The question to answer",
        examples=["What is a Python list comprehension?"],
    )
    top_k: int = Field(
        default=TOP_K,
        ge=1,
        le=20,
        description="Number of context chunks to retrieve (1-20)",
    )


class Source(BaseModel):
    url: str
    title: str


class AskResponse(BaseModel):
    question: str
    answer: str
    sources: list[Source]
    chunks_used: int


class HealthResponse(BaseModel):
    status: str
    chunks_in_db: int


class StatsResponse(BaseModel):
    chunks_stored: int
    ready: bool
    message: str


# ── Application lifecycle ────────────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Q&A Bot API starting up...")
    try:
        chunk_count = db_count()
        if chunk_count == 0:
            logger.warning(
                "Knowledge base is EMPTY. "
                "Run `python ingest.py` before sending questions."
            )
        else:
            logger.info("Knowledge base ready: %d chunks loaded.", chunk_count)
    except Exception as exc:
        logger.warning("Could not check DB at startup: %s", exc)
    yield
    logger.info("Q&A Bot API shut down.")


# ── App instance ─────────────────────────────────────────────────────────────

app = FastAPI(
    title="RAG Q&A Support Bot",
    description=(
        "A Retrieval-Augmented Generation bot that answers questions "
        "based on crawled website content.\n\n"
        "**Workflow:** Crawl → Chunk → Embed → Store → Retrieve → Generate\n\n"
        "Run `python ingest.py` to populate the knowledge base before querying."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

# Allow all origins for local development — tighten for production
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


# ── Routes ───────────────────────────────────────────────────────────────────

@app.get("/health", response_model=HealthResponse, tags=["Utility"])
async def health_check():
    """Liveness check — confirms the API is running and reports KB size."""
    return HealthResponse(status="ok", chunks_in_db=db_count())


@app.get("/stats", response_model=StatsResponse, tags=["Utility"])
async def stats():
    """Knowledge base statistics — use this to verify ingestion succeeded."""
    chunk_count = db_count()
    return StatsResponse(
        chunks_stored=chunk_count,
        ready=chunk_count > 0,
        message=(
            "Knowledge base is ready."
            if chunk_count > 0
            else "Knowledge base is empty. Run `python ingest.py` first."
        ),
    )


@app.post("/ask", response_model=AskResponse, tags=["Q&A"])
async def ask(request: AskRequest):
    """
    Answer a question using the RAG pipeline.

    The bot retrieves the most relevant passages from the crawled knowledge
    base and uses an LLM to produce a grounded answer with source citations.
    """
    try:
        result = answer_question(question=request.question, top_k=request.top_k)
        return AskResponse(
            question=request.question,
            answer=result["answer"],
            sources=[Source(**s) for s in result["sources"]],
            chunks_used=result["chunks_used"],
        )
    except Exception as exc:
        logger.error("Error while answering: %s", exc, exc_info=True)
        raise HTTPException(
            status_code=500,
            detail=f"An error occurred while processing your question: {exc}",
        )


# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import uvicorn

    print(f"\nStarting Q&A Bot API on http://{API_HOST}:{API_PORT}")
    print(f"Interactive docs: http://localhost:{API_PORT}/docs\n")
    uvicorn.run("api:app", host=API_HOST, port=API_PORT, reload=False)
