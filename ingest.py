"""
Ingestion pipeline: crawl → chunk → embed → store.

Runs the complete data preparation workflow so the RAG bot has a
knowledge base to search against.

Usage:
    # Ingest using settings from .env
    python ingest.py

    # Override the target URL and page limit
    python ingest.py --url https://docs.python.org/3/ --max-pages 50

    # Clear the knowledge base before ingesting (fresh start)
    python ingest.py --reset
"""
import argparse
import logging
import sys

from tqdm import tqdm

from chunker import chunk_page
from config import MAX_DEPTH, MAX_PAGES, TARGET_URL
from crawler import crawl
from embedder import embed_texts
from vectorstore import add_chunks, count, reset_collection

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger(__name__)

# Process embeddings + DB writes in batches to avoid OOM on large crawls
BATCH_SIZE = 64


def ingest(
    url: str = TARGET_URL,
    max_pages: int = MAX_PAGES,
    max_depth: int = MAX_DEPTH,
    reset: bool = False,
) -> None:
    """
    Run the full ingestion pipeline.

    Args:
        url:       Starting URL to crawl.
        max_pages: Maximum number of HTML pages to crawl.
        max_depth: Maximum link depth from the start URL.
        reset:     If True, delete all existing data before ingesting.
    """
    print("=" * 60)
    print("  RAG Q&A Bot — Ingestion Pipeline")
    print("=" * 60)

    if reset:
        logger.info("Resetting vector store (--reset flag set)...")
        reset_collection()

    # ── Step 1: Crawl ────────────────────────────────────────────────────────
    logger.info("STEP 1/3 — Crawling: %s", url)
    logger.info("  max_pages=%d  max_depth=%d", max_pages, max_depth)
    pages = crawl(start_url=url, max_pages=max_pages, max_depth=max_depth)

    if not pages:
        logger.error("No pages were crawled. Check the URL and your network connection.")
        sys.exit(1)

    logger.info("Crawled %d pages.", len(pages))

    # ── Step 2: Chunk ────────────────────────────────────────────────────────
    logger.info("STEP 2/3 — Chunking pages into overlapping text segments...")
    all_chunks = []
    for page in tqdm(pages, desc="Chunking", unit="page"):
        chunks = chunk_page(
            doc_id=page.doc_id,
            url=page.url,
            title=page.title,
            text=page.text,
        )
        all_chunks.extend(chunks)

    logger.info("Total chunks produced: %d", len(all_chunks))

    # ── Step 3: Embed + Store ────────────────────────────────────────────────
    logger.info(
        "STEP 3/3 — Embedding & storing chunks (batch size=%d)...",
        BATCH_SIZE,
    )
    for i in tqdm(
        range(0, len(all_chunks), BATCH_SIZE),
        desc="Embedding & storing",
        unit="batch",
    ):
        batch = all_chunks[i : i + BATCH_SIZE]
        embeddings = embed_texts([c.text for c in batch])
        add_chunks(batch, embeddings)

    total = count()
    print("\n" + "=" * 60)
    print(f"  Ingestion complete!")
    print(f"  Pages crawled  : {len(pages)}")
    print(f"  Chunks stored  : {total}")
    print(f"  Knowledge base : ready for queries")
    print("=" * 60)
    print('\nNext step: start the API with   python api.py')
    print('           or chat directly with  python chat_cli.py\n')


# ── CLI entry point ──────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Ingest a website into the Q&A bot knowledge base.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--url",
        default=TARGET_URL,
        help="Root URL to start crawling from",
    )
    parser.add_argument(
        "--max-pages",
        type=int,
        default=MAX_PAGES,
        help="Maximum number of pages to crawl",
    )
    parser.add_argument(
        "--max-depth",
        type=int,
        default=MAX_DEPTH,
        help="Maximum link depth from the root URL",
    )
    parser.add_argument(
        "--reset",
        action="store_true",
        help="Clear the vector store before ingesting",
    )
    args = parser.parse_args()

    ingest(
        url=args.url,
        max_pages=args.max_pages,
        max_depth=args.max_depth,
        reset=args.reset,
    )
