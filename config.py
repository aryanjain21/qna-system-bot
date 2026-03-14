"""
Central configuration loaded from environment / .env file.
All other modules import from here.
"""
import os
from dotenv import load_dotenv

load_dotenv()

# ── Crawling ────────────────────────────────────────────────────────────────
TARGET_URL: str = os.getenv("TARGET_URL", "https://docs.python.org/3/tutorial/")
MAX_PAGES: int = int(os.getenv("MAX_PAGES", "30"))
MAX_DEPTH: int = int(os.getenv("MAX_DEPTH", "2"))
CRAWL_DELAY: float = float(os.getenv("CRAWL_DELAY", "0.5"))

# ── Chunking ────────────────────────────────────────────────────────────────
CHUNK_SIZE: int = int(os.getenv("CHUNK_SIZE", "500"))       # words per chunk
CHUNK_OVERLAP: int = int(os.getenv("CHUNK_OVERLAP", "50"))  # word overlap

# ── Embeddings ──────────────────────────────────────────────────────────────
EMBEDDING_MODEL: str = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")

# ── Vector Store ─────────────────────────────────────────────────────────────
CHROMA_DB_PATH: str = os.getenv("CHROMA_DB_PATH", "./chroma_db")
COLLECTION_NAME: str = os.getenv("COLLECTION_NAME", "qa_bot_collection")

# ── LLM ────────────────────────────────────────────────────────────────────
LLM_PROVIDER: str = os.getenv("LLM_PROVIDER", "openai")   # "openai" | "ollama" | "none"
OPENAI_API_KEY: str = os.getenv("OPENAI_API_KEY", "")
OPENAI_MODEL: str = os.getenv("OPENAI_MODEL", "gpt-3.5-turbo")
OPENAI_BASE_URL: str = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1")
OLLAMA_BASE_URL: str = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_MODEL: str = os.getenv("OLLAMA_MODEL", "llama3")

# ── Retrieval ────────────────────────────────────────────────────────────────
TOP_K: int = int(os.getenv("TOP_K", "5"))

# ── API ──────────────────────────────────────────────────────────────────────
API_HOST: str = os.getenv("API_HOST", "0.0.0.0")
API_PORT: int = int(os.getenv("API_PORT", "8000"))
