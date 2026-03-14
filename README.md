# RAG Q&A Support Bot

A fully working **Retrieval-Augmented Generation (RAG)** question-answering bot built in Python.

Given any website, the bot crawls its pages, cleans and chunks the text, generates semantic embeddings, stores them in a local vector database, and exposes an API that answers user questions **only from the crawled content** — eliminating hallucination by grounding every answer in retrieved evidence.

---

## Architecture

```
Website
   │
   ▼
[1. Crawler]        — fetches HTML pages, stays within the same domain
   │
   ▼
[2. Chunker]        — splits page text into overlapping word-based segments
   │
   ▼
[3. Embedder]       — converts each chunk to a 384-dim dense vector (local model)
   │
   ▼
[4. Vector Store]   — persists vectors + metadata in ChromaDB (cosine similarity)
   │
   ╔══════════════════════════════╗
   ║      Query time (RAG)        ║
   ║  User Question               ║
   ║      │                       ║
   ║      ▼                       ║
   ║  [Embed Query]               ║
   ║      │                       ║
   ║      ▼                       ║
   ║  [Retrieve Top-K Chunks]     ║
   ║      │                       ║
   ║      ▼                       ║
   ║  [LLM Generation]            ║
   ║      │                       ║
   ║      ▼                       ║
   ║  Answer + Source URLs        ║
   ╚══════════════════════════════╝
```

---

## Project Structure

```
q&a bot/
├── config.py          ← Central configuration (reads from .env)
├── crawler.py         ← BFS web crawler with domain scoping
├── chunker.py         ← Sliding-window word-based text chunker
├── embedder.py        ← Local SentenceTransformer embedding generation
├── vectorstore.py     ← ChromaDB persistent vector store interface
├── llm.py             ← LLM interface (OpenAI / Ollama / none)
├── rag.py             ← Full RAG pipeline orchestrator
├── ingest.py          ← CLI: run the full ingestion pipeline
├── api.py             ← FastAPI REST API  (POST /ask, GET /health, GET /stats)
├── chat_cli.py        ← Interactive terminal chat
├── requirements.txt   ← Python dependencies
├── .env.example       ← Environment variable template
└── .gitignore
```

---

## Prerequisites

| Requirement | Version            |
| ----------- | ------------------ |
| Python      | 3.10 or later      |
| pip         | latest recommended |

Optional (for LLM answer generation):

| Option                   | What you need                                               |
| ------------------------ | ----------------------------------------------------------- |
| **OpenAI** (default)     | `OPENAI_API_KEY` in `.env`                                  |
| **Ollama** (free, local) | [ollama.com](https://ollama.com) installed + a model pulled |
| **None** (no LLM)        | Nothing — returns top retrieved chunk directly              |

---

## Quick Start

```bash
# 1. Clone / open the project folder
cd "q&a bot"

# 2. Create and activate a virtual environment (recommended)
python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # macOS / Linux

# 3. Install dependencies
pip install -r requirements.txt

# 4. Configure environment
copy .env.example .env         # Windows
# cp .env.example .env         # macOS / Linux
#  → edit .env and set your OPENAI_API_KEY (or switch LLM_PROVIDER)

# 5. Ingest a website (crawl → chunk → embed → store)
python ingest.py

# 6a. Start the REST API
python api.py
#     Open http://localhost:8000/docs  for interactive Swagger UI

# 6b. OR chat in the terminal
python chat_cli.py
```

---

## Configuration

All settings are controlled via the `.env` file (copied from `.env.example`).

| Variable          | Default                               | Description                      |
| ----------------- | ------------------------------------- | -------------------------------- |
| `TARGET_URL`      | `https://docs.python.org/3/tutorial/` | Root URL to crawl                |
| `MAX_PAGES`       | `30`                                  | Max pages to crawl               |
| `MAX_DEPTH`       | `2`                                   | Max link-depth from root URL     |
| `CRAWL_DELAY`     | `0.5`                                 | Seconds between page requests    |
| `CHUNK_SIZE`      | `500`                                 | Words per chunk                  |
| `CHUNK_OVERLAP`   | `50`                                  | Overlapping words between chunks |
| `EMBEDDING_MODEL` | `all-MiniLM-L6-v2`                    | SentenceTransformer model name   |
| `CHROMA_DB_PATH`  | `./chroma_db`                         | ChromaDB persistence directory   |
| `COLLECTION_NAME` | `qa_bot_collection`                   | ChromaDB collection name         |
| `LLM_PROVIDER`    | `openai`                              | `openai` / `ollama` / `none`     |
| `OPENAI_API_KEY`  | _(empty)_                             | Your OpenAI API key              |
| `OPENAI_MODEL`    | `gpt-3.5-turbo`                       | Chat model to use                |
| `OLLAMA_BASE_URL` | `http://localhost:11434`              | Ollama server address            |
| `OLLAMA_MODEL`    | `llama3`                              | Ollama model name                |
| `TOP_K`           | `5`                                   | Chunks retrieved per query       |
| `API_HOST`        | `0.0.0.0`                             | API bind address                 |
| `API_PORT`        | `8000`                                | API port                         |

---

## Step-by-Step Guide

### Step 1 — Install dependencies

```bash
pip install -r requirements.txt
```

> **Note:** On the first run, `sentence-transformers` will download the
> `all-MiniLM-L6-v2` model (~90 MB) from HuggingFace and cache it locally.
> Subsequent runs use the cached model.

---

### Step 2 — Configure your environment

```bash
copy .env.example .env    # Windows
```

Open `.env` and at minimum set:

```env
TARGET_URL=https://your-target-site.com/docs/
LLM_PROVIDER=openai
OPENAI_API_KEY=sk-...
```

**Using Ollama instead of OpenAI (free, local):**

```env
LLM_PROVIDER=ollama
OLLAMA_MODEL=llama3
```

_(Install Ollama first and run `ollama pull llama3`)_

**No LLM (just retrieval, no API key needed):**

```env
LLM_PROVIDER=none
```

---

### Step 3 — Ingest the knowledge base

```bash
python ingest.py
```

This runs three internal steps:

1. **Crawl** — fetches `MAX_PAGES` HTML pages from `TARGET_URL`, following links up to `MAX_DEPTH` levels
2. **Chunk** — splits each page into overlapping `CHUNK_SIZE`-word segments
3. **Embed & Store** — converts each chunk to a vector and stores it in ChromaDB

To re-ingest from scratch (clearing old data):

```bash
python ingest.py --reset
```

To ingest a different URL without changing `.env`:

```bash
python ingest.py --url https://docs.example.com/ --max-pages 50 --max-depth 3
```

---

### Step 4 — Start the API

```bash
python api.py
```

The server starts at `http://localhost:8000`.

| URL                            | Description                             |
| ------------------------------ | --------------------------------------- |
| `http://localhost:8000/docs`   | Swagger UI — try the API in the browser |
| `http://localhost:8000/redoc`  | ReDoc documentation                     |
| `http://localhost:8000/health` | Liveness check                          |
| `http://localhost:8000/stats`  | Knowledge base statistics               |

---

### Step 5 — Ask questions

**Via the API (curl):**

```bash
curl -X POST http://localhost:8000/ask \
     -H "Content-Type: application/json" \
     -d '{"question": "What is a list comprehension in Python?"}'
```

**Response:**

```json
{
  "question": "What is a list comprehension in Python?",
  "answer": "A list comprehension provides a concise way to create lists...",
  "sources": [
    {
      "url": "https://docs.python.org/3/tutorial/datastructures.html",
      "title": "5. Data Structures — Python 3 documentation"
    }
  ],
  "chunks_used": 5
}
```

**Via the CLI (no server needed):**

```bash
python chat_cli.py
```

```
You: What is a generator in Python?

Bot: A generator is a function that returns an iterator...

Sources:
  [1] 9. Classes — Python 3 documentation
       https://docs.python.org/3/tutorial/classes.html
```

---

## API Reference

### `POST /ask`

Answer a question using the RAG pipeline.

**Request body:**

```json
{
  "question": "string (1–1000 characters)",
  "top_k": 5
}
```

**Response:**

```json
{
  "question": "string",
  "answer": "string",
  "sources": [{ "url": "string", "title": "string" }],
  "chunks_used": 5
}
```

---

### `GET /health`

```json
{ "status": "ok", "chunks_in_db": 423 }
```

---

### `GET /stats`

```json
{ "chunks_stored": 423, "ready": true, "message": "Knowledge base is ready." }
```

---

## Troubleshooting

**"Knowledge base is empty"**
→ Run `python ingest.py` to crawl and index content.

**"OPENAI_API_KEY is not set"**
→ Add your key to `.env`, or switch to `LLM_PROVIDER=ollama` or `LLM_PROVIDER=none`.

**Crawl returns 0 pages**
→ Check that `TARGET_URL` is reachable from your machine. Try opening it in a browser.

**Ollama errors**
→ Ensure the Ollama application is running (`ollama serve`) and the model is pulled (`ollama pull llama3`).

**Slow first run**
→ The `all-MiniLM-L6-v2` model is downloaded (~90 MB) on first use. This is a one-time cost.

**`lxml` install fails on Windows**
→ Run `pip install lxml --only-binary :all:` or install Visual C++ Build Tools.

**Port already in use**
→ Change `API_PORT` in `.env` or stop the other process using port 8000.

---

## RAG Concepts Covered

| Concept           | Implementation                                                     |
| ----------------- | ------------------------------------------------------------------ |
| **Web Crawling**  | `crawler.py` — BFS, domain scoping, depth limiting                 |
| **Text Cleaning** | `crawler.py` — removes scripts/nav/boilerplate with BeautifulSoup  |
| **Chunking**      | `chunker.py` — sliding window over word tokens with overlap        |
| **Embeddings**    | `embedder.py` — local SentenceTransformer (`all-MiniLM-L6-v2`)     |
| **Vector Store**  | `vectorstore.py` — ChromaDB with cosine similarity index           |
| **Retrieval**     | `rag.py` — top-K nearest-neighbour search                          |
| **Generation**    | `llm.py` — context-grounded prompt with strict system instructions |
| **API**           | `api.py` — FastAPI REST endpoint with Pydantic validation          |

---

## License

MIT — free to use, modify, and distribute.
