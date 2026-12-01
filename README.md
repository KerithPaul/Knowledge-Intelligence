# Knowledge Intelligence — RAG System

A production-grade RAG system over Hermes internals and OpenAI SDK documentation.
Answers questions only from the indexed corpus; returns an explicit insufficient-context
response when the docs don't cover the question.

---

## Prerequisites

- Python 3.12 venv (see setup below)
- Docker (for Qdrant)
- A `.env` file with your API keys (see `.env.example` if present)

---

## Setup

```bash
# Create and activate the venv (one-time)
uv python install 3.12
uv python find 3.12   # note the path printed
<path-to-python3.12> -m venv .venv

# Windows PowerShell
.\.venv\Scripts\Activate.ps1

# Install dependencies (CPU torch first)
.\.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -e ".[dev]" --upgrade-strategy only-if-needed
```

---

## Running locally (without Docker)

Qdrant must be running before you start the API. Start it with Docker, then run
the API directly on your host — no app container needed.

```bash
# 1. Start Qdrant only
docker compose up -d qdrant

# 2. Run the API on your host
.\.venv\Scripts\python.exe -m rag.serving
```

The API binds to `http://127.0.0.1:8000` by default.

Optional flags:

```bash
# Change host / port
.\.venv\Scripts\python.exe -m rag.serving --host 0.0.0.0 --port 9000
```

Endpoints:

| Endpoint | Method | Description |
|---|---|---|
| `/health` | GET | Liveness check |
| `/ask` | POST | Answer a question from the corpus |
| `/ask` (stream) | POST | Same, with `"stream": true` for SSE |
| `/ingest` | POST | Re-parse, re-chunk, and re-index the corpus |

Example ask:

```bash
curl -s http://127.0.0.1:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"query": "How does session storage work in Hermes?"}'
```

---

## Running with Docker (app + Qdrant together)

```bash
docker compose --profile docker up -d --build
```

---

## Indexing the corpus

The corpus must be indexed into Qdrant before the API can answer questions.

```bash
# Parse and chunk the raw docs
.\.venv\Scripts\python.exe -m rag.ingestion

# Embed and upsert into Qdrant (Qdrant must be running)
.\.venv\Scripts\python.exe -m rag.indexing
```

---

## Other useful commands

```bash
# Ask a single question via CLI
.\.venv\Scripts\python.exe -m rag.routing "How does AIAgent dispatch tools?"

# Run the full evaluation harness
.\.venv\Scripts\python.exe -m rag.evaluation

# Lint and format
.\.venv\Scripts\python.exe -m ruff check .
.\.venv\Scripts\python.exe -m ruff format .

# Tests (no network required)
.\.venv\Scripts\python.exe -m pytest
```
