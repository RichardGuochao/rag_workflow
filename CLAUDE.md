# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

This is a **Python-based RAG (Retrieval-Augmented Generation) system** with **dual deployment modes**:

1. **Local CLI** (`main.py`) - Full-featured Python application for local PDF processing
2. **Cloudflare Worker** (`worker/`) - Serverless RPC service using Cloudflare Vectorize + Workers AI

## Common Commands

### Local Development

```bash
# Install dependencies
pip install -r requirements.txt

# Copy environment template and configure API keys
cp .env.example .env

# Ingest PDF documents
python main.py ingest path/to/document.pdf

# Vector similarity search only (no LLM)
python main.py query "your search question"

# Full RAG: retrieve + generate answer
python main.py ask "your question"
```

### Cloudflare Worker Development

```bash
# Install worker dependencies
uv sync

# Local worker development
uv run pywrangler dev

# Deploy to Cloudflare Workers
uv run pywrangler deploy
```

### Testing

```bash
# Run tests with pytest
pytest tests/
```

## Architecture

### Dual-Mode Design

The project has two separate implementations:

- **`src/`** - Local Python implementation using full ML libraries (sentence-transformers, ChromaDB, etc.)
- **`worker/`** - Cloudflare Worker implementation using Vectorize and Workers AI (pure Python, serverless)

Both implement the same RAG pipeline: PDF extraction → Chunking → Embedding → Vector storage → Retrieval → LLM generation.

### Key Configuration

All configuration is in `config/config.yaml`. **Only providers/routes with `enabled: true` are available.**

- **Embeddings**: sentence-transformers (local), OpenAI, Cohere
- **LLM Routes**: OpenRouter (default), OpenAI, DeepSeek, Kimi, Qwen, Gemini
- **Vector DB**: ChromaDB (local, default), Qdrant (remote)
- **Chunking**: Recursive (default) or Semantic (embedding-based)

### Source Code Structure

| Module | Purpose |
|--------|---------|
| `src/chunking/` | Recursive and semantic text chunkers |
| `src/embeddings/` | Multi-provider embedding service |
| `src/generation/` | LLM router with 6+ provider support |
| `src/extractors/` | PDF text and table extraction |
| `src/vectorstore/` | Chroma and Qdrant adapters |
| `src/pipeline/` | End-to-end RAG orchestration |

### Cloudflare Worker Structure

| Module | Purpose |
|--------|---------|
| `worker/entry.py` | HTTP handler (POST /ingest, /query, /ask) |
| `worker/pipeline.py` | Worker RAG pipeline |
| `worker/vectorize_db.py` | Vectorize adapter |
| `worker/embeddings.py` | Workers AI bindings |
| `worker/llm_client.py` | Async HTTP LLM client |

## Testing Notes

Tests in `tests/test_rag_pipeline.py` use fake/mocked implementations (FakeExtractor, FakeChunker, FakeEmbeddingService, FakeVectorDB, FakeRouter) to avoid external dependencies. This allows running tests without API keys or external services.
