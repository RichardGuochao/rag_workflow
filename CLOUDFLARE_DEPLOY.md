# Cloudflare Worker Deployment

This document describes how to deploy the RAG workflow as a Cloudflare Worker RPC service.

## Prerequisites

- [uv](https://docs.astral.sh/uv/) (Python package manager)
- [Node.js](https://nodejs.org/) (for Wrangler)
- Cloudflare account

## Architecture

The Worker uses:

- **Workers AI** – Embeddings via `@cf/baai/bge-small-en-v1.5` (384 dimensions)
- **Vectorize** – Vector database for document storage
- **External LLM** – OpenRouter/OpenAI via API (requires API key secret)

## Setup

### 1. Install Wrangler and pywrangler

```bash
npm install -g wrangler
uv tool install workers-py
```

### 2. Create Vectorize index

Create a Vectorize index with 384 dimensions (matches bge-small-en-v1.5):

```bash
wrangler vectorize create rag-index --dimensions=384 --metric=cosine
```

Update `wrangler.toml` if you use a different index name:

```toml
[[vectorize]]
binding = "VECTORIZE"
index_name = "rag-index"
```

### 3. Set secrets

For LLM generation (use OpenRouter as default):

```bash
wrangler secret put OPENROUTER_API_KEY
# Paste your key when prompted
```

### 4. Local development

```bash
uv sync
uv run pywrangler dev
```

The Worker runs at `http://localhost:8787`.

### 5. Deploy

```bash
uv run pywrangler deploy
```

## RPC API

All endpoints accept `POST` with JSON body.

### POST /ingest

Ingest text or pre-chunked documents.

**Body (text):**
```json
{
  "text": "Your document text here...",
  "metadata": {"source": "doc1.pdf"},
  "chunk_size": 1000,
  "chunk_overlap": 200
}
```

**Body (chunks):**
```json
{
  "chunks": [
    {"text": "Chunk 1 content", "metadata": {"page": 1}},
    {"text": "Chunk 2 content", "metadata": {"page": 2}}
  ]
}
```

**Response:**
```json
{
  "chunks_created": 5,
  "embeddings_generated": 5,
  "status": "success"
}
```

### POST /query

Vector similarity search (no LLM).

**Body:**
```json
{
  "query": "your search question",
  "top_k": 5
}
```

**Response:**
```json
{
  "results": [
    {
      "text": "Retrieved chunk text...",
      "metadata": {"source": "...", "page": 1},
      "score": 0.89
    }
  ]
}
```

### POST /ask

Full RAG: retrieve + generate answer.

**Body:**
```json
{
  "query": "What is the main topic?",
  "top_k": 5,
  "route": "openrouter",
  "model": "openai/gpt-4o-mini",
  "temperature": 0.2,
  "max_output_tokens": 800
}
```

**Response:**
```json
{
  "answer": "Generated answer based on context...",
  "route": "openrouter",
  "model": "openai/gpt-4o-mini",
  "contexts": [...]
}
```

## Differences from CLI

| CLI (local) | Worker (Cloudflare) |
|-------------|---------------------|
| Chroma/Qdrant | Vectorize |
| Sentence Transformers / OpenAI embeddings | Workers AI (bge-small-en-v1.5) |
| PDF extraction (PyMuPDF) | Text/chunks only (client handles extraction) |
| Config YAML | wrangler.toml + secrets |

**Note:** PDF extraction (PyMuPDF) is not supported in Workers. Send pre-extracted text or chunks to `/ingest`. Use the CLI locally for PDF ingestion, or extract on the client side.
