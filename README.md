# RAG Workflow

A Python-based Retrieval-Augmented Generation (RAG) system for processing PDF documents and answering questions using vector similarity search and LLM generation.

## Features

- **PDF ingestion** – Extract text and tables from PDFs, chunk with recursive or semantic strategies
- **Vector embeddings** – Sentence Transformers, OpenAI, or Cohere (configurable)
- **Vector storage** – Chroma or Qdrant
- **Config-driven model selection** – Enable/disable embedding providers and LLM routes via `config.yaml`
- **LLM routing** – OpenRouter (default), OpenAI, DeepSeek, Kimi, Qwen, Gemini

## Quick Start

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Configure environment

```bash
cp .env.example .env
# Edit .env and add your API keys (e.g., OPENROUTER_API_KEY, OPENAI_API_KEY)
```

### 3. Enable models in config

Edit `config/config.yaml` and set `enabled: true` for the embedding providers and LLM routes you want to use.

### 4. Run commands

```bash
# Ingest PDF documents
python main.py ingest path/to/document.pdf

# Query (vector search only)
python main.py query "your search question"

# Ask (full RAG: retrieve + generate answer)
python main.py ask "your question"
```

## Configuration

Configuration is in `config/config.yaml`. **Only models with `enabled: true` are available.**

### Embedding providers

```yaml
rag:
  embeddings:
    default: sentence_transformers
    batch_size: 32
    providers:
      sentence_transformers:
        model_name: sentence-transformers/all-MiniLM-L6-v2
        enabled: true
      openai:
        model_name: text-embedding-3-small
        enabled: false
      cohere:
        model_name: embed-english-v3.0
        enabled: false
```

### LLM routes

```yaml
rag:
  generation:
    route: openrouter
    routes:
      openrouter:
        model: openai/gpt-4o-mini
        base_url: https://openrouter.ai/api/v1
        api_key_env: OPENROUTER_API_KEY
        enabled: true
      openai:
        model: gpt-4o-mini
        base_url: https://api.openai.com/v1
        api_key_env: OPENAI_API_KEY
        enabled: false
```

## Project Structure

```
rag_workflow/
├── config/config.yaml       # Model and pipeline configuration
├── main.py                  # CLI entry point (local)
├── worker/                  # Cloudflare Worker RPC service
│   ├── entry.py             # Worker fetch handler
│   ├── pipeline.py          # RAG pipeline (Vectorize + Workers AI)
│   ├── chunker.py           # Pure-Python chunker
│   ├── embeddings.py        # Workers AI embeddings
│   ├── vectorize_db.py      # Vectorize adapter
│   └── llm_client.py        # Async LLM (OpenRouter, etc.)
├── src/
│   ├── config.py            # Config loading, enabled model filtering
│   ├── chunking/            # Recursive & semantic chunkers
│   ├── embeddings/          # Embedding service (sentence-transformers, openai, cohere)
│   ├── generation/          # LLM router (openrouter, openai, etc.)
│   ├── extractors/          # PDF extraction
│   ├── vectorstore/         # Chroma, Qdrant
│   ├── retrieval/           # Retriever
│   └── pipeline/            # RAG pipeline orchestration
├── wrangler.toml            # Cloudflare Worker config
├── pyproject.toml           # Worker dependencies (uv)
├── tests/
├── requirements.txt
├── CLOUDFLARE_DEPLOY.md     # Cloudflare deployment guide
└── rag_python_implementation.md
```

## CLI Reference

| Command | Description |
|---------|-------------|
| `ingest` | Ingest PDF file or directory |
| `query` | Vector similarity search (no LLM) |
| `ask` | Full RAG: retrieve context + generate answer |

Common options (shared across commands):

- `--embedding-provider` – Embedding provider (choices from enabled in config)
- `--embedding-model` – Override embedding model
- `--vector-db` – `chroma` or `qdrant`

Ask-specific options:

- `--llm-route` – LLM route (choices from enabled in config)
- `--llm-model` – Override route default model
- `--temperature` – Generation temperature
- `--max-output-tokens` – Max tokens in response

## Cloudflare Worker Deployment

Deploy as an RPC service on Cloudflare Workers:

```bash
uv sync
wrangler vectorize create rag-index --dimensions=384 --metric=cosine
wrangler secret put OPENROUTER_API_KEY
uv run pywrangler deploy
```

Exposes `POST /ingest`, `POST /query`, `POST /ask` as JSON-RPC endpoints. See [CLOUDFLARE_DEPLOY.md](CLOUDFLARE_DEPLOY.md) for details.

## Documentation

See [rag_python_implementation.md](rag_python_implementation.md) for architecture details, chunking strategies, embedding selection, and implementation notes.

## License

See project root for license information.
