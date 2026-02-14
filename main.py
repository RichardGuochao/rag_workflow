#!/usr/bin/env python3
"""RAG System main CLI."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Any, Dict

from dotenv import load_dotenv
from loguru import logger

from src.chunking.recursive_chunker import RecursiveChunker
from src.chunking.semantic_chunker import SemanticChunker
from src.config import (
    get_embedding_defaults,
    get_enabled_embedding_providers,
    get_llm_defaults,
    load_config,
)
from src.embeddings.embedding_service import EmbeddingProvider, EmbeddingService
from src.generation.model_router import LLMRouter
from src.pipeline.rag_pipeline import RAGPipeline
from src.vectorstore.vector_db import ChromaDB, QdrantDB


def setup_logging(log_level: str = "INFO") -> None:
    """Configure logging sinks."""
    Path("logs").mkdir(parents=True, exist_ok=True)
    logger.remove()
    logger.add(
        "logs/rag_system.log",
        rotation="500 MB",
        level=log_level,
        format="{time:YYYY-MM-DD HH:mm:ss} | {level} | {message}",
    )
    logger.add(
        lambda msg: print(msg, end=""),
        level=log_level,
        format="<green>{time:HH:mm:ss}</green> | <level>{level: <8}</level> | {message}",
    )


def build_embedding_service(
    args: argparse.Namespace,
    config: Dict[str, Any] | None = None,
) -> EmbeddingService:
    provider = EmbeddingProvider(args.embedding_provider)
    api_key = None

    if provider == EmbeddingProvider.OPENAI:
        api_key = args.api_key or os.getenv("OPENAI_API_KEY")
    elif provider == EmbeddingProvider.COHERE:
        api_key = args.api_key or os.getenv("COHERE_API_KEY")

    # Resolve model: CLI override, or from config for selected provider
    model_name = args.embedding_model
    if not model_name and config:
        enabled = get_enabled_embedding_providers(config)
        model_name = enabled.get(args.embedding_provider, {}).get("model_name")

    return EmbeddingService(
        provider=provider,
        model_name=model_name,
        api_key=api_key,
        batch_size=args.batch_size,
    )


def build_vector_db(args: argparse.Namespace, vector_size: int):
    if args.vector_db == "qdrant":
        return QdrantDB(
            collection_name=args.collection_name,
            host=args.qdrant_host,
            port=args.qdrant_port,
            vector_size=vector_size,
        )

    return ChromaDB(
        collection_name=args.collection_name,
        persist_directory=args.chroma_dir,
    )


def ingest_command(args: argparse.Namespace, config: Dict[str, Any]) -> None:
    chunker = (
        SemanticChunker(embedding_model=args.semantic_model)
        if args.semantic_chunking
        else RecursiveChunker(chunk_size=args.chunk_size, chunk_overlap=args.chunk_overlap)
    )

    embedding_service = build_embedding_service(args, config)
    vector_db = build_vector_db(args, vector_size=embedding_service.dimension or 384)

    pipeline = RAGPipeline(chunker=chunker, embedding_service=embedding_service, vector_db=vector_db)

    if Path(args.input).is_file():
        stats = pipeline.ingest_pdf(args.input)
        logger.info("Ingestion complete: {}", stats)
    elif Path(args.input).is_dir():
        stats_list = pipeline.ingest_directory(args.input)
        successful = sum(1 for s in stats_list if s["status"] == "success")
        logger.info("Processed {}/{} files successfully", successful, len(stats_list))
    else:
        logger.error("Input path not found: {}", args.input)


def query_command(args: argparse.Namespace, config: Dict[str, Any]) -> None:
    embedding_service = build_embedding_service(args, config)
    vector_db = build_vector_db(args, vector_size=embedding_service.dimension or 384)
    pipeline = RAGPipeline(embedding_service=embedding_service, vector_db=vector_db)

    results = pipeline.query(query_text=args.query, top_k=args.top_k)

    print(f"\n{'=' * 80}")
    print(f"Query: {args.query}")
    print(f"{'=' * 80}\n")

    for i, result in enumerate(results, 1):
        score = result.get("score")
        score_text = f"{score:.4f}" if isinstance(score, (float, int)) else "N/A"
        print(f"--- Result {i} (Score: {score_text}) ---")
        print(f"Source: {result['metadata'].get('source', 'Unknown')}")
        print(f"Page: {result['metadata'].get('page', 'N/A')}")
        print(f"\nContent:\n{result['text'][:500]}...")
        print(f"\n{'-' * 80}\n")


def ask_command(args: argparse.Namespace, config: Dict[str, Any]) -> None:
    embedding_service = build_embedding_service(args, config)
    vector_db = build_vector_db(args, vector_size=embedding_service.dimension or 384)

    llm_defaults = get_llm_defaults(config)
    llm_router = LLMRouter(
        enabled_routes=llm_defaults.get("enabled_routes"),
        routes_config=llm_defaults.get("routes_config"),
    )
    pipeline = RAGPipeline(
        embedding_service=embedding_service,
        vector_db=vector_db,
        llm_router=llm_router,
    )

    result = pipeline.ask(
        query_text=args.query,
        top_k=args.top_k,
        max_context_tokens=args.max_context_tokens,
        route_name=args.llm_route,
        model=args.llm_model,
        api_key=args.llm_api_key,
        temperature=args.temperature,
        max_output_tokens=args.max_output_tokens,
        system_prompt=args.system_prompt,
    )

    print(f"\n{'=' * 80}")
    print(f"Question: {args.query}")
    print(f"Route: {result['route']} | Model: {result['model']}")
    print(f"{'=' * 80}\n")
    print(result["answer"])
    print(f"\n{'=' * 80}")
    print("Retrieved Context Chunks")
    print(f"{'=' * 80}\n")

    for i, ctx in enumerate(result["contexts"], 1):
        score = ctx.get("score")
        score_text = f"{score:.4f}" if isinstance(score, (float, int)) else "N/A"
        print(f"--- Context {i} (Score: {score_text}) ---")
        print(f"Source: {ctx['metadata'].get('source', 'Unknown')}")
        print(f"Page: {ctx['metadata'].get('page', 'N/A')}")
        print(f"{ctx['text'][:400]}...\n")


def build_parser(
    embedding_defaults: Dict[str, Any] | None = None,
    llm_defaults: Dict[str, Any] | None = None,
) -> argparse.ArgumentParser:
    emb = embedding_defaults or get_embedding_defaults({})
    default_provider = emb.get("provider", "sentence_transformers")
    default_model = emb.get("model_name", "sentence-transformers/all-MiniLM-L6-v2")
    default_batch = emb.get("batch_size", 32)
    enabled_providers = emb.get("enabled_providers") or [
        "sentence_transformers",
        "openai",
        "cohere",
    ]

    llm = llm_defaults or get_llm_defaults({})
    default_llm_route = llm.get("route", "openrouter")
    enabled_llm_routes = llm.get("enabled_routes") or list(LLMRouter.DEFAULT_ROUTES.keys())

    parser = argparse.ArgumentParser(description="RAG System for PDF Processing")
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    ingest_parser = subparsers.add_parser("ingest", help="Ingest PDF documents")
    ingest_parser.add_argument("input", help="PDF file or directory path")
    ingest_parser.add_argument("--chunk-size", type=int, default=1000, help="Chunk size in tokens")
    ingest_parser.add_argument("--chunk-overlap", type=int, default=200, help="Chunk overlap in tokens")
    ingest_parser.add_argument("--semantic-chunking", action="store_true", help="Use semantic chunking")
    ingest_parser.add_argument(
        "--semantic-model",
        default=default_model,
        help="Embedding model for semantic chunking",
    )

    query_parser = subparsers.add_parser("query", help="Query the RAG system")
    query_parser.add_argument("query", help="Query text")
    query_parser.add_argument("--top-k", type=int, default=5, help="Number of results")

    ask_parser = subparsers.add_parser("ask", help="RAG retrieve + generate answer")
    ask_parser.add_argument("query", help="Question text")
    ask_parser.add_argument("--top-k", type=int, default=5, help="Number of retrieved chunks")
    ask_parser.add_argument(
        "--llm-route",
        default=default_llm_route,
        choices=sorted(enabled_llm_routes),
        help="Model route (only enabled routes from config)",
    )
    ask_parser.add_argument("--llm-model", help="Override route default model")
    ask_parser.add_argument("--llm-api-key", help="Override route API key")
    ask_parser.add_argument("--temperature", type=float, default=0.2, help="Generation temperature")
    ask_parser.add_argument("--max-output-tokens", type=int, default=800, help="Max generated tokens")
    ask_parser.add_argument("--max-context-tokens", type=int, default=3000, help="Max retrieved context tokens")
    ask_parser.add_argument("--system-prompt", help="Optional system prompt")

    for sub in [ingest_parser, query_parser, ask_parser]:
        sub.add_argument(
            "--embedding-provider",
            default=default_provider,
            choices=sorted(enabled_providers),
            help="Embedding provider (only enabled from config)",
        )
        sub.add_argument(
            "--embedding-model",
            default=None,
            help="Override embedding model (default: from config for selected provider)",
        )
        sub.add_argument("--batch-size", type=int, default=default_batch, help="Embedding batch size")
        sub.add_argument("--api-key", help="OpenAI/Cohere API key")
        sub.add_argument("--vector-db", default="chroma", choices=["chroma", "qdrant"])
        sub.add_argument("--collection-name", default="rag_documents")
        sub.add_argument("--chroma-dir", default="./chroma_db")
        sub.add_argument("--qdrant-host", default="localhost")
        sub.add_argument("--qdrant-port", type=int, default=6333)

    parser.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    return parser


def main() -> None:
    load_dotenv()
    config = load_config()
    embedding_defaults = get_embedding_defaults(config)
    llm_defaults = get_llm_defaults(config)
    parser = build_parser(embedding_defaults, llm_defaults)
    args = parser.parse_args()
    setup_logging(args.log_level)

    if args.command == "ingest":
        ingest_command(args, config)
    elif args.command == "query":
        query_command(args, config)
    elif args.command == "ask":
        ask_command(args, config)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
