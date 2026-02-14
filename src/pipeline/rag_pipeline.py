from __future__ import annotations

import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

from loguru import logger

from ..chunking.base_chunker import BaseChunker
from ..chunking.recursive_chunker import RecursiveChunker
from ..embeddings.embedding_service import EmbeddingProvider, EmbeddingService
from ..extractors.pdf_extractor import PDFExtractor
from ..generation.model_router import LLMRouter
from ..vectorstore.vector_db import ChromaDB, VectorDatabase


class RAGPipeline:
    """End-to-end RAG pipeline orchestrating all components."""

    def __init__(
        self,
        extractor: Optional[PDFExtractor] = None,
        chunker: Optional[BaseChunker] = None,
        embedding_service: Optional[EmbeddingService] = None,
        vector_db: Optional[VectorDatabase] = None,
        llm_router: Optional[LLMRouter] = None,
    ):
        self.extractor = extractor or PDFExtractor()
        self.chunker = chunker or RecursiveChunker()
        self.embedding_service = embedding_service or EmbeddingService(provider=EmbeddingProvider.SENTENCE_TRANSFORMERS)
        self.vector_db = vector_db or ChromaDB()
        self.llm_router = llm_router or LLMRouter()

        logger.info("RAG Pipeline initialized")

    def ingest_pdf(self, pdf_path: str, metadata: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        logger.info("Starting ingestion for {}", pdf_path)

        extracted_pages = self.extractor.extract(pdf_path)

        documents = []
        for page_content in extracted_pages:
            doc_metadata = {**page_content.metadata, **(metadata or {})}
            documents.append({"text": page_content.text, "metadata": doc_metadata})

        chunks = self.chunker.chunk_documents(documents)
        if not chunks:
            return {
                "pdf_path": pdf_path,
                "pages_extracted": len(extracted_pages),
                "chunks_created": 0,
                "embeddings_generated": 0,
                "status": "success",
            }

        chunk_texts = [chunk["text"] for chunk in chunks]
        embeddings = self.embedding_service.embed_documents(chunk_texts)

        chunk_ids = [str(uuid.uuid4()) for _ in chunks]
        self.vector_db.add_documents(embeddings=embeddings, documents=chunks, ids=chunk_ids)

        stats = {
            "pdf_path": str(Path(pdf_path).resolve()),
            "pages_extracted": len(extracted_pages),
            "chunks_created": len(chunks),
            "embeddings_generated": len(embeddings),
            "status": "success",
        }

        logger.info("Ingestion complete: {}", stats)
        return stats

    def ingest_directory(
        self,
        directory_path: str,
        file_pattern: str = "*.pdf",
        metadata: Optional[Dict[str, Any]] = None,
    ) -> List[Dict[str, Any]]:
        path = Path(directory_path)
        pdf_files = list(path.glob(file_pattern))

        logger.info("Found {} PDF files in {}", len(pdf_files), directory_path)

        results: List[Dict[str, Any]] = []
        for pdf_file in pdf_files:
            try:
                file_metadata = {"filename": pdf_file.name, **(metadata or {})}
                stats = self.ingest_pdf(str(pdf_file), file_metadata)
                results.append(stats)
            except Exception as exc:
                logger.exception("Error ingesting {}", pdf_file)
                results.append({"pdf_path": str(pdf_file), "status": "error", "error": str(exc)})

        return results

    def query(
        self,
        query_text: str,
        top_k: int = 5,
        filter_dict: Optional[Dict[str, Any]] = None,
        return_scores: bool = True,
    ) -> List[Dict[str, Any]]:
        logger.info("Processing query: {}", query_text)

        query_embedding = self.embedding_service.embed_query(query_text)
        results = self.vector_db.search(query_embedding=query_embedding, top_k=top_k, filter_dict=filter_dict)

        formatted_results = []
        for result in results:
            formatted = {"text": result["text"], "metadata": result["metadata"]}
            if return_scores:
                formatted["score"] = result["score"]
            formatted_results.append(formatted)

        logger.info("Retrieved {} results", len(formatted_results))
        return formatted_results

    def get_context_for_llm(
        self,
        query_text: str,
        top_k: int = 5,
        max_tokens: int = 3000,
        results: Optional[List[Dict[str, Any]]] = None,
    ) -> str:
        if results is None:
            results = self.query(query_text, top_k=top_k, return_scores=False)

        context_parts: List[str] = []
        total_tokens = 0

        for i, result in enumerate(results, start=1):
            chunk_text = result["text"]
            chunk_tokens = len(chunk_text) // 4

            if total_tokens + chunk_tokens > max_tokens:
                break

            context_parts.append(f"[Document {i}]\n{chunk_text}")
            total_tokens += chunk_tokens

        context = "\n\n".join(context_parts)
        logger.info("Built context with ~{} tokens from {} chunks", total_tokens, len(context_parts))
        return context

    def ask(
        self,
        query_text: str,
        top_k: int = 5,
        max_context_tokens: int = 3000,
        route_name: str = "openrouter",
        model: Optional[str] = None,
        api_key: Optional[str] = None,
        temperature: float = 0.2,
        max_output_tokens: int = 800,
        system_prompt: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Retrieve context and generate an answer through a routed LLM provider."""
        contexts = self.query(query_text=query_text, top_k=top_k, return_scores=True)
        context_text = self.get_context_for_llm(
            query_text=query_text,
            top_k=top_k,
            max_tokens=max_context_tokens,
            results=contexts,
        )

        prompt = (
            "Answer the question using only the provided context. "
            "If the context is insufficient, say what is missing.\n\n"
            f"Question:\n{query_text}\n\n"
            f"Context:\n{context_text}"
        )

        answer = self.llm_router.generate(
            prompt=prompt,
            route_name=route_name,
            model=model,
            api_key=api_key,
            temperature=temperature,
            max_tokens=max_output_tokens,
            system_prompt=system_prompt,
        )

        return {
            "answer": answer,
            "route": route_name,
            "model": model or self.llm_router.get_route(route_name).model,
            "contexts": contexts,
        }
