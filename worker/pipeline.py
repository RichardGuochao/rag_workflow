"""RAG pipeline for Cloudflare Workers."""

from __future__ import annotations

import uuid
from typing import Any, Dict, List, Optional

from .chunker import chunk_documents
from .embeddings import WorkersAIEmbeddings
from .llm_client import generate
from .vectorize_db import VectorizeDB


class WorkerRAGPipeline:
    """RAG pipeline using Vectorize + Workers AI + external LLM."""

    def __init__(
        self,
        vectorize_binding: Any,
        ai_binding: Any,
        env: Any,
    ):
        self.vector_db = VectorizeDB(vectorize_binding)
        self.embeddings = WorkersAIEmbeddings(ai_binding)
        self.env = env

    async def ingest_text(
        self,
        text: str,
        metadata: Optional[Dict[str, Any]] = None,
        chunk_size: int = 1000,
        chunk_overlap: int = 200,
    ) -> Dict[str, Any]:
        """Ingest text: chunk, embed, store in Vectorize."""
        documents = [{"text": text, "metadata": metadata or {}}]
        chunks = chunk_documents(documents, chunk_size, chunk_overlap)
        if not chunks:
            return {"chunks_created": 0, "embeddings_generated": 0, "status": "success"}

        texts = [c["text"] for c in chunks]
        vectors = await self.embeddings.embed_batch(texts)
        ids = [str(uuid.uuid4()) for _ in chunks]
        metadata_list = []
        for c in chunks:
            meta = dict(c.get("metadata", {}))
            meta["text"] = c["text"]
            metadata_list.append(meta)

        await self.vector_db.insert(ids, vectors, metadata_list)
        return {
            "chunks_created": len(chunks),
            "embeddings_generated": len(vectors),
            "status": "success",
        }

    async def ingest_chunks(
        self,
        chunks: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        """Ingest pre-chunked documents."""
        if not chunks:
            return {"chunks_created": 0, "embeddings_generated": 0, "status": "success"}

        texts = [c.get("text", "") for c in chunks]
        vectors = await self.embeddings.embed_batch(texts)
        ids = [str(uuid.uuid4()) for _ in chunks]
        metadata_list = []
        for c in chunks:
            meta = dict(c.get("metadata", {}))
            meta["text"] = c.get("text", "")
            metadata_list.append(meta)

        await self.vector_db.insert(ids, vectors, metadata_list)
        return {
            "chunks_created": len(chunks),
            "embeddings_generated": len(vectors),
            "status": "success",
        }

    async def query(
        self,
        query_text: str,
        top_k: int = 5,
    ) -> List[Dict[str, Any]]:
        """Vector similarity search."""
        query_vector = await self.embeddings.embed(query_text)
        results = await self.vector_db.query(query_vector, top_k=top_k, return_metadata=True)
        return results

    async def ask(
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
        """Retrieve + generate answer."""
        contexts = await self.query(query_text, top_k=top_k)
        context_parts = []
        total_tokens = 0
        for i, r in enumerate(contexts, 1):
            chunk_text = r.get("text", "")
            chunk_tokens = len(chunk_text) // 4
            if total_tokens + chunk_tokens > max_context_tokens:
                break
            context_parts.append(f"[Document {i}]\n{chunk_text}")
            total_tokens += chunk_tokens

        context_text = "\n\n".join(context_parts)
        prompt = (
            "Answer the question using only the provided context. "
            "If the context is insufficient, say what is missing.\n\n"
            f"Question:\n{query_text}\n\n"
            f"Context:\n{context_text}"
        )

        answer = await generate(
            prompt=prompt,
            route_name=route_name,
            model=model,
            api_key=api_key,
            temperature=temperature,
            max_tokens=max_output_tokens,
            system_prompt=system_prompt,
            env=self.env,
        )

        return {
            "answer": answer,
            "route": route_name,
            "model": model or "openai/gpt-4o-mini",
            "contexts": contexts,
        }
