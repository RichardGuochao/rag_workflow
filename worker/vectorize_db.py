"""Cloudflare Vectorize adapter for RAG vector storage."""

from __future__ import annotations

import uuid
from typing import Any, Dict, List, Optional


class VectorizeDB:
    """Vector database using Cloudflare Vectorize binding."""

    def __init__(self, binding: Any):
        """
        Args:
            binding: env.VECTORIZE binding from Worker
        """
        self.index = binding

    async def insert(
        self,
        ids: List[str],
        vectors: List[List[float]],
        metadata: Optional[List[Dict[str, Any]]] = None,
    ) -> None:
        """Insert vectors with optional metadata."""
        metadata = metadata or [{}] * len(ids)
        vectors_list = []
        for i, (vid, vec) in enumerate(zip(ids, vectors)):
            meta = metadata[i] if i < len(metadata) else {}
            vectors_list.append({
                "id": vid,
                "values": vec,
                "metadata": meta,
            })
        await self.index.insert(vectors_list)

    async def query(
        self,
        vector: List[float],
        top_k: int = 5,
        return_metadata: bool = True,
    ) -> List[Dict[str, Any]]:
        """Query similar vectors."""
        opts = {"topK": top_k, "returnMetadata": "all" if return_metadata else "none"}
        result = await self.index.query(vector, opts)
        matches = result.get("matches", [])
        formatted = []
        for m in matches:
            formatted.append({
                "id": m.get("id"),
                "text": m.get("metadata", {}).get("text", ""),
                "metadata": {k: v for k, v in (m.get("metadata") or {}).items() if k != "text"},
                "score": m.get("score", 0),
            })
        return formatted
