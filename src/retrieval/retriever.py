from __future__ import annotations

from typing import Any, Dict, List, Optional

from ..embeddings.embedding_service import EmbeddingService
from ..vectorstore.vector_db import VectorDatabase


class Retriever:
    """Retriever that converts query to embedding and searches vector DB."""

    def __init__(self, embedding_service: EmbeddingService, vector_db: VectorDatabase):
        self.embedding_service = embedding_service
        self.vector_db = vector_db

    def retrieve(
        self,
        query_text: str,
        top_k: int = 5,
        filter_dict: Optional[Dict[str, Any]] = None,
    ) -> List[Dict[str, Any]]:
        query_embedding = self.embedding_service.embed_query(query_text)
        return self.vector_db.search(query_embedding=query_embedding, top_k=top_k, filter_dict=filter_dict)
