from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional

import numpy as np
from loguru import logger


class VectorDatabase(ABC):
    """Abstract base class for vector databases."""

    @abstractmethod
    def add_documents(
        self,
        embeddings: np.ndarray,
        documents: List[Dict[str, Any]],
        ids: Optional[List[str]] = None,
    ) -> None:
        """Add documents with embeddings."""

    @abstractmethod
    def search(
        self,
        query_embedding: np.ndarray,
        top_k: int = 5,
        filter_dict: Optional[Dict[str, Any]] = None,
    ) -> List[Dict[str, Any]]:
        """Search for similar documents."""

    @abstractmethod
    def delete(self, ids: List[str]) -> None:
        """Delete documents by IDs."""


class ChromaDB(VectorDatabase):
    """ChromaDB implementation."""

    def __init__(self, collection_name: str = "rag_documents", persist_directory: str = "./chroma_db"):
        import chromadb

        self.client = chromadb.PersistentClient(path=persist_directory)
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )
        logger.info("Initialized ChromaDB collection: {}", collection_name)

    def add_documents(
        self,
        embeddings: np.ndarray,
        documents: List[Dict[str, Any]],
        ids: Optional[List[str]] = None,
    ) -> None:
        if ids is None:
            ids = [f"doc_{i}" for i in range(len(documents))]

        texts = [doc["text"] for doc in documents]
        metadatas = [doc.get("metadata", {}) for doc in documents]

        self.collection.add(
            embeddings=embeddings.tolist(),
            documents=texts,
            metadatas=metadatas,
            ids=ids,
        )
        logger.info("Added {} documents to ChromaDB", len(documents))

    def search(
        self,
        query_embedding: np.ndarray,
        top_k: int = 5,
        filter_dict: Optional[Dict[str, Any]] = None,
    ) -> List[Dict[str, Any]]:
        results = self.collection.query(
            query_embeddings=[query_embedding.tolist()],
            n_results=top_k,
            where=filter_dict,
        )

        formatted = []
        ids = results.get("ids", [[]])[0]
        docs = results.get("documents", [[]])[0]
        metadatas = results.get("metadatas", [[]])[0]
        distances = results.get("distances", [[]])[0]

        for i in range(len(ids)):
            formatted.append(
                {
                    "id": ids[i],
                    "text": docs[i],
                    "metadata": metadatas[i],
                    "score": distances[i],
                }
            )
        return formatted

    def delete(self, ids: List[str]) -> None:
        self.collection.delete(ids=ids)
        logger.info("Deleted {} documents", len(ids))


class QdrantDB(VectorDatabase):
    """Qdrant implementation."""

    def __init__(
        self,
        collection_name: str = "rag_documents",
        host: str = "localhost",
        port: int = 6333,
        vector_size: int = 384,
    ):
        from qdrant_client import QdrantClient
        from qdrant_client.models import Distance, VectorParams

        self.client = QdrantClient(host=host, port=port)
        self.collection_name = collection_name

        collections = self.client.get_collections().collections
        if collection_name not in [c.name for c in collections]:
            self.client.create_collection(
                collection_name=collection_name,
                vectors_config=VectorParams(size=vector_size, distance=Distance.COSINE),
            )

        logger.info("Initialized Qdrant collection: {}", collection_name)

    def add_documents(
        self,
        embeddings: np.ndarray,
        documents: List[Dict[str, Any]],
        ids: Optional[List[str]] = None,
    ) -> None:
        from qdrant_client.models import PointStruct

        if ids is None:
            ids = list(range(len(documents)))

        points = []
        for i, (embedding, doc) in enumerate(zip(embeddings, documents)):
            points.append(
                PointStruct(
                    id=ids[i],
                    vector=embedding.tolist(),
                    payload={"text": doc["text"], **doc.get("metadata", {})},
                )
            )

        self.client.upsert(collection_name=self.collection_name, points=points)
        logger.info("Added {} documents to Qdrant", len(documents))

    def search(
        self,
        query_embedding: np.ndarray,
        top_k: int = 5,
        filter_dict: Optional[Dict[str, Any]] = None,
    ) -> List[Dict[str, Any]]:
        results = self.client.search(
            collection_name=self.collection_name,
            query_vector=query_embedding.tolist(),
            limit=top_k,
            query_filter=filter_dict,
        )

        formatted = []
        for result in results:
            payload = result.payload or {}
            formatted.append(
                {
                    "id": result.id,
                    "text": payload.get("text"),
                    "metadata": {k: v for k, v in payload.items() if k != "text"},
                    "score": result.score,
                }
            )
        return formatted

    def delete(self, ids: List[str]) -> None:
        self.client.delete(collection_name=self.collection_name, points_selector=ids)
        logger.info("Deleted {} documents", len(ids))
