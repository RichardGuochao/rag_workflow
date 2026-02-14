from __future__ import annotations

from enum import Enum
from typing import List, Optional

import numpy as np
from loguru import logger
from sentence_transformers import SentenceTransformer


class EmbeddingProvider(Enum):
    """Supported embedding providers."""

    SENTENCE_TRANSFORMERS = "sentence_transformers"
    OPENAI = "openai"
    COHERE = "cohere"


class EmbeddingService:
    """Unified interface for multiple embedding providers."""

    def __init__(
        self,
        provider: EmbeddingProvider = EmbeddingProvider.SENTENCE_TRANSFORMERS,
        model_name: Optional[str] = None,
        api_key: Optional[str] = None,
        batch_size: int = 32,
    ):
        self.provider = provider
        self.batch_size = batch_size
        self.dimension: Optional[int] = None
        self.model_name: Optional[str] = model_name
        self.client = None

        if provider == EmbeddingProvider.SENTENCE_TRANSFORMERS:
            self.model_name = model_name or "sentence-transformers/all-MiniLM-L6-v2"
            self.model = SentenceTransformer(self.model_name)
            self.dimension = self.model.get_sentence_embedding_dimension()
            logger.info("Initialized Sentence Transformers: {}", self.model_name)

        elif provider == EmbeddingProvider.OPENAI:
            if not api_key:
                raise ValueError("API key required for OpenAI")
            from openai import OpenAI

            self.client = OpenAI(api_key=api_key)
            self.model_name = model_name or "text-embedding-3-small"
            self.dimension = 1536
            logger.info("Initialized OpenAI: {}", self.model_name)

        elif provider == EmbeddingProvider.COHERE:
            if not api_key:
                raise ValueError("API key required for Cohere")
            import cohere

            self.client = cohere.Client(api_key)
            self.model_name = model_name or "embed-english-v3.0"
            self.dimension = 1024
            logger.info("Initialized Cohere: {}", self.model_name)

    def embed_documents(self, texts: List[str], show_progress: bool = True) -> np.ndarray:
        if not texts:
            return np.array([])

        logger.info("Embedding {} documents", len(texts))

        if self.provider == EmbeddingProvider.SENTENCE_TRANSFORMERS:
            embeddings = self.model.encode(
                texts,
                batch_size=self.batch_size,
                show_progress_bar=show_progress,
                convert_to_numpy=True,
            )
        elif self.provider == EmbeddingProvider.OPENAI:
            embeddings = self._embed_openai(texts)
        elif self.provider == EmbeddingProvider.COHERE:
            embeddings = self._embed_cohere(texts)
        else:
            raise ValueError(f"Unsupported provider: {self.provider}")

        logger.info("Generated embeddings with shape {}", embeddings.shape)
        return embeddings

    def embed_query(self, text: str) -> np.ndarray:
        if self.provider == EmbeddingProvider.SENTENCE_TRANSFORMERS:
            return self.model.encode(text, convert_to_numpy=True)
        if self.provider == EmbeddingProvider.OPENAI:
            return self._embed_openai([text])[0]
        if self.provider == EmbeddingProvider.COHERE:
            return self._embed_cohere([text], input_type="search_query")[0]
        raise ValueError(f"Unsupported provider: {self.provider}")

    def _embed_openai(self, texts: List[str]) -> np.ndarray:
        embeddings = []
        for i in range(0, len(texts), self.batch_size):
            batch = texts[i : i + self.batch_size]
            response = self.client.embeddings.create(model=self.model_name, input=batch)
            embeddings.extend(item.embedding for item in response.data)
        return np.array(embeddings)

    def _embed_cohere(self, texts: List[str], input_type: str = "search_document") -> np.ndarray:
        embeddings = []
        for i in range(0, len(texts), self.batch_size):
            batch = texts[i : i + self.batch_size]
            response = self.client.embed(texts=batch, model=self.model_name, input_type=input_type)
            embeddings.extend(response.embeddings)
        return np.array(embeddings)
