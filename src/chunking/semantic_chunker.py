from __future__ import annotations

from typing import Any, Dict, List, Optional

import nltk
import numpy as np
from loguru import logger
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

from .base_chunker import BaseChunker


try:
    nltk.data.find("tokenizers/punkt")
except LookupError:
    nltk.download("punkt", quiet=True)


class SemanticChunker(BaseChunker):
    """Creates chunks based on semantic similarity between sentences."""

    def __init__(
        self,
        embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2",
        similarity_threshold: float = 0.5,
        min_chunk_size: int = 100,
        max_chunk_size: int = 2000,
    ):
        self.model = SentenceTransformer(embedding_model)
        self.similarity_threshold = similarity_threshold
        self.min_chunk_size = min_chunk_size
        self.max_chunk_size = max_chunk_size

        logger.info("Initialized SemanticChunker with {}", embedding_model)

    def chunk(self, text: str, metadata: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
        sentences = nltk.sent_tokenize(text)

        if len(sentences) < 2:
            return [{"text": text, "metadata": {**(metadata or {}), "chunk_id": 0}}]

        embeddings = self.model.encode(sentences)

        similarities = []
        for i in range(len(embeddings) - 1):
            sim = cosine_similarity(embeddings[i].reshape(1, -1), embeddings[i + 1].reshape(1, -1))[0][0]
            similarities.append(float(sim))

        breakpoints = [0]
        current_chunk_size = len(sentences[0])

        for i, sim in enumerate(similarities):
            sentence_length = len(sentences[i + 1])

            if (
                (sim < self.similarity_threshold and current_chunk_size >= self.min_chunk_size)
                or (current_chunk_size + sentence_length > self.max_chunk_size)
            ):
                breakpoints.append(i + 1)
                current_chunk_size = sentence_length
            else:
                current_chunk_size += sentence_length

        breakpoints.append(len(sentences))

        chunks = []
        for i in range(len(breakpoints) - 1):
            start = breakpoints[i]
            end = breakpoints[i + 1]

            chunk_text = " ".join(sentences[start:end])
            chunk_metadata = {
                "chunk_id": i,
                "sentence_count": end - start,
                "semantic_chunk": True,
                **(metadata or {}),
            }
            chunks.append({"text": chunk_text, "metadata": chunk_metadata})

        logger.info("Created {} semantic chunks from {} sentences", len(chunks), len(sentences))
        return chunks
