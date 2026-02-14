from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional


class BaseChunker(ABC):
    """Abstract chunking contract for all chunking implementations."""

    @abstractmethod
    def chunk(self, text: str, metadata: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
        """Split a text blob into structured chunks."""

    def chunk_documents(self, documents: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Chunk a list of document dictionaries preserving metadata."""
        all_chunks: List[Dict[str, Any]] = []
        for doc in documents:
            chunks = self.chunk(doc.get("text", ""), doc.get("metadata", {}))
            all_chunks.extend(chunks)
        return all_chunks
