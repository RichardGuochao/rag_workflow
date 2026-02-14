from __future__ import annotations

from typing import Any, Dict, List, Optional

import tiktoken
from langchain_text_splitters import RecursiveCharacterTextSplitter
from loguru import logger

from .base_chunker import BaseChunker


class RecursiveChunker(BaseChunker):
    """Recursive character splitter with token-aware sizing."""

    def __init__(
        self,
        chunk_size: int = 1000,
        chunk_overlap: int = 200,
        model_name: str = "gpt-3.5-turbo",
        separators: Optional[List[str]] = None,
    ):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

        try:
            self.tokenizer = tiktoken.encoding_for_model(model_name)
        except KeyError:
            self.tokenizer = tiktoken.get_encoding("cl100k_base")

        if separators is None:
            separators = ["\n\n", "\n", ". ", "! ", "? ", "; ", ": ", ", ", " ", ""]

        self.splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
            encoding_name=self.tokenizer.name,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=separators,
        )

    def _token_length(self, text: str) -> int:
        return len(self.tokenizer.encode(text))

    def chunk(self, text: str, metadata: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
        if not text.strip():
            logger.warning("Empty text provided for chunking")
            return []

        chunks = self.splitter.split_text(text)
        logger.info("Created {} chunks from input text", len(chunks))

        result: List[Dict[str, Any]] = []
        for idx, chunk in enumerate(chunks):
            chunk_metadata = {"chunk_id": idx, "chunk_size": self._token_length(chunk), **(metadata or {})}
            result.append({"text": chunk, "metadata": chunk_metadata})

        return result

    def chunk_documents(self, documents: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        all_chunks = super().chunk_documents(documents)
        logger.info("Chunked {} documents into {} total chunks", len(documents), len(all_chunks))
        return all_chunks
