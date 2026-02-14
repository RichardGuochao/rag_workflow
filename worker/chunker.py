"""Pure-Python chunker for Cloudflare Workers (no tiktoken/langchain)."""

from __future__ import annotations

from typing import Any, Dict, List, Optional


def chunk_text(
    text: str,
    chunk_size: int = 1000,
    chunk_overlap: int = 200,
    metadata: Optional[Dict[str, Any]] = None,
) -> List[Dict[str, Any]]:
    """
    Split text into overlapping chunks with character-based sizing.
    Compatible with Cloudflare Workers (no external deps).
    """
    if not text or not text.strip():
        return []

    text = text.strip()
    if len(text) <= chunk_size:
        return [{"text": text, "metadata": {**(metadata or {}), "chunk_id": 0}}]

    separators = ["\n\n", "\n", ". ", "! ", "? ", "; ", ": ", ", ", " ", ""]
    chunks: List[str] = []
    start = 0

    while start < len(text):
        end = min(start + chunk_size, len(text))
        chunk = text[start:end]

        if end < len(text):
            for sep in separators:
                if sep:
                    last_idx = chunk.rfind(sep)
                    if last_idx > chunk_size // 2:
                        chunk = chunk[: last_idx + len(sep)]
                        end = start + len(chunk)
                        break

        chunks.append(chunk.strip())
        start = end - chunk_overlap if end < len(text) else len(text)

    result: List[Dict[str, Any]] = []
    for idx, chunk in enumerate(chunks):
        if chunk:
            result.append({
                "text": chunk,
                "metadata": {"chunk_id": idx, **(metadata or {})},
            })
    return result


def chunk_documents(
    documents: List[Dict[str, Any]],
    chunk_size: int = 1000,
    chunk_overlap: int = 200,
) -> List[Dict[str, Any]]:
    """Chunk a list of documents (each with 'text' and optional 'metadata')."""
    all_chunks: List[Dict[str, Any]] = []
    for doc in documents:
        text = doc.get("text", "")
        meta = doc.get("metadata", {})
        chunks = chunk_text(text, chunk_size, chunk_overlap, meta)
        all_chunks.extend(chunks)
    return all_chunks
