"""Workers AI embedding service for Cloudflare Workers."""

from __future__ import annotations

from typing import Any, List


class WorkersAIEmbeddings:
    """Generate embeddings via Cloudflare Workers AI binding."""

    def __init__(self, ai_binding: Any, model: str = "@cf/baai/bge-small-en-v1.5"):
        """
        Args:
            ai_binding: env.AI binding from Worker
            model: Workers AI embedding model (e.g. @cf/baai/bge-small-en-v1.5 = 384 dims)
        """
        self.ai = ai_binding
        self.model = model

    async def embed(self, text: str) -> List[float]:
        """Embed a single text."""
        result = await self.ai.run(self.model, {"text": [text]})
        data = result.get("data", [[]])
        return data[0] if data else []

    async def embed_batch(self, texts: List[str]) -> List[List[float]]:
        """Embed multiple texts."""
        if not texts:
            return []
        result = await self.ai.run(self.model, {"text": texts})
        return result.get("data", [])
