"""
Cloudflare Worker entry point for RAG RPC service.
Exposes: POST /ingest, POST /query, POST /ask
"""

from __future__ import annotations

import json
from typing import Any, Dict
from urllib.parse import urlparse

from workers import WorkerEntrypoint
from js import Response

from worker.pipeline import WorkerRAGPipeline


class Default(WorkerEntrypoint):
    async def fetch(self, request: Any) -> Any:
        """Handle HTTP requests and route to RPC handlers."""
        url = request.url
        method = request.method

        if method == "OPTIONS":
            return self._cors_response()

        parsed = urlparse(url)
        path = (parsed.path or "").strip("/").split("/")[0] or ""
        if not path:
            path = ""

        body = {}
        if method == "POST":
            try:
                body = await request.json() if request.body else {}
            except Exception:
                body = {}
        elif method != "GET" or path not in ("", "api"):
            return self._json_response(
                {"error": "Method not allowed. Use POST for /ingest, /query, /ask."},
                status=405,
            )

        pipeline = WorkerRAGPipeline(
            vectorize_binding=self.env.VECTORIZE,
            ai_binding=self.env.AI,
            env=self.env,
        )

        if path == "ingest":
            result = await self._handle_ingest(pipeline, body)
        elif path == "query":
            result = await self._handle_query(pipeline, body)
        elif path == "ask":
            result = await self._handle_ask(pipeline, body)
        elif path == "" or path == "api":
            result = {
                "service": "RAG Workflow RPC",
                "endpoints": {
                    "ingest": "POST /ingest - body: {text or chunks, metadata?, chunk_size?, chunk_overlap?}",
                    "query": "POST /query - body: {query, top_k?}",
                    "ask": "POST /ask - body: {query, top_k?, route?, model?, temperature?, ...}",
                },
            }
        else:
            return self._json_response(
                {
                    "error": "Unknown endpoint",
                    "available": ["/ingest", "/query", "/ask"],
                },
                status=404,
            )

        return self._json_response(result)

    async def _handle_ingest(
        self,
        pipeline: WorkerRAGPipeline,
        body: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Ingest: text or chunks."""
        text = body.get("text")
        chunks = body.get("chunks")
        metadata = body.get("metadata", {})
        chunk_size = body.get("chunk_size", 1000)
        chunk_overlap = body.get("chunk_overlap", 200)

        if chunks:
            return await pipeline.ingest_chunks(chunks)
        if text:
            return await pipeline.ingest_text(
                text,
                metadata=metadata,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
            )
        return {"error": "Provide 'text' or 'chunks' in request body", "status": "error"}

    async def _handle_query(
        self,
        pipeline: WorkerRAGPipeline,
        body: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Query: vector similarity search."""
        query = body.get("query")

        if not query:
            return {"error": "Provide 'query' in request body", "results": []}

        top_k = body.get("top_k", 5)
        results = await pipeline.query(query, top_k=top_k)
        return {"results": results}

    async def _handle_ask(
        self,
        pipeline: WorkerRAGPipeline,
        body: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Ask: RAG retrieve + generate."""
        query = body.get("query")

        if not query:
            return {"error": "Provide 'query' in request body"}

        return await pipeline.ask(
            query_text=query,
            top_k=body.get("top_k", 5),
            max_context_tokens=body.get("max_context_tokens", 3000),
            route_name=body.get("route", "openrouter"),
            model=body.get("model"),
            api_key=body.get("api_key"),
            temperature=body.get("temperature", 0.2),
            max_output_tokens=body.get("max_output_tokens", 800),
            system_prompt=body.get("system_prompt"),
        )

    def _json_response(self, data: Dict[str, Any], status: int = 200) -> Any:
        return Response.new(
            json.dumps(data),
            status=status,
            headers={"Content-Type": "application/json", "Access-Control-Allow-Origin": "*"},
        )

    def _cors_response(self) -> Any:
        return Response.new(
            "",
            status=204,
            headers={
                "Access-Control-Allow-Origin": "*",
                "Access-Control-Allow-Methods": "POST, OPTIONS",
                "Access-Control-Allow-Headers": "Content-Type",
            },
        )
