"""Async LLM client for OpenRouter/OpenAI-compatible APIs in Workers."""

from __future__ import annotations

import os
from typing import Any, Optional

import httpx


# Default route configs (mirror model_router)
DEFAULT_ROUTES = {
    "openrouter": {
        "model": "openai/gpt-4o-mini",
        "base_url": "https://openrouter.ai/api/v1",
        "api_key_env": "OPENROUTER_API_KEY",
    },
    "openai": {
        "model": "gpt-4o-mini",
        "base_url": "https://api.openai.com/v1",
        "api_key_env": "OPENAI_API_KEY",
    },
    "deepseek": {
        "model": "deepseek-chat",
        "base_url": "https://api.deepseek.com/v1",
        "api_key_env": "DEEPSEEK_API_KEY",
    },
    "kimi": {
        "model": "moonshot-v1-8k",
        "base_url": "https://api.moonshot.cn/v1",
        "api_key_env": "KIMI_API_KEY",
    },
}


async def generate(
    prompt: str,
    route_name: str = "openrouter",
    model: Optional[str] = None,
    api_key: Optional[str] = None,
    temperature: float = 0.2,
    max_tokens: int = 800,
    system_prompt: Optional[str] = None,
    env: Optional[Any] = None,
) -> str:
    """
    Generate text via OpenAI-compatible API.
    Api key from env secret if not passed.
    """
    route = DEFAULT_ROUTES.get(route_name, DEFAULT_ROUTES["openrouter"])
    model_name = model or route["model"]
    api_key_env = route["api_key_env"]
    resolved_key = api_key
    if not resolved_key and env:
        resolved_key = getattr(env, api_key_env, None)
    if not resolved_key:
        resolved_key = os.getenv(api_key_env)
    if not resolved_key:
        raise ValueError(f"Missing API key. Set {api_key_env} or pass api_key.")

    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": prompt})

    url = f"{route['base_url'].rstrip('/')}/chat/completions"
    payload = {
        "model": model_name,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }

    async with httpx.AsyncClient(timeout=60.0) as client:
        resp = await client.post(
            url,
            json=payload,
            headers={"Authorization": f"Bearer {resolved_key}"},
        )
        resp.raise_for_status()
        data = resp.json()
        choices = data.get("choices", [])
        if not choices:
            return ""
        content = choices[0].get("message", {}).get("content", "")
        return (content or "").strip()
