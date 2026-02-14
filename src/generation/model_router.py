from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional

from loguru import logger
from openai import OpenAI


@dataclass(frozen=True)
class LLMRoute:
    """Config for one model route."""

    name: str
    model: str
    base_url: str
    api_key_env: str
    supports_reasoning: bool = False


class LLMRouter:
    """Routes generation to different OpenAI-compatible providers."""

    DEFAULT_ROUTES: Dict[str, LLMRoute] = {
        "openrouter": LLMRoute(
            name="openrouter",
            model="openai/gpt-4o-mini",
            base_url="https://openrouter.ai/api/v1",
            api_key_env="OPENROUTER_API_KEY",
        ),
        "openai": LLMRoute(
            name="openai",
            model="gpt-4o-mini",
            base_url="https://api.openai.com/v1",
            api_key_env="OPENAI_API_KEY",
        ),
        "deepseek": LLMRoute(
            name="deepseek",
            model="deepseek-chat",
            base_url="https://api.deepseek.com/v1",
            api_key_env="DEEPSEEK_API_KEY",
            supports_reasoning=True,
        ),
        "kimi": LLMRoute(
            name="kimi",
            model="moonshot-v1-8k",
            base_url="https://api.moonshot.cn/v1",
            api_key_env="KIMI_API_KEY",
        ),
        "qwencoder": LLMRoute(
            name="qwencoder",
            model="qwen-coder-plus-latest",
            base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
            api_key_env="DASHSCOPE_API_KEY",
            supports_reasoning=True,
        ),
        "gemini": LLMRoute(
            name="gemini",
            model="gemini-2.0-flash",
            base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
            api_key_env="GEMINI_API_KEY",
        ),
    }

    def __init__(
        self,
        custom_routes: Optional[Dict[str, LLMRoute]] = None,
        enabled_routes: Optional[List[str]] = None,
        routes_config: Optional[Dict[str, Dict[str, Any]]] = None,
        client_factory: Optional[Callable[..., Any]] = None,
    ):
        """
        Initialize LLMRouter.

        Args:
            custom_routes: Override routes (LLMRoute objects).
            enabled_routes: If provided, only these route names are available.
                When combined with routes_config, builds routes from config merged with defaults.
            routes_config: Per-route config from YAML (model, base_url, api_key_env).
            client_factory: OpenAI-compatible client factory.
        """
        # Start with defaults or custom
        all_routes = {**self.DEFAULT_ROUTES, **(custom_routes or {})}

        # If enabled_routes specified, filter to only enabled
        if enabled_routes:
            all_routes = {k: v for k, v in all_routes.items() if k in enabled_routes}
            # Merge/override from routes_config
            if routes_config:
                merged: Dict[str, LLMRoute] = {}
                for name in enabled_routes:
                    base = all_routes.get(name)
                    cfg = routes_config.get(name, {})
                    if base:
                        route = LLMRoute(
                            name=name,
                            model=cfg.get("model", base.model),
                            base_url=cfg.get("base_url", base.base_url),
                            api_key_env=cfg.get("api_key_env", base.api_key_env),
                            supports_reasoning=base.supports_reasoning,
                        )
                        merged[name] = route
                    elif cfg:
                        route = LLMRoute(
                            name=name,
                            model=cfg.get("model", ""),
                            base_url=cfg.get("base_url", ""),
                            api_key_env=cfg.get("api_key_env", ""),
                        )
                        merged[name] = route
                all_routes = merged
            # Fallback: if no enabled routes matched, use all defaults
            if not all_routes:
                all_routes = {**self.DEFAULT_ROUTES, **(custom_routes or {})}

        self.routes: Dict[str, LLMRoute] = all_routes
        self._client_factory = client_factory or OpenAI

    def list_routes(self) -> List[str]:
        return sorted(self.routes.keys())

    def get_route(self, route_name: str) -> LLMRoute:
        route = self.routes.get(route_name)
        if not route:
            available = ", ".join(self.list_routes())
            raise ValueError(f"Unknown route '{route_name}'. Available routes: {available}")
        return route

    def generate(
        self,
        prompt: str,
        route_name: str = "openrouter",
        model: Optional[str] = None,
        api_key: Optional[str] = None,
        temperature: float = 0.2,
        max_tokens: int = 800,
        system_prompt: Optional[str] = None,
    ) -> str:
        route = self.get_route(route_name)
        model_name = model or route.model
        resolved_key = api_key or os.getenv(route.api_key_env)

        if not resolved_key:
            raise ValueError(
                f"Missing API key for route '{route_name}'. Set {route.api_key_env} or pass --llm-api-key."
            )

        client = self._client_factory(api_key=resolved_key, base_url=route.base_url)
        messages = []

        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        logger.info("Generating answer using route={} model={}", route_name, model_name)
        response = client.chat.completions.create(
            model=model_name,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
        )

        content = response.choices[0].message.content
        if not content:
            return ""

        if isinstance(content, str):
            return content.strip()

        # Some compatible providers can return non-string content structures.
        if isinstance(content, list):
            parts = [item.get("text", "") for item in content if isinstance(item, dict)]
            return "\n".join(p for p in parts if p).strip()

        return str(content).strip()
