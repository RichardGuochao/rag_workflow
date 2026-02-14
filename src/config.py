"""Configuration loading and parsing for RAG workflow."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

try:
    import yaml
except ImportError:
    yaml = None  # type: ignore


def load_config(config_path: str | Path = "config/config.yaml") -> Dict[str, Any]:
    """Load config from YAML. Returns empty dict if file not found or yaml unavailable."""
    if yaml is None:
        return {}
    path = Path(config_path)
    if not path.exists():
        return {}
    with open(path) as f:
        return yaml.safe_load(f) or {}


def get_enabled_embedding_providers(config: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    """
    Extract enabled embedding providers from config.
    Returns dict of provider_name -> {model_name, enabled, ...} for enabled providers only.
    """
    try:
        emb = config.get("rag", {}).get("embeddings", {})
        providers = emb.get("providers", {})

        # Fallback: legacy flat structure (provider, model_name at top level)
        if not providers:
            provider = emb.get("provider", "sentence_transformers")
            model_name = emb.get("model_name", "sentence-transformers/all-MiniLM-L6-v2")
            return {
                provider: {
                    "model_name": model_name,
                    "enabled": True,
                }
            }

        enabled_providers: Dict[str, Dict[str, Any]] = {}
        for name, cfg in providers.items():
            if not isinstance(cfg, dict):
                continue
            # enabled defaults to True if not specified
            if cfg.get("enabled", True):
                model_name = cfg.get(
                    "model_name",
                    "sentence-transformers/all-MiniLM-L6-v2"
                    if name == "sentence_transformers"
                    else "text-embedding-3-small"
                    if name == "openai"
                    else "embed-english-v3.0",
                )
                enabled_providers[name] = {"model_name": model_name, "enabled": True}
        return enabled_providers
    except (KeyError, TypeError):
        return {
            "sentence_transformers": {
                "model_name": "sentence-transformers/all-MiniLM-L6-v2",
                "enabled": True,
            }
        }


def get_embedding_defaults(config: Dict[str, Any]) -> Dict[str, Any]:
    """Extract embedding defaults from config (provider, model_name, batch_size)."""
    try:
        emb = config.get("rag", {}).get("embeddings", {})
        enabled = get_enabled_embedding_providers(config)

        # Default provider: from config 'default' or first enabled
        default_provider = emb.get("default")
        if not default_provider or default_provider not in enabled:
            default_provider = next(iter(enabled), "sentence_transformers")

        provider_cfg = enabled.get(default_provider, {})
        model_name = provider_cfg.get("model_name", "sentence-transformers/all-MiniLM-L6-v2")
        batch_size = emb.get("batch_size", 32)

        return {
            "provider": default_provider,
            "model_name": model_name,
            "batch_size": batch_size,
            "enabled_providers": list(enabled.keys()),
        }
    except (KeyError, TypeError):
        return {
            "provider": "sentence_transformers",
            "model_name": "sentence-transformers/all-MiniLM-L6-v2",
            "batch_size": 32,
            "enabled_providers": ["sentence_transformers"],
        }


def get_enabled_llm_routes(config: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    """
    Extract enabled LLM routes from config.
    Returns dict of route_name -> {model, base_url, api_key_env, enabled} for enabled only.
    """
    try:
        gen = config.get("rag", {}).get("generation", {})
        routes = gen.get("routes", {})

        if not routes:
            return {}

        enabled_routes: Dict[str, Dict[str, Any]] = {}
        for name, cfg in routes.items():
            if not isinstance(cfg, dict):
                continue
            if cfg.get("enabled", True):
                enabled_routes[name] = {
                    "model": cfg.get("model", ""),
                    "base_url": cfg.get("base_url", ""),
                    "api_key_env": cfg.get("api_key_env", ""),
                }
        return enabled_routes
    except (KeyError, TypeError):
        return {}


def get_llm_defaults(config: Dict[str, Any]) -> Dict[str, Any]:
    """Extract LLM defaults (default route, enabled routes list)."""
    try:
        gen = config.get("rag", {}).get("generation", {})
        enabled = get_enabled_llm_routes(config)

        default_route = gen.get("route", "openrouter")
        if default_route not in enabled and enabled:
            default_route = next(iter(enabled))
        elif not enabled:
            default_route = "openrouter"

        return {
            "route": default_route,
            "enabled_routes": list(enabled.keys()),
            "routes_config": enabled,
        }
    except (KeyError, TypeError):
        return {
            "route": "openrouter",
            "enabled_routes": ["openrouter"],
            "routes_config": {},
        }
