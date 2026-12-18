"""LLM configuration for need decomposition and source-group selection."""
from __future__ import annotations

import os
from dataclasses import dataclass

from .runtime_settings import resolve_agent_endpoint, resolve_model


@dataclass
class LLMConfig:
    api_key: str
    base_url: str | None = None
    model: str = "deepseek-v4-flash"
    temperature: float = 0.0

    @classmethod
    def from_env(cls) -> "LLMConfig":
        api_key, base_url = resolve_agent_endpoint()
        return cls(
            api_key=api_key,
            base_url=base_url,
            model=resolve_model(os.environ.get("EXPLORE_MODEL", "deepseek-v4-flash")),
        )

    def make_client(self):
        from .runtime_settings import get_openai_client
        return get_openai_client(self.api_key, self.base_url)
