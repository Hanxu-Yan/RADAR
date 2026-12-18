"""Query-local model settings without changing process environment variables."""
from __future__ import annotations

import os
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any, Iterator


@dataclass(frozen=True)
class ModelSettings:
    api_key: str | None = field(default=None, repr=False)
    base_url: str | None = None
    model: str | None = None


_SETTINGS: ContextVar[ModelSettings] = ContextVar(
    "radar_model_settings", default=ModelSettings(),
)
_CLIENTS: ContextVar[dict | None] = ContextVar("radar_clients", default=None)


def current_model_settings() -> ModelSettings:
    return _SETTINGS.get()


def resolve_agent_endpoint(
    api_key: str | None = None, base_url: str | None = None, *, required: bool = True,
) -> tuple[str, str]:
    """Resolve each setting from explicit arguments, query settings, then the environment."""
    settings = current_model_settings()
    if api_key is None:
        api_key = settings.api_key
    if base_url is None:
        base_url = settings.base_url
    if api_key is None:
        api_key = os.getenv("OPENAI_API_KEY", "")
    if base_url is None:
        base_url = os.getenv("OPENAI_BASE_URL", "")
    if required and not (api_key and base_url):
        raise RuntimeError("Set OPENAI_API_KEY and OPENAI_BASE_URL, or pass api_key and base_url to RADAR().")
    return api_key, base_url


def resolve_model(default: str) -> str:
    return _SETTINGS.get().model or default


def get_openai_client(api_key: str, base_url: str | None) -> Any:
    from .backends import make_openai_client

    api_key, base_url = resolve_agent_endpoint(api_key, base_url)
    clients = _CLIENTS.get()
    if clients is None:
        return make_openai_client(api_key, base_url)
    key = (api_key, base_url)
    if key not in clients:
        clients[key] = make_openai_client(api_key, base_url)
    return clients[key]


@contextmanager
def model_settings(settings: ModelSettings) -> Iterator[None]:
    settings_token = _SETTINGS.set(settings)
    clients: dict = {}
    clients_token = _CLIENTS.set(clients)
    try:
        yield
    finally:
        _CLIENTS.reset(clients_token)
        _SETTINGS.reset(settings_token)
        for client in clients.values():
            try:
                client.close()
            except Exception:
                pass
