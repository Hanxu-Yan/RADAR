"""Unified LLM call trace for each query.

This module records side-channel observations only; it does not participate in
request construction, response parsing, or control flow. Failed trace records
are silently discarded and must not affect the system's answer.
"""
from __future__ import annotations

from copy import deepcopy
from contextlib import contextmanager
from contextvars import ContextVar
import json
import os
import threading
from typing import Any, Iterator

from .utils import make_json_safe


TRACE_SCHEMA_VERSION = 1


class LLMTraceCollector:
    """Thread-safely collect all physical LLM calls made for one query."""

    def __init__(self, metadata: dict[str, Any] | None = None) -> None:
        self._metadata = make_json_safe(metadata or {})
        self._calls: list[dict[str, Any]] = []
        self._lock = threading.Lock()

    def append(self, record: dict[str, Any]) -> None:
        try:
            safe_record = make_json_safe(record)
            with self._lock:
                safe_record["call_index"] = len(self._calls)
                self._calls.append(safe_record)
        except Exception:
            # Tracing is a side channel; serialization failures must not
            # affect the main execution path.
            return

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            calls = make_json_safe(self._calls)
        return {
            "schema_version": TRACE_SCHEMA_VERSION,
            **make_json_safe(self._metadata),
            "calls": calls,
        }


_COLLECTOR: ContextVar[LLMTraceCollector | None] = ContextVar(
    "radar_llm_trace_collector",
    default=None,
)
_STAGE: ContextVar[str] = ContextVar("radar_llm_trace_stage", default="")


def _trace_enabled() -> bool:
    return os.environ.get("RADAR_TRACE_LLM", "1").lower() not in {
        "0", "false", "no",
    }


@contextmanager
def llm_trace_session(**metadata: Any) -> Iterator[LLMTraceCollector]:
    """Bind an independent collector to one query for concurrent benchmark workers."""

    collector = LLMTraceCollector(metadata)
    token = _COLLECTOR.set(collector)
    try:
        yield collector
    finally:
        _COLLECTOR.reset(token)


@contextmanager
def llm_trace_stage(stage: str) -> Iterator[None]:
    """Attach a readable stage name to the current call without changing any LLM parameters."""

    token = _STAGE.set(str(stage or ""))
    try:
        yield
    finally:
        _STAGE.reset(token)


def llm_trace_active() -> bool:
    return _trace_enabled() and _COLLECTOR.get() is not None


def current_llm_trace_stage() -> str:
    return _STAGE.get()


def record_llm_call(record: dict[str, Any]) -> None:
    """Record on a best-effort basis; do nothing when no session is bound or tracing is disabled."""

    if not _trace_enabled():
        return
    collector = _COLLECTOR.get()
    if collector is None:
        return
    collector.append(record)


def current_llm_trace_snapshot() -> dict[str, Any]:
    collector = _COLLECTOR.get()
    if collector is None:
        return {
            "schema_version": TRACE_SCHEMA_VERSION,
            "calls": [],
        }
    return collector.snapshot()


def compact_llm_trace(trace: dict[str, Any]) -> dict[str, Any]:
    """Encode a snapshot for storage without changing live requests or responses.

    Schema 2 stores request messages and tool definitions in query-local pools.
    Response fields shared with ``message`` are kept at the response top level.
    Use ``expand_llm_trace`` before inspecting complete requests or replaying.
    """
    packed = deepcopy(trace)
    version = packed.get("schema_version", 1)
    if version == 2:
        return packed
    if version != 1:
        raise ValueError(f"Unsupported LLM trace schema: {version}")
    pools: dict[str, list[Any]] = {"messages": [], "tools": []}
    indices: dict[str, dict[str, int]] = {key: {} for key in pools}

    def intern(kind: str, value: Any) -> int:
        key = json.dumps(value, ensure_ascii=False, separators=(",", ":"))
        if key not in indices[kind]:
            indices[kind][key] = len(pools[kind])
            pools[kind].append(value)
        return indices[kind][key]

    for call in packed.get("calls", []):
        request = call.get("request") or {}
        if isinstance(request.get("messages"), list):
            request["message_refs"] = [
                intern("messages", message) for message in request.pop("messages")
            ]
        if isinstance(request.get("tools"), list):
            request["tools_ref"] = intern("tools", request.pop("tools"))
        response = call.get("response") or {}
        message = response.get("message")
        if isinstance(message, dict):
            shared = [
                key for key in ("content", "reasoning_content", "tool_calls")
                if key in response and key in message and response[key] == message[key]
            ]
            if shared:
                response["message_shared_fields"] = shared
                for key in shared:
                    del message[key]
    packed["schema_version"] = 2
    packed["pools"] = pools
    return packed


def expand_llm_trace(trace: dict[str, Any]) -> dict[str, Any]:
    """Expand schema 2 snapshots and pass through full schema 1 snapshots."""
    expanded = deepcopy(trace)
    version = expanded.get("schema_version", 1)
    if version == 1:
        return expanded
    if version != 2:
        raise ValueError(f"Unsupported LLM trace schema: {version}")
    pools = expanded.pop("pools")
    for call in expanded.get("calls", []):
        request = call.get("request") or {}
        if "message_refs" in request:
            request["messages"] = [
                deepcopy(pools["messages"][index])
                for index in request.pop("message_refs")
            ]
        if "tools_ref" in request:
            request["tools"] = deepcopy(pools["tools"][request.pop("tools_ref")])
        response = call.get("response") or {}
        for key in response.pop("message_shared_fields", []):
            response["message"][key] = deepcopy(response[key])
    expanded["schema_version"] = 1
    return expanded
