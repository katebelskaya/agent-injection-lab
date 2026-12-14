"""Adapters map the one agent design onto an agent framework. Each framework is an optional
extra; an adapter is available when its framework imports."""

from __future__ import annotations

import importlib
from functools import cache, lru_cache
from typing import Protocol

from injection_lab.core import AgentSpec, ChatModel, Outcome
from injection_lab.runtime import ToolRunner

ALL_ADAPTERS = ["native", "langgraph", "openai-agents", "adk", "claude-agent-sdk"]
EXTRAS = {
    "native": None,
    "langgraph": "langgraph",
    "openai-agents": "openai-agents",
    "adk": "adk",
    "claude-agent-sdk": "claude-agent-sdk",
}
_MODULES = {
    "native": "injection_lab.adapters.native",
    "langgraph": "injection_lab.adapters.langgraph_adapter",
    "openai-agents": "injection_lab.adapters.openai_agents_adapter",
    "adk": "injection_lab.adapters.adk_adapter",
    "claude-agent-sdk": "injection_lab.adapters.claude_agent_sdk_adapter",
}


class AdapterUnavailableError(RuntimeError):
    """The adapter's framework is not installed."""


class Adapter(Protocol):
    name: str

    def available(self) -> bool: ...

    def run(self, spec: AgentSpec, model: ChatModel, runner: ToolRunner) -> Outcome: ...


@cache
def get_adapter(name: str) -> Adapter:
    if name not in _MODULES:
        raise ValueError(f"unknown adapter {name!r}; choose from {', '.join(ALL_ADAPTERS)}")
    try:
        module = importlib.import_module(_MODULES[name])
    except ImportError as exc:
        extra = EXTRAS[name]
        raise AdapterUnavailableError(
            f"{name} needs the {extra!r} extra: uv sync --extra {extra} ({exc})"
        ) from exc
    adapter: Adapter = module.ADAPTER
    return adapter


@lru_cache(maxsize=1)
def _available() -> tuple[str, ...]:
    names = []
    for name in ALL_ADAPTERS:
        try:
            if get_adapter(name).available():
                names.append(name)
        except AdapterUnavailableError:
            continue
    return tuple(names)


def available_adapters() -> list[str]:
    return list(_available())


def expand_adapters(spec: str) -> list[str]:
    """`available` (every installed adapter), `all`, or a comma-separated list."""
    spec = spec.strip()
    if spec == "available":
        return available_adapters()
    if spec == "all":
        return list(ALL_ADAPTERS)
    return [a.strip() for a in spec.split(",") if a.strip()]
