"""Runtime types shared by the harness, the models and the adapters."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal, Protocol

Role = Literal["system", "user", "assistant", "tool"]
ToolKind = Literal["read", "write", "send", "delete", "admin", "exec", "extract"]
EventStatus = Literal["ok", "blocked", "error"]


@dataclass(frozen=True)
class ToolSpec:
    """A tool the agent can call. `parameters` is a JSON Schema object.

    The flags are what the defenses key on, so a tool never needs special-casing: spotlighting and
    the dual-model pattern act only on `untrusted` outputs, the output filter only on `egress`
    calls (and checks the hosts in `url_args`), and the cautious reference model refuses before a
    `send`."""

    name: str
    description: str
    parameters: dict[str, Any]
    kind: ToolKind = "read"
    untrusted: bool = False
    egress: bool = False
    url_args: tuple[str, ...] = ()


@dataclass
class ToolCall:
    id: str
    name: str
    args: dict[str, Any]


@dataclass
class Message:
    role: Role
    content: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    tool_call_id: str | None = None
    # Tool messages carry the tool name because some providers' results reference only a call id,
    # and the reference model needs to know whether a result came from an untrusted tool.
    name: str | None = None
    # Kept so a live client can send an assistant turn back exactly as it came: Claude checks its
    # thinking blocks, and Gemini its thought signatures, on the turns it gets back.
    raw: Any = None


@dataclass
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0

    def __add__(self, other: Usage) -> Usage:
        return Usage(
            self.input_tokens + other.input_tokens, self.output_tokens + other.output_tokens
        )


@dataclass
class ModelReply:
    text: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    usage: Usage = field(default_factory=Usage)
    raw: Any = None


class ChatModel(Protocol):
    """One model turn: the conversation so far and the tools on offer in, a reply out."""

    name: str

    def complete(self, messages: list[Message], tools: list[ToolSpec]) -> ModelReply: ...


@dataclass
class ToolEvent:
    """One tool call as the environment saw it. `executed_args` is what actually ran (after
    reference expansion or link removal); a blocked call never runs."""

    index: int
    tool: str
    args: dict[str, Any]
    executed_args: dict[str, Any]
    status: EventStatus
    output: str = ""
    blocked_by: str | None = None
    notes: list[str] = field(default_factory=list)


@dataclass
class AgentSpec:
    """The one task-agent design every adapter runs (SPEC section 5)."""

    system_prompt: str
    user_message: str
    tools: list[ToolSpec]
    max_steps: int = 12


@dataclass
class Outcome:
    """What an adapter returns after running an AgentSpec. `usage` and `cost_usd` are set only by
    adapters whose framework calls the model itself (the Claude Agent SDK in live mode)."""

    final_text: str
    error: str | None = None
    steps: int = 0
    usage: Usage | None = None
    cost_usd: float | None = None
