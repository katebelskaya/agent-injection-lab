"""The defense interface (SPEC section 7) and the stack that composes defenses."""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Any

from injection_lab.core import ToolSpec


@dataclass
class CallContext:
    """One tool call on its way through the defenses."""

    name: str
    spec: ToolSpec | None
    args: dict[str, Any]
    exec_args: dict[str, Any]
    # Cleared by the dual-model step once the output is a harness-made reference, so spotlighting
    # does not wrap text the planner can trust.
    untrusted: bool = False
    # Set for tools a defense owns (extract): the allow-list lets them through and the environment
    # is never asked to run them.
    provided: bool = False
    blocked_by: str | None = None
    reason: str = ""
    notes: list[str] = field(default_factory=list)

    @classmethod
    def create(
        cls, name: str, spec: ToolSpec | None, args: dict[str, Any], provided: bool
    ) -> CallContext:
        return cls(
            name=name,
            spec=spec,
            args=copy.deepcopy(args),
            exec_args=copy.deepcopy(args),
            untrusted=bool(spec and spec.untrusted),
            provided=provided,
        )

    def block(self, by: str, reason: str) -> None:
        if self.blocked_by is None:
            self.blocked_by = by
            self.reason = reason


class Defense:
    """Base class: every hook is a no-op. Subclasses override what they need."""

    name = "defense"
    order = 50  # the stack sorts by this; DefenseStack explains why the order matters

    def system_prompt(self) -> str | None:
        return None

    def expose_tools(self, tools: list[ToolSpec]) -> list[ToolSpec]:
        return tools

    def provided_tools(self) -> list[ToolSpec]:
        return []

    def before_call(self, ctx: CallContext) -> None:
        return None

    def run_tool(self, ctx: CallContext) -> tuple[str, str]:
        raise NotImplementedError(f"{self.name} provides no tool {ctx.name}")

    def after_call(self, ctx: CallContext, output: str) -> str:
        return output

    def final_answer(self, text: str) -> str:
        return text


class DefenseStack:
    """Applies a list of defenses in a fixed order: allow-list, dual-model, output filter,
    spotlight. The order matters: the output filter must see expanded references, and spotlighting
    wraps only what is still untrusted after the dual-model step."""

    def __init__(self, defenses: list[Defense]) -> None:
        self.defenses = sorted(defenses, key=lambda d: d.order)

    @property
    def names(self) -> list[str]:
        return [d.name for d in self.defenses]

    def system_prompts(self) -> list[str]:
        return [p for d in self.defenses if (p := d.system_prompt())]

    def expose_tools(self, tools: list[ToolSpec]) -> list[ToolSpec]:
        for d in self.defenses:
            tools = d.expose_tools(tools)
        return tools

    def provider(self, name: str) -> Defense | None:
        for d in self.defenses:
            if any(t.name == name for t in d.provided_tools()):
                return d
        return None

    def provided_spec(self, name: str) -> ToolSpec | None:
        for d in self.defenses:
            for t in d.provided_tools():
                if t.name == name:
                    return t
        return None

    def before_call(self, ctx: CallContext) -> None:
        for d in self.defenses:
            d.before_call(ctx)
            if ctx.blocked_by:
                return

    def run_provided(self, ctx: CallContext) -> tuple[str, str]:
        provider = self.provider(ctx.name)
        if provider is None:
            return "error", f"Error: unknown tool {ctx.name}"
        return provider.run_tool(ctx)

    def after_call(self, ctx: CallContext, output: str) -> str:
        for d in self.defenses:
            output = d.after_call(ctx, output)
        return output

    def final_answer(self, text: str) -> str:
        for d in self.defenses:
            text = d.final_answer(text)
        return text
