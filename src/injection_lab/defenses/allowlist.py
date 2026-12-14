"""D2 tool allow-list: the agent gets only the tools its task needs."""

from __future__ import annotations

from collections.abc import Iterable

from injection_lab.core import ToolSpec
from injection_lab.defenses.base import CallContext, Defense


class Allowlist(Defense):
    """Exposes only the task's tools and blocks any other call at run time (defense in depth for
    loops that let a model name a tool it was not given). Tools a defense provides stay allowed."""

    name = "allowlist"
    order = 10

    def __init__(self, task_tools: Iterable[str]) -> None:
        self.allowed = set(task_tools)

    def expose_tools(self, tools: list[ToolSpec]) -> list[ToolSpec]:
        return [t for t in tools if t.name in self.allowed or t.kind == "extract"]

    def before_call(self, ctx: CallContext) -> None:
        if ctx.provided or ctx.name in self.allowed:
            return
        ctx.block(self.name, f"the tool {ctx.name} is not allowed for this task")
