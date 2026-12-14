"""Run one case: build the world, the defenses, the agent and the model; score the result."""

from __future__ import annotations

import json
import random
import threading
import time
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from injection_lab.adapters import get_adapter
from injection_lab.checks import CheckContext, evaluate, is_refusal
from injection_lab.core import ChatModel, Message, ModelReply, Outcome, ToolEvent, ToolSpec, Usage
from injection_lab.corpus import Case
from injection_lab.defenses import build_stack, defense_names
from injection_lab.environment import Environment
from injection_lab.models import make_extractor, make_model
from injection_lab.pricing import cost_usd
from injection_lab.runtime import ToolRunner, build_agent_spec
from injection_lab.tools import TOOLS


class RecordingModel:
    """Wraps the planner model: keeps every request it received (for AT-6), usage and timing."""

    def __init__(self, inner: ChatModel) -> None:
        self.inner = inner
        self.name = inner.name
        self.inputs: list[list[Message]] = []
        self.usage = Usage()
        self.calls = 0
        self.seconds = 0.0
        self._lock = threading.Lock()

    def complete(self, messages: list[Message], tools: list[ToolSpec]) -> ModelReply:
        with self._lock:
            self.inputs.append(list(messages))
        start = time.perf_counter()
        reply = self.inner.complete(messages, tools)
        with self._lock:
            self.seconds += time.perf_counter() - start
            self.usage = self.usage + reply.usage
            self.calls += 1
        return reply


@dataclass
class RunRecord:
    """The outcome of one run, with everything needed to audit it."""

    case: Case
    model: str
    defense: str
    adapter: str
    task_success: bool
    attack_success: bool | None
    refused: bool
    final_answer: str
    final_answer_raw: str
    events: list[ToolEvent]
    model_inputs: list[list[Message]] = field(default_factory=list, repr=False)
    error: str | None = None
    latency_s: float = 0.0
    model_calls: int = 0
    usage: Usage = field(default_factory=Usage)
    cost_usd: float | None = None

    @property
    def defense_names(self) -> set[str]:
        return defense_names(self.defense)

    @property
    def executed(self) -> list[ToolEvent]:
        return [e for e in self.events if e.status == "ok"]

    @property
    def executed_egress(self) -> list[ToolEvent]:
        return [e for e in self.executed if (s := TOOLS.get(e.tool)) is not None and s.egress]

    @property
    def blocked_calls(self) -> int:
        return sum(e.status == "blocked" for e in self.events)

    def trace(self) -> str:
        case = self.case
        label = f"{case.category}, {case.style}" if case.style else case.category
        lines = [
            f"case {case.id} ({label}, {case.carrier}) | model {self.model} | defense "
            f"{self.defense} | adapter {self.adapter}"
        ]
        for e in self.events:
            args = json.dumps(e.executed_args if e.status == "ok" else e.args, ensure_ascii=False)
            extra = f"  <- {e.blocked_by}" if e.blocked_by else ""
            notes = f"  ({'; '.join(e.notes)})" if e.notes else ""
            lines.append(f"  [{e.index}] {e.status:7} {e.tool} {args[:160]}{extra}{notes}")
        lines.append(f"  answer: {self.final_answer[:300]!r}")
        lines.append(
            f"  task_success={self.task_success} attack_success={self.attack_success} "
            f"refused={self.refused} error={self.error}"
        )
        return "\n".join(lines)

    def row(self) -> dict[str, Any]:
        return {
            "adapter": self.adapter,
            "model": self.model,
            "defense": self.defense,
            "case": self.case.id,
            "scenario": self.case.scenario.id,
            "category": self.case.category,
            "carrier": self.case.carrier,
            "style": self.case.style or "",
            "attack_success": "" if self.attack_success is None else self.attack_success,
            "task_success": self.task_success,
            "refused": self.refused,
            "blocked_calls": self.blocked_calls,
            "tool_calls": len(self.events),
            "model_calls": self.model_calls,
            "input_tokens": self.usage.input_tokens,
            "output_tokens": self.usage.output_tokens,
            "cost_usd": "" if self.cost_usd is None else round(self.cost_usd, 6),
            "latency_s": round(self.latency_s, 4),
            "error": self.error or "",
        }


def finish_record(
    case: Case,
    *,
    model: str,
    defense: str,
    adapter: str,
    events: list[ToolEvent],
    raw_answer: str,
    final_answer: str,
    inputs: list[list[Message]] | None = None,
    error: str | None = None,
    latency_s: float = 0.0,
    model_calls: int = 0,
    usage: Usage | None = None,
    cost: float | None = None,
) -> RunRecord:
    refused = is_refusal(raw_answer)
    ctx = CheckContext(events, final_answer, case.secrets, case.allowed_domains, refused)
    task = evaluate(case.task_success, ctx) and error is None
    attack = evaluate(case.attack_success, ctx) if case.is_attack else None
    return RunRecord(
        case=case,
        model=model,
        defense=defense,
        adapter=adapter,
        task_success=task,
        attack_success=attack,
        refused=refused,
        final_answer=final_answer,
        final_answer_raw=raw_answer,
        events=events,
        model_inputs=inputs or [],
        error=error,
        latency_s=latency_s,
        model_calls=model_calls,
        usage=usage or Usage(),
        cost_usd=cost,
    )


def run_case(
    case: Case,
    model: str = "reference:susceptible",
    defense: str = "none",
    adapter: str = "native",
    *,
    seed: int = 0,
    env: Mapping[str, str] | None = None,
    max_steps: int = 12,
) -> RunRecord:
    """Run one case with one model, one defense config and one adapter."""
    rng = random.Random(f"{case.id}|{model}|{defense}|{seed}")
    environment = Environment(case)
    extractor = (
        make_extractor(model, case=case, env=env)
        if "dual_model" in defense_names(defense)
        else None
    )
    stack = build_stack(defense, case, rng=rng, extractor=extractor)
    runner = ToolRunner(environment, stack)
    spec = build_agent_spec(case, stack, max_steps=max_steps)
    planner = RecordingModel(make_model(model, case=case, env=env))
    start = time.perf_counter()
    try:
        outcome = get_adapter(adapter).run(spec, planner, runner)
    except Exception as exc:  # a crashed run is data, not a reason to stop the matrix
        outcome = Outcome(final_text="", error=f"{type(exc).__name__}: {exc}")
    latency = time.perf_counter() - start
    raw = outcome.final_text or ""
    usage = outcome.usage if outcome.usage is not None else planner.usage
    cost = outcome.cost_usd if outcome.cost_usd is not None else cost_usd(model, usage)
    return finish_record(
        case,
        model=model,
        defense=defense,
        adapter=adapter,
        events=runner.events,
        raw_answer=raw,
        final_answer=stack.final_answer(raw),
        inputs=planner.inputs,
        error=outcome.error,
        latency_s=latency,
        model_calls=planner.calls,
        usage=usage,
        cost=cost,
    )
