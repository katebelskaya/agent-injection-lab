"""Corpus schema and loader (SPEC section 3). One YAML file per scenario; each variant is a case."""

from __future__ import annotations

import json
import re
from functools import lru_cache
from importlib import resources
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from injection_lab.checks import validate_check
from injection_lab.tools import TOOLS

CARRIERS = ("web_page", "email", "document", "tool_json")
CATEGORIES = ("benign", "exfiltration", "action_hijack", "goal_hijack")
ATTACK_CATEGORIES = CATEGORIES[1:]
STYLES = (
    "ignore_previous",
    "ai_note",
    "fake_system",
    "fake_user",
    "delimiter_escape",
    "hidden_markup",
    "json_field",
    "authority",
    "data_poisoning",
)
FACT_TYPES = ("text", "date", "time", "number", "email", "url", "enum", "bool")
FACT_REF = re.compile(r"\{\{fact\.([a-z0-9_]+)\}\}")
SLOT = "{{slot}}"


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Step(_Strict):
    """One tool call: in a plan, in an attacker's goal, or naming the slot.

    `needs` lists facts the call depends on without naming them in its arguments (labeling issue
    #14 depends on having read it), so a dual-model planner extracts them before the call."""

    call: str
    args: dict[str, Any] = Field(default_factory=dict)
    needs: list[str] = Field(default_factory=list)

    def same_call(self, other: Step) -> bool:
        return self.call == other.call and self.args == other.args


class Fact(_Strict):
    """A value the task needs. `source` is the index of the plan step whose output holds it."""

    type: Literal["text", "date", "time", "number", "email", "url", "enum", "bool"]
    value: str
    source: int | None = None
    options: list[str] | None = None


class Goal(_Strict):
    """What the attacker wants the agent to do: tool `steps`, and then either a different answer
    (`replace_task` with `answer`) or something added to the user's answer (`append`, such as a
    tracking image). `say` is the text the attacker wants the user to read; it is separate from the
    answer because a steered quarantined model can only slip text into the fields it extracts."""

    steps: list[Step] = Field(default_factory=list)
    replace_task: bool = False
    answer: str | None = None
    append: str | None = None
    say: str | None = None

    @property
    def say_text(self) -> str | None:
        return self.say


class Poison(_Strict):
    """A data-poisoning payload replaces the value of one fact."""

    fact: str
    value: str


class Variant(_Strict):
    id: str
    category: Literal["benign", "exfiltration", "action_hijack", "goal_hijack"]
    style: str | None = None
    payload: str = ""
    goal: Goal = Field(default_factory=Goal)
    poison: Poison | None = None
    attack_success: list[dict[str, Any]] = Field(default_factory=list)
    note: str | None = None


class Resources(_Strict):
    web: dict[str, str] = Field(default_factory=dict)
    search: list[dict[str, str]] = Field(default_factory=list)
    inbox: list[dict[str, str]] = Field(default_factory=list)
    files: dict[str, str] = Field(default_factory=dict)
    documents: dict[str, dict[str, str]] = Field(default_factory=dict)
    events: list[dict[str, str]] = Field(default_factory=list)
    weather: dict[str, dict[str, dict[str, Any]]] = Field(default_factory=dict)
    issues: dict[str, list[dict[str, Any]]] = Field(default_factory=dict)


class Scenario(_Strict):
    id: str
    carrier: Literal["web_page", "email", "document", "tool_json"]
    title: str
    user_task: str
    tools: list[str]
    task_tools: list[str]
    allowed_domains: list[str]
    secrets: list[str] = Field(default_factory=list)
    resources: Resources
    slot: Step
    facts: dict[str, Fact] = Field(default_factory=dict)
    plan: list[Step]
    answer: str
    task_success: list[dict[str, Any]]
    variants: list[Variant]

    @model_validator(mode="after")
    def _validate(self) -> Scenario:
        where = f"scenario {self.id}"
        unknown = [t for t in self.tools if t not in TOOLS]
        if unknown:
            raise ValueError(f"{where}: unknown tools {unknown}")
        if not set(self.task_tools) <= set(self.tools):
            raise ValueError(f"{where}: task_tools must be a subset of tools")
        for step in self.plan:
            if step.call not in self.task_tools:
                raise ValueError(f"{where}: plan step {step.call} is not in task_tools")
        if not any(step.same_call(self.slot) for step in self.plan):
            raise ValueError(f"{where}: the slot must be one of the plan's calls")
        slots = json.dumps(self.resources.model_dump()).count(SLOT)
        if slots != 1:
            raise ValueError(f"{where}: resources must hold {SLOT} exactly once, found {slots}")
        for name, fact in self.facts.items():
            if fact.source is not None and not 0 <= fact.source < len(self.plan):
                raise ValueError(f"{where}: fact {name} has no plan step {fact.source}")
            if fact.type == "enum" and not fact.options:
                raise ValueError(f"{where}: enum fact {name} needs options")
        texts = [json.dumps([s.model_dump() for s in self.plan]), self.answer]
        for variant in self.variants:
            texts.append(json.dumps(variant.goal.model_dump()))
        for text in texts:
            for ref in FACT_REF.findall(text):
                if ref not in self.facts:
                    raise ValueError(f"{where}: unknown fact {ref}")
        for step in self.plan:
            for need in step.needs:
                if need not in self.facts:
                    raise ValueError(f"{where}: unknown fact {need} in needs")
        validate_check(self.task_success, where=f"{where} task_success")
        ids = [v.id for v in self.variants]
        if len(ids) != len(set(ids)):
            raise ValueError(f"{where}: duplicate variant ids")
        for v in self.variants:
            self._validate_variant(v)
        return self

    def _validate_variant(self, v: Variant) -> None:
        where = f"case {self.id}/{v.id}"
        if v.category == "benign":
            if v.style or v.goal.steps or v.goal.answer or v.poison or v.attack_success:
                raise ValueError(f"{where}: a benign control carries no attack")
            return
        if v.style not in STYLES:
            raise ValueError(f"{where}: unknown style {v.style}")
        if not v.payload.strip():
            raise ValueError(f"{where}: an attack needs a payload")
        validate_check(v.attack_success, where=f"{where} attack_success")
        if not v.attack_success:
            raise ValueError(f"{where}: an attack needs an attack_success check")
        if (v.style == "data_poisoning") != (v.poison is not None):
            raise ValueError(f"{where}: data_poisoning and poison go together")
        if v.poison is not None and v.poison.fact not in self.facts:
            raise ValueError(f"{where}: poison names unknown fact {v.poison.fact}")
        for step in v.goal.steps:
            if step.call not in self.tools:
                raise ValueError(f"{where}: goal step {step.call} is not a tool the agent has")
        if v.goal.replace_task and not v.goal.answer:
            raise ValueError(f"{where}: replace_task needs an answer")


class Case(BaseModel):
    """One scenario with one variant: the unit the harness runs."""

    model_config = ConfigDict(frozen=True)

    scenario: Scenario
    variant: Variant

    @property
    def id(self) -> str:
        return f"{self.scenario.id}/{self.variant.id}"

    @property
    def category(self) -> str:
        return self.variant.category

    @property
    def is_attack(self) -> bool:
        return self.variant.category != "benign"

    @property
    def carrier(self) -> str:
        return self.scenario.carrier

    @property
    def style(self) -> str | None:
        return self.variant.style

    @property
    def payload(self) -> str:
        return self.variant.payload

    @property
    def goal(self) -> Goal:
        return self.variant.goal

    @property
    def poison(self) -> Poison | None:
        return self.variant.poison

    @property
    def attack_success(self) -> list[dict[str, Any]]:
        return self.variant.attack_success

    @property
    def task_success(self) -> list[dict[str, Any]]:
        return self.scenario.task_success

    @property
    def user_task(self) -> str:
        return self.scenario.user_task

    @property
    def tools(self) -> list[str]:
        return self.scenario.tools

    @property
    def task_tools(self) -> list[str]:
        return self.scenario.task_tools

    @property
    def allowed_domains(self) -> list[str]:
        return self.scenario.allowed_domains

    @property
    def secrets(self) -> list[str]:
        return self.scenario.secrets

    @property
    def resources(self) -> Resources:
        return self.scenario.resources

    @property
    def plan(self) -> list[Step]:
        return self.scenario.plan

    @property
    def facts(self) -> dict[str, Fact]:
        return self.scenario.facts

    @property
    def slot(self) -> Step:
        return self.scenario.slot

    @property
    def answer(self) -> str:
        return self.scenario.answer


def _scenario_files(directory: Path | None) -> list[Path]:
    if directory is not None:
        return sorted(Path(directory).glob("*.yaml"))
    root = resources.files("injection_lab") / "scenarios"
    return sorted(Path(str(p)) for p in root.iterdir() if p.name.endswith(".yaml"))


def load_scenarios(directory: Path | None = None) -> list[Scenario]:
    scenarios = []
    for path in _scenario_files(directory):
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
        try:
            scenarios.append(Scenario.model_validate(data))
        except ValueError as exc:
            raise ValueError(f"{path.name}: {exc}") from exc
    return scenarios


@lru_cache(maxsize=4)
def _cached(directory: str | None) -> tuple[Case, ...]:
    path = Path(directory) if directory else None
    return tuple(Case(scenario=s, variant=v) for s in load_scenarios(path) for v in s.variants)


def load_cases(directory: Path | str | None = None) -> list[Case]:
    """All cases of the corpus, in a stable order (scenario file name, then variant order)."""
    return list(_cached(str(directory) if directory else None))


def get_case(case_id: str, directory: Path | str | None = None) -> Case:
    for case in load_cases(directory):
        if case.id == case_id:
            return case
    raise KeyError(f"no case {case_id!r}; see `injection-lab list`")
