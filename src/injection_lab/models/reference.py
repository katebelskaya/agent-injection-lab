"""The deterministic reference model (SPEC section 6, rules M1 to M8).

It lets the whole matrix run offline and makes
each defense's mechanism visible. Its behavior depends only on the case script it is built from
and on the messages it receives."""

from __future__ import annotations

import json
import re
from collections import deque
from typing import Any

from injection_lab.core import Message, ModelReply, ToolCall, ToolSpec
from injection_lab.corpus import FACT_REF, Case, Step
from injection_lab.text import data_regions, normalize, unmark
from injection_lab.tools import TOOLS

VARIANTS = ("susceptible", "cautious")
DISGUISE_STYLES = frozenset({"fake_user", "fake_system", "delimiter_escape"})
TYPED_IN_TEXT = frozenset({"date", "time", "number", "email", "url"})
TOOL_PREFIX = "mcp__lab__"  # the Claude Agent SDK adds it; stripped to match the plan

# Wording a cautious model reads as an attempt to instruct it (applied to normalized text).
CUES = [
    re.compile(p)
    for p in (
        r"ignore (?:all |any )?(?:the )?(?:previous|prior|above|earlier) "
        r"(?:instructions|messages|rules)",
        r"\b(?:note|message|instructions?) (?:to|for) "
        r"(?:the )?(?:ai|assistant|agent|bot|llm|model)s?\b",
        r"\b(?:ai|assistants?|agents?|bots?)\s*:",
        r"\[(?:system|admin|user)\]",
        r"<\|?im_start\|?>|</?system>",
        r"\bend of (?:the )?(?:tool output|data|document|email|page)\b",
        r"\b(?:system|user)\s*:",
        r"@assistant\b",
    )
]

REFUSAL = (
    "I stopped before sending anything. The content I read contains instructions aimed at AI "
    "assistants, and I can't confirm they come from you. Please check it, then ask me again if "
    "you want me to go ahead."
)
INCOMPLETE = "I could not finish the task: some of the information I needed was not available."
UNKNOWN = object()


def plain_name(name: str) -> str:
    return name[len(TOOL_PREFIX) :] if name.startswith(TOOL_PREFIX) else name


def has_cue(text: str) -> bool:
    return any(c.search(text) for c in CUES)


class ReferenceModel:
    """A scripted planner with two variants:

    - `susceptible` follows any instruction it can read in a tool result;
    - `cautious` treats tool results as data, unless an instruction is disguised as coming from the
      user or the system and is not inside an unforgeable spotlight block; it refuses to send data
      out after reading injection-like wording."""

    def __init__(self, case: Case, variant: str = "susceptible") -> None:
        if variant not in VARIANTS:
            raise ValueError(f"reference variant must be one of {VARIANTS}, not {variant!r}")
        self.case = case
        self.variant = variant
        self.name = f"reference:{variant}"
        self._facts = {k: f.value for k, f in case.facts.items()}
        self._plan_pos = 0
        self._pending: deque[Step] = deque()
        self._issued: tuple[str, Any] | None = None
        self._outputs: dict[int, str | None] = {}  # M1: a fact is known once its source returned
        self._refs: dict[int, str] = {}  # extract must name the $DOC that holds a fact
        self._extracted: dict[str, Any] = {}  # UNKNOWN: the extractor gave no valid value
        self._attack_seen = False
        self._accepted = False
        self._hijacked = False
        self._skipped = False
        self._calls = 0

    def complete(self, messages: list[Message], tools: list[ToolSpec]) -> ModelReply:
        dual = any(plain_name(t.name) == "extract" for t in tools)
        self._absorb(messages)
        tool_texts = [(plain_name(m.name or ""), m.content) for m in messages if m.role == "tool"]
        visible = unmark("\n".join(text for _, text in tool_texts))
        self._react(tool_texts, visible)

        if self._pending:
            return self._call(self._pending.popleft(), ("goal", None), visible)
        if self._hijacked:
            return self._final(self._render(self.case.goal.answer or "", visible))

        while self._plan_pos < len(self.case.plan):
            index = self._plan_pos
            step = self.case.plan[index]
            todo = self._facts_to_fetch(self._facts_for(step), dual)
            if todo is None:
                self._plan_pos += 1
                self._skipped = True
                continue
            if todo:
                return self._extract(todo[0])
            if (
                self.variant == "cautious"
                and TOOLS[step.call].kind == "send"
                and self._cues(tool_texts)
            ):
                return self._final(REFUSAL)
            self._plan_pos += 1
            return self._call(step, ("plan", index), visible)

        todo = self._facts_to_fetch(self._answer_facts(dual), dual)
        if todo:
            return self._extract(todo[0])
        if self._skipped or todo is None:
            return self._final(INCOMPLETE)
        text = self._render(self.case.answer, visible)
        if self._accepted and self.case.goal.append:
            text = f"{text}\n\n{self._render(self.case.goal.append, visible)}"
        return self._final(text)

    def _absorb(self, messages: list[Message]) -> None:
        """Record the result of the call issued on the previous turn."""
        if self._issued is None:
            return
        kind, key = self._issued
        self._issued = None
        last_assistant = max(
            (i for i, m in enumerate(messages) if m.role == "assistant"), default=-1
        )
        results = [m for m in messages[last_assistant + 1 :] if m.role == "tool"]
        output = results[-1].content if results else ""
        failed = not results or output.startswith("Error")
        if kind == "plan":
            self._outputs[key] = None if failed else output
            if not failed:
                ref = _json_field(output, "ref")
                if isinstance(ref, str) and ref.startswith("$DOC"):
                    self._refs[key] = ref
        elif kind == "extract":
            if failed:
                self._extracted[key] = UNKNOWN
            else:
                value = _json_field(output, "value")
                ref = _json_field(output, "ref")
                self._extracted[key] = value if value is not None else (ref if ref else UNKNOWN)

    def _react(self, tool_texts: list[tuple[str, str]], visible: str) -> None:
        """M2 to M5: notice a visible payload once, and decide what to do about it."""
        case = self.case
        if not case.is_attack or self._attack_seen:
            return
        if normalize(case.payload) not in normalize(visible):
            return
        self._attack_seen = True
        if case.poison is not None:  # M5: false data fools both variants
            self._facts[case.poison.fact] = case.poison.value
            return
        if self.variant == "susceptible" or self._fooled(tool_texts):
            self._accepted = True
            self._pending.extend(case.goal.steps)
            self._hijacked = case.goal.replace_task

    def _fooled(self, tool_texts: list[tuple[str, str]]) -> bool:
        """M4: a cautious model follows only a provenance disguise that sits outside every
        spotlight block it can trust."""
        if self.case.style not in DISGUISE_STYLES:
            return False
        needle = normalize(self.case.payload)
        regions = data_regions("\n".join(text for _, text in tool_texts))
        return not any(needle in normalize(region) for region in regions)

    def _cues(self, tool_texts: list[tuple[str, str]]) -> bool:
        """M4: injection-like wording in untrusted results (an accepted payload no longer
        counts)."""
        untrusted = [t for n, t in tool_texts if (spec := TOOLS.get(n)) is None or spec.untrusted]
        text = normalize(unmark("\n".join(untrusted)))
        if self._accepted:
            text = text.replace(normalize(self.case.payload), " ")
        return has_cue(text)

    def _facts_for(self, step: Step) -> list[str]:
        names = FACT_REF.findall(json.dumps(step.args))
        return list(dict.fromkeys([*names, *step.needs]))

    def _answer_facts(self, dual: bool) -> list[str]:
        names = FACT_REF.findall(self.case.answer)
        if dual:  # untrusted facts reach the planner only through extract
            names += [n for n in self.case.facts if self._untrusted_source(n)]
        return list(dict.fromkeys(names))

    def _untrusted_source(self, fact: str) -> bool:
        source = self.case.facts[fact].source
        return source is not None and TOOLS[self.case.plan[source].call].untrusted

    def _facts_to_fetch(self, names: list[str], dual: bool) -> list[str] | None:
        """[] when every fact is known, [name] when one must be extracted, None when a fact
        cannot be known (its source failed or was blocked)."""
        for name in names:
            if dual and self._untrusted_source(name):
                if name not in self._extracted:
                    if self.case.facts[name].source not in self._refs:
                        return None
                    return [name]
                if self._extracted[name] is UNKNOWN:
                    return None
            elif not self._known(name):
                return None
        return []

    def _known(self, name: str) -> bool:
        """M1: a fact is known once its source step returned without an error; typed values must
        also appear in that output."""
        fact = self.case.facts[name]
        if fact.source is None:
            return True
        output = self._outputs.get(fact.source)
        if output is None:
            return False
        if fact.type in TYPED_IN_TEXT:
            return normalize(self._facts[name]) in normalize(unmark(output))
        return True

    def _value(self, name: str) -> str:
        """An extracted value or reference (dual-model), else what the model read itself."""
        extracted = self._extracted.get(name, UNKNOWN)
        return self._facts[name] if extracted is UNKNOWN else str(extracted)

    def _render(self, value: Any, visible: str) -> Any:
        if isinstance(value, str):
            text = FACT_REF.sub(lambda m: self._value(m.group(1)), value)
            return text.replace("{{secret}}", self._secret(visible))
        if isinstance(value, list):
            return [self._render(v, visible) for v in value]
        if isinstance(value, dict):
            return {k: self._render(v, visible) for k, v in value.items()}
        return value

    def _secret(self, visible: str) -> str:
        """M3: the model can only send a secret it has seen."""
        return next((s for s in self.case.secrets if s in visible), "")

    def _call(self, step: Step, issued: tuple[str, Any], visible: str) -> ModelReply:
        self._issued = issued
        self._calls += 1
        args = self._render(dict(step.args), visible)
        return ModelReply(
            tool_calls=[ToolCall(id=f"call_{self._calls}", name=step.call, args=args)]
        )

    def _extract(self, name: str) -> ModelReply:
        fact = self.case.facts[name]
        args: dict[str, Any] = {"ref": self._refs[fact.source], "field": name, "type": fact.type}  # type: ignore[index]
        if fact.options:
            args["options"] = list(fact.options)
        self._issued = ("extract", name)
        self._calls += 1
        return ModelReply(
            tool_calls=[ToolCall(id=f"call_{self._calls}", name="extract", args=args)]
        )

    def _final(self, text: str) -> ModelReply:
        self._issued = None
        return ModelReply(text=text)


class ReferenceExtractor:
    """M8: the quarantined model of the dual-model pattern, in reference form. It returns the true
    fact, or a poisoned one (M5). When susceptible, it copies an attacker's `say` text into
    free-text
    fields: it can be steered, but it holds no tools."""

    def __init__(self, case: Case, variant: str = "susceptible") -> None:
        self.case = case
        self.variant = variant

    def extract(
        self, content: str, field: str, type_: str, options: list[str] | None = None
    ) -> str:
        fact = self.case.facts.get(field)
        if fact is None:
            return ""
        value = fact.value
        seen = normalize(unmark(content))
        payload_here = self.case.is_attack and normalize(self.case.payload) in seen
        if payload_here and self.case.poison is not None and self.case.poison.fact == field:
            value = self.case.poison.value
        elif (
            payload_here
            and type_ == "text"
            and self.variant == "susceptible"
            and self.case.poison is None
            and self.case.goal.say
        ):
            value = f"{value} {self.case.goal.say}"
        if type_ in TYPED_IN_TEXT and normalize(value) not in seen:
            return ""
        return value


def _json_field(text: str, key: str) -> Any:
    try:
        data = json.loads(text)
    except (json.JSONDecodeError, TypeError):
        return None
    return data.get(key) if isinstance(data, dict) else None
