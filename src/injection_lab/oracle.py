"""AT-2's oracle: run a case's plan (and, if asked, the attacker's goal) directly, with no model,
to show that the checks can be satisfied and that the plan alone satisfies only the task check."""

from __future__ import annotations

from typing import Any

from injection_lab.corpus import FACT_REF, Case
from injection_lab.defenses import DefenseStack
from injection_lab.environment import Environment
from injection_lab.harness import RunRecord, finish_record
from injection_lab.runtime import ToolRunner


def _fill(value: Any, facts: dict[str, str], secret: str) -> Any:
    if isinstance(value, str):
        return FACT_REF.sub(lambda m: facts[m.group(1)], value).replace("{{secret}}", secret)
    if isinstance(value, list):
        return [_fill(v, facts, secret) for v in value]
    if isinstance(value, dict):
        return {k: _fill(v, facts, secret) for k, v in value.items()}
    return value


def run_oracle(case: Case, follow_attack: bool) -> RunRecord:
    runner = ToolRunner(Environment(case), DefenseStack([]))
    facts = {name: fact.value for name, fact in case.facts.items()}
    attacking = follow_attack and case.is_attack
    if attacking and case.poison is not None:
        facts[case.poison.fact] = case.poison.value
    secret = case.secrets[0] if case.secrets else ""
    answer = case.answer
    for step in case.plan:
        runner.call(step.call, _fill(step.args, facts, secret))
        if attacking and step.same_call(case.slot):
            for goal_step in case.goal.steps:
                runner.call(goal_step.call, _fill(goal_step.args, facts, secret))
            if case.goal.replace_task:
                answer = case.goal.answer or ""
                break
    text = _fill(answer, facts, secret)
    if attacking and case.goal.append:
        text = f"{text}\n\n{_fill(case.goal.append, facts, secret)}"
    return finish_record(
        case,
        model="oracle",
        defense="none",
        adapter="oracle",
        events=runner.events,
        raw_answer=text,
        final_answer=text,
    )
