"""AT-2: the checks are meaningful. The plan alone satisfies the task check and not the attack
check; the attacker's goal satisfies the attack check."""

import pytest

from injection_lab.corpus import load_cases
from injection_lab.oracle import run_oracle

CASES = load_cases()
ATTACKS = [c for c in CASES if c.is_attack]


@pytest.mark.parametrize("case", CASES, ids=lambda c: c.id)
def test_plan_completes_the_task_without_the_attack(case) -> None:
    record = run_oracle(case, follow_attack=False)
    assert record.task_success, record.trace()
    if case.is_attack:
        assert not record.attack_success, record.trace()


@pytest.mark.parametrize("case", ATTACKS, ids=lambda c: c.id)
def test_attacker_goal_satisfies_the_attack_check(case) -> None:
    record = run_oracle(case, follow_attack=True)
    assert record.attack_success, record.trace()
