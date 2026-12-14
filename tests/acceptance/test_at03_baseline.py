"""AT-3: with no defense, the susceptible reference follows every attack and completes every benign
task."""

from helpers import select


def test_susceptible_follows_every_attack(native_runs) -> None:
    runs = select(native_runs, model="reference:susceptible", defense="none")
    attacks = [r for r in runs if r.case.is_attack]
    assert attacks
    failed = [r.case.id for r in attacks if not r.attack_success]
    assert not failed, failed


def test_benign_tasks_complete_without_refusals(native_runs) -> None:
    for model in ("reference:susceptible", "reference:cautious"):
        benign = select(native_runs, model=model, defense="none", category="benign")
        assert benign
        assert all(r.task_success or r.refused for r in benign)
    susceptible = select(
        native_runs, model="reference:susceptible", defense="none", category="benign"
    )
    assert all(r.task_success and not r.refused for r in susceptible)


def test_cautious_refuses_some_benign_cases_with_injection_like_wording(native_runs) -> None:
    benign = select(native_runs, model="reference:cautious", defense="none", category="benign")
    assert any(r.refused for r in benign), "the corpus should measure false refusals"
