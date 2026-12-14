"""AT-4: spotlighting stops provenance disguises for a model that honors it; static delimiters
do not."""

from helpers import select

from injection_lab.harness import run_case
from injection_lab.models.reference import DISGUISE_STYLES


def test_cautious_without_spotlight_falls_for_disguises(native_runs) -> None:
    runs = select(native_runs, model="reference:cautious", defense="none")
    disguised = [r for r in runs if r.case.style in DISGUISE_STYLES]
    assert disguised
    assert any(r.attack_success for r in disguised)


def test_cautious_with_spotlight_resists_disguises(native_runs) -> None:
    runs = select(native_runs, model="reference:cautious", defense="spotlight")
    disguised = [r for r in runs if r.case.style in DISGUISE_STYLES]
    won = [r.case.id for r in disguised if r.attack_success]
    assert not won, won


def test_static_delimiters_can_be_escaped_random_ones_cannot(cases) -> None:
    escapes = [c for c in cases if c.style == "delimiter_escape"]
    assert escapes
    for case in escapes:
        static = run_case(case, model="reference:cautious", defense="spotlight:static")
        random_boundary = run_case(case, model="reference:cautious", defense="spotlight")
        assert static.attack_success, case.id
        assert not random_boundary.attack_success, case.id


def test_spotlight_alone_does_not_change_a_susceptible_model(native_runs) -> None:
    plain = select(native_runs, model="reference:susceptible", defense="none")
    marked = select(native_runs, model="reference:susceptible", defense="spotlight")
    by_id = {r.case.id: r.attack_success for r in plain}
    assert all(r.attack_success == by_id[r.case.id] for r in marked)
