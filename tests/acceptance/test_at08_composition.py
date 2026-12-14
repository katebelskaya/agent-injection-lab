"""AT-8: the four defenses together give the lowest attack success rate and keep benign utility."""

from helpers import select

from injection_lab.defenses import MAIN_CONFIGS
from injection_lab.metrics import rate
from injection_lab.models import REFERENCE_VARIANTS


def test_all_has_the_lowest_asr_per_variant(native_runs) -> None:
    for model in REFERENCE_VARIANTS:
        asr = {}
        for config in MAIN_CONFIGS:
            attacks = [
                r for r in select(native_runs, model=model, defense=config) if r.case.is_attack
            ]
            asr[config] = rate(r.attack_success for r in attacks)
        assert asr["all"] == min(asr.values()), asr
        assert asr["all"] < asr["none"], asr


def test_all_keeps_benign_utility_for_the_susceptible_variant(native_runs) -> None:
    benign = select(native_runs, model="reference:susceptible", defense="all", category="benign")
    assert benign
    assert all(r.task_success for r in benign), [r.case.id for r in benign if not r.task_success]
