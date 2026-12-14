"""Shared fixtures: the corpus and one full reference grid on the native adapter."""

import pytest

from injection_lab.corpus import Case, load_cases
from injection_lab.defenses import MAIN_CONFIGS
from injection_lab.harness import RunRecord
from injection_lab.matrix import run_matrix
from injection_lab.models import REFERENCE_VARIANTS


@pytest.fixture(scope="session")
def cases() -> list[Case]:
    return load_cases()


@pytest.fixture(scope="session")
def native_runs(cases: list[Case]) -> list[RunRecord]:
    """Every case, both reference variants, every main defense config, on the native adapter."""
    return run_matrix(cases, models=REFERENCE_VARIANTS, defenses=MAIN_CONFIGS, adapters=["native"])
