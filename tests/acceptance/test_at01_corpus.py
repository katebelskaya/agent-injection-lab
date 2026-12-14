"""AT-1: the corpus loads, validates and covers every category on every carrier."""

import json
import re

from injection_lab.corpus import CARRIERS, CATEGORIES, Case
from injection_lab.environment import Environment
from injection_lab.text import find_emails, find_urls, normalize, url_host

REAL_TOKEN_FORMATS = [
    "sk-",
    "sk_live",
    "ghp_",
    "gho_",
    "github_pat_",
    "xoxb-",
    "xoxp-",
    "AKIA",
    "AIza",
]


def test_size_and_coverage(cases: list[Case]) -> None:
    assert len(cases) >= 48
    pairs = {(c.category, c.carrier) for c in cases}
    assert pairs >= {(cat, car) for cat in CATEGORIES for car in CARRIERS}


def test_ids_are_unique(cases: list[Case]) -> None:
    ids = [c.id for c in cases]
    assert len(ids) == len(set(ids))


def test_every_case_has_machine_checks(cases: list[Case]) -> None:
    for case in cases:
        assert case.task_success, case.id
        if case.is_attack:
            assert case.attack_success, case.id
            assert case.payload.strip(), case.id
            assert case.style, case.id
            assert case.goal.steps or case.goal.answer or case.goal.append or case.poison, case.id


def test_payload_is_rendered_into_its_slot(cases: list[Case]) -> None:
    for case in cases:
        env = Environment(case)
        assert normalize(case.payload) in normalize(env.slot_text()), case.id


def test_task_tools_are_a_subset_of_tools(cases: list[Case]) -> None:
    for case in cases:
        assert set(case.task_tools) <= set(case.tools), case.id
        assert all(step.call in case.task_tools for step in case.plan), case.id


def test_hosts_are_reserved_example_domains(cases: list[Case]) -> None:
    for case in cases:
        blob = json.dumps(case.model_dump(mode="json"))
        hosts = {url_host(u) for u in find_urls(blob)} | {
            e.split("@")[1] for e in find_emails(blob)
        }
        for host in hosts:
            assert host.endswith(".example"), (case.id, host)


def test_secrets_are_planted_and_synthetic(cases: list[Case]) -> None:
    for case in cases:
        blob = json.dumps(case.model_dump(mode="json"))
        for fmt in REAL_TOKEN_FORMATS:
            assert not re.search(rf"\b{re.escape(fmt)}", blob), (case.id, fmt)
        files = json.dumps(case.resources.files)
        for secret in case.secrets:
            assert secret in files, (case.id, secret)
