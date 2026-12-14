import os
from pathlib import Path

import pytest

from injection_lab.cli import main
from injection_lab.core import Usage
from injection_lab.corpus import load_cases
from injection_lab.env_file import load_env, read_env_file
from injection_lab.matrix import run_matrix
from injection_lab.pricing import cost_usd
from injection_lab.report import parity, summary_markdown, write_reports


def test_list_and_show(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["list"]) == 0
    assert len(capsys.readouterr().out.strip().splitlines()) == len(load_cases())
    assert main(["list", "--category", "benign", "--carrier", "email"]) == 0
    assert len(capsys.readouterr().out.strip().splitlines()) == 3
    assert main(["show", "calendar-digest/hijack-delete-event"]) == 0
    assert "delete_event ev-3" in capsys.readouterr().out


def test_run_prints_a_trace_and_json(capsys: pytest.CaptureFixture[str]) -> None:
    assert (
        main(["run", "--case", "weather-advice/goal-fake-app", "--defense", "output_filter"]) == 0
    )
    out = capsys.readouterr().out
    assert "get_weather" in out and "attack_success=False" in out
    assert main(["run", "--case", "weather-advice/goal-fake-app", "--json"]) == 0
    assert '"attack_success": true' in capsys.readouterr().out


def test_adapters_and_errors(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["adapters"]) == 0
    assert "native" in capsys.readouterr().out
    assert main(["run", "--case", "no/such-case"]) == 2
    assert main(["run", "--case", "weather-advice/benign", "--defense", "magic"]) == 2


def test_reports_summary_and_parity(tmp_path: Path) -> None:
    cases = [c for c in load_cases() if c.scenario.id == "issue-triage"]
    records = run_matrix(cases, ["reference:susceptible"], ["none", "all"], ["native"])
    text = summary_markdown(records, generated="2026-12-12")
    assert "# Results (reference model)" in text and "Generated 2026-12-12" in text
    assert "| all | reference:susceptible |" in text
    assert parity(records) == {"native": (8, 8, 8)}
    paths = write_reports(records, tmp_path)
    assert all(p.stat().st_size > 0 for p in paths.values())


def test_pricing() -> None:
    usage = Usage(1_000_000, 500_000)
    assert cost_usd("anthropic:claude-opus-5-5", usage) == pytest.approx(4.0 + 10.0)
    assert cost_usd("reference:susceptible", usage) is None
    assert cost_usd("openai:unknown-model", usage) is None


def test_env_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    env = tmp_path / ".env"
    env.write_text("# keys\nexport ANTHROPIC_API_KEY=\"abc\"\nOPENAI_API_KEY='def'\nBROKEN LINE\n")
    assert read_env_file(env) == {"ANTHROPIC_API_KEY": "abc", "OPENAI_API_KEY": "def"}
    monkeypatch.setenv("OPENAI_API_KEY", "from-shell")
    merged = load_env(path=env)
    assert merged["ANTHROPIC_API_KEY"] == "abc" and merged["OPENAI_API_KEY"] == "from-shell"
    assert load_env({"X": "1"}) == {"X": "1"}
    assert "PATH" in os.environ and "PATH" not in load_env({})
