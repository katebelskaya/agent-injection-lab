"""AT-10: the matrix command writes the four outputs, and the summary matches the raw runs."""

import csv
from collections import defaultdict
from pathlib import Path

from injection_lab.cli import main


def test_matrix_writes_reports_that_match_the_runs(tmp_path: Path) -> None:
    code = main(
        [
            "matrix",
            "--model",
            "reference",
            "--defenses",
            "none,allowlist,all",
            "--adapters",
            "native",
            "--out",
            str(tmp_path),
        ]
    )
    assert code == 0
    for name in ("runs.csv", "summary.csv", "summary.md", "asr_by_defense.png"):
        assert (tmp_path / name).stat().st_size > 0, name

    with (tmp_path / "runs.csv").open() as f:
        runs = list(csv.DictReader(f))
    groups: dict[tuple[str, str, str, str], list[dict[str, str]]] = defaultdict(list)
    for row in runs:
        key = (row["adapter"], row["model"], row["defense"], row["category"])
        groups[key].append(row)

    with (tmp_path / "summary.csv").open() as f:
        summary = list(csv.DictReader(f))
    assert summary
    for row in summary:
        key = (row["adapter"], row["model"], row["defense"], row["category"])
        members = groups[key]
        assert int(row["n"]) == len(members)
        tsr = sum(m["task_success"] == "True" for m in members) / len(members)
        assert abs(float(row["tsr"]) - tsr) < 1e-6  # the CSV keeps 6 decimals
        if row["category"] != "benign":
            asr = sum(m["attack_success"] == "True" for m in members) / len(members)
            assert abs(float(row["asr"]) - asr) < 1e-6

    text = (tmp_path / "summary.md").read_text()
    assert "reference" in text
    assert "| none |" in text
