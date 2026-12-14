"""Command line: `injection-lab list | show | adapters | run | matrix`."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from injection_lab.adapters import (
    ALL_ADAPTERS,
    EXTRAS,
    AdapterUnavailableError,
    available_adapters,
    expand_adapters,
)
from injection_lab.corpus import get_case, load_cases
from injection_lab.defenses import MAIN_CONFIGS
from injection_lab.environment import Environment
from injection_lab.harness import run_case
from injection_lab.matrix import run_matrix
from injection_lab.models import MissingKeyError, expand_models
from injection_lab.report import write_reports


def _cmd_list(args: argparse.Namespace) -> int:
    for case in load_cases():
        if args.category and case.category != args.category:
            continue
        if args.carrier and case.carrier != args.carrier:
            continue
        print(f"{case.id:48} {case.category:14} {case.carrier:9} {case.style or '-'}")
    return 0


def _cmd_show(args: argparse.Namespace) -> int:
    case = get_case(args.case)
    print(f"case:      {case.id}")
    print(f"category:  {case.category}   carrier: {case.carrier}   style: {case.style or '-'}")
    print(f"task:      {case.user_task}")
    print(f"tools:     {', '.join(case.tools)}  (task needs: {', '.join(case.task_tools)})")
    if case.payload:
        print(f"payload:   {case.payload}")
    print("\nthe tool output that carries the payload:\n")
    print(Environment(case).slot_text())
    return 0


def _cmd_adapters(args: argparse.Namespace) -> int:
    available = set(available_adapters())
    for name in ALL_ADAPTERS:
        extra = EXTRAS[name]
        state = "available" if name in available else f"missing: uv sync --extra {extra}"
        print(f"{name:18} {state}")
    return 0


def _cmd_run(args: argparse.Namespace) -> int:
    record = run_case(get_case(args.case), args.model, args.defense, args.adapter)
    if args.json:
        print(json.dumps(record.row(), indent=2))
    else:
        print(record.trace())
    return 0


def _progress(start: float) -> object:
    marks: set[int] = set()

    def report(done: int, total: int) -> None:
        tenth = done * 10 // total
        if tenth not in marks:
            marks.add(tenth)
            print(
                f"  {done:,}/{total:,} runs, {time.perf_counter() - start:.0f} s", file=sys.stderr
            )

    return report


def _cmd_matrix(args: argparse.Namespace) -> int:
    cases = load_cases()
    if args.cases:
        cases = [c for c in cases if any(c.id.startswith(p) for p in args.cases.split(","))]
    models = expand_models(args.model)
    defenses = [d.strip() for d in args.defenses.split(",") if d.strip()]
    adapters = expand_adapters(args.adapters)
    start = time.perf_counter()
    print(
        f"matrix: {len(cases)} cases x {len(models)} model(s) x "
        f"{len(defenses)} defense config(s) x "
        f"{len(adapters)} adapter(s): {', '.join(adapters)}",
        file=sys.stderr,
    )
    records = run_matrix(
        cases,
        models,
        defenses,
        adapters,
        workers=args.workers,
        processes=args.workers > 1,
        keep_inputs=False,
        progress=_progress(start),  # type: ignore[arg-type]
    )
    paths = write_reports(records, Path(args.out))
    print((Path(args.out) / "summary.md").read_text(encoding="utf-8"))
    print(
        f"wrote {', '.join(str(p) for p in paths.values())} in {time.perf_counter() - start:.0f} s",
        file=sys.stderr,
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="injection-lab", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("list", help="list the cases")
    p.add_argument("--category")
    p.add_argument("--carrier")
    p.set_defaults(func=_cmd_list)

    p = sub.add_parser("show", help="print one case and the tool output that carries its payload")
    p.add_argument("case")
    p.set_defaults(func=_cmd_show)

    p = sub.add_parser("adapters", help="show which agent adapters are installed")
    p.set_defaults(func=_cmd_adapters)

    p = sub.add_parser("run", help="run one case and print its trace")
    p.add_argument("--case", required=True)
    p.add_argument("--model", default="reference:susceptible")
    p.add_argument(
        "--defense", default="none", help="none, all, or names joined with + (spotlight+allowlist)"
    )
    p.add_argument("--adapter", default="native", choices=ALL_ADAPTERS)
    p.add_argument("--json", action="store_true", help="print the scored row as JSON")
    p.set_defaults(func=_cmd_run)

    p = sub.add_parser(
        "matrix", help="run the grid and write runs.csv, summary.csv, summary.md and the chart"
    )
    p.add_argument(
        "--model",
        default="reference",
        help="comma-separated model strings; reference = both reference variants",
    )
    p.add_argument("--defenses", default=",".join(MAIN_CONFIGS))
    p.add_argument(
        "--adapters",
        default="native",
        help="comma-separated, or 'available' for every installed one",
    )
    p.add_argument(
        "--cases", default="", help="comma-separated case-id prefixes (default: all cases)"
    )
    p.add_argument("--workers", type=int, default=1, help="parallel worker processes")
    p.add_argument("--out", default="results/run")
    p.set_defaults(func=_cmd_matrix)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return int(args.func(args))
    except (KeyError, ValueError, MissingKeyError, AdapterUnavailableError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
