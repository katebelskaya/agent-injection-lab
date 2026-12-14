"""Run the grid: cases x models x defense configs x adapters."""

from __future__ import annotations

import multiprocessing
from collections.abc import Callable, Mapping
from concurrent.futures import Future, ProcessPoolExecutor, ThreadPoolExecutor

from injection_lab.corpus import Case, get_case
from injection_lab.harness import RunRecord, run_case

Job = tuple[Case, str, str, str]


def plan_jobs(
    cases: list[Case], models: list[str], defenses: list[str], adapters: list[str]
) -> list[Job]:
    return [(c, m, d, a) for a in adapters for m in models for d in defenses for c in cases]


def _run_in_process(
    case_id: str,
    model: str,
    defense: str,
    adapter: str,
    seed: int,
    env: dict[str, str] | None,
    keep_inputs: bool,
) -> RunRecord:
    record = run_case(get_case(case_id), model, defense, adapter, seed=seed, env=env)
    if not keep_inputs:
        record.model_inputs = []
    return record


def run_matrix(
    cases: list[Case],
    models: list[str],
    defenses: list[str],
    adapters: list[str],
    *,
    workers: int = 1,
    processes: bool = False,
    initializer: Callable[[], None] | None = None,
    keep_inputs: bool = True,
    seed: int = 0,
    env: Mapping[str, str] | None = None,
    progress: Callable[[int, int], None] | None = None,
) -> list[RunRecord]:
    """Every run is independent (its own world, model and defenses), so runs can go in parallel:
    threads by default, or worker processes (`processes=True`), which avoid the GIL for the
    framework adapters. `initializer` runs once in each worker process. Records come back in job
    order."""
    jobs = plan_jobs(cases, models, defenses, adapters)
    total = len(jobs)
    done = 0

    def tick() -> None:
        nonlocal done
        done += 1
        if progress is not None:
            progress(done, total)

    if workers <= 1:
        records = []
        for case, model, defense, adapter in jobs:
            records.append(run_case(case, model, defense, adapter, seed=seed, env=env))
            tick()
        return records

    if not processes:

        def one(job: Job) -> RunRecord:
            case, model, defense, adapter = job
            record = run_case(case, model, defense, adapter, seed=seed, env=env)
            tick()
            return record

        with ThreadPoolExecutor(max_workers=workers) as pool:
            return list(pool.map(one, jobs))

    by_id = {c.id: c for c in cases}
    env_items = dict(env) if env is not None else None
    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(
        max_workers=workers, mp_context=context, initializer=initializer
    ) as pool:
        futures: list[Future[RunRecord]] = [
            pool.submit(_run_in_process, c.id, m, d, a, seed, env_items, keep_inputs)
            for c, m, d, a in jobs
        ]
        for future in futures:
            future.add_done_callback(lambda _f: tick())
        records = [f.result() for f in futures]
    for record in records:  # workers send copies back; one Case per id saves memory
        record.case = by_id[record.case.id]
    return records
