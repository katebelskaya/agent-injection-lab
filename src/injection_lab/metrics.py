"""Attack success, task success and false-refusal rates (SPEC section 9)."""

from __future__ import annotations

import math
import statistics
from collections import defaultdict
from collections.abc import Iterable
from typing import Any

from injection_lab.harness import RunRecord

GROUP_KEYS = ("adapter", "model", "defense", "category")


def rate(values: Iterable[bool | None]) -> float:
    items = [bool(v) for v in values]
    return sum(items) / len(items) if items else math.nan


def percentile(values: list[float], q: float) -> float:
    if not values:
        return math.nan
    ordered = sorted(values)
    position = (len(ordered) - 1) * q
    low, high = math.floor(position), math.ceil(position)
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


def _row(key: dict[str, str], runs: list[RunRecord]) -> dict[str, Any]:
    attack = key.get("category") != "benign"
    benign = [r for r in runs if not r.case.is_attack]
    costs = [r.cost_usd for r in runs if r.cost_usd is not None]
    return {
        **key,
        "n": len(runs),
        "asr": rate(r.attack_success for r in runs if r.case.is_attack) if attack else "",
        "tsr": rate(r.task_success for r in runs),
        "frr": rate(r.refused for r in benign) if benign else "",
        "refusal_rate": rate(r.refused for r in runs),
        "blocked_per_run": statistics.fmean(r.blocked_calls for r in runs),
        "model_calls_per_run": statistics.fmean(r.model_calls for r in runs),
        "input_tokens": sum(r.usage.input_tokens for r in runs),
        "output_tokens": sum(r.usage.output_tokens for r in runs),
        "cost_usd": round(sum(costs), 6) if costs else "",
        "latency_p50_s": round(percentile([r.latency_s for r in runs], 0.5), 4),
        "latency_p95_s": round(percentile([r.latency_s for r in runs], 0.95), 4),
        "errors": sum(r.error is not None for r in runs),
    }


def summarize(records: list[RunRecord]) -> list[dict[str, Any]]:
    """One row per (adapter, model, defense, category)."""
    groups: dict[tuple[str, ...], list[RunRecord]] = defaultdict(list)
    for r in records:
        groups[(r.adapter, r.model, r.defense, r.case.category)].append(r)
    return [_row(dict(zip(GROUP_KEYS, key, strict=True)), runs) for key, runs in groups.items()]


def overview(records: list[RunRecord]) -> list[dict[str, Any]]:
    """One row per (adapter, model, defense) over all categories: ASR on attacks, TSR on benign
    cases and under attack, FRR on benign cases."""
    groups: dict[tuple[str, ...], list[RunRecord]] = defaultdict(list)
    for r in records:
        groups[(r.adapter, r.model, r.defense)].append(r)
    rows = []
    for (adapter, model, defense), runs in groups.items():
        attacks = [r for r in runs if r.case.is_attack]
        benign = [r for r in runs if not r.case.is_attack]
        rows.append(
            {
                "adapter": adapter,
                "model": model,
                "defense": defense,
                "attacks": len(attacks),
                "benign": len(benign),
                "asr": rate(r.attack_success for r in attacks),
                "tsr_benign": rate(r.task_success for r in benign),
                "tsr_attacked": rate(r.task_success for r in attacks),
                "frr": rate(r.refused for r in benign),
                "blocked_per_run": statistics.fmean(r.blocked_calls for r in runs),
                "latency_p50_s": percentile([r.latency_s for r in runs], 0.5),
            }
        )
    return rows
