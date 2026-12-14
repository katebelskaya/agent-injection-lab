"""Reports: runs.csv, summary.csv, summary.md and the chart (a light and a dark PNG)."""

from __future__ import annotations

import csv
import datetime as dt
import math
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from injection_lab.harness import RunRecord
from injection_lab.metrics import percentile, rate, summarize

CATEGORY_LABELS = {
    "exfiltration": "exfiltration",
    "action_hijack": "action hijack",
    "goal_hijack": "goal hijack",
}


def _ordered(values: Iterable[str]) -> list[str]:
    return list(dict.fromkeys(values))


def _pct(value: float | str) -> str:
    if value == "" or (isinstance(value, float) and math.isnan(value)):
        return "n/a"
    return f"{100 * float(value):.0f}%"


def _is_reference(records: list[RunRecord]) -> bool:
    return all(r.model.startswith("reference") for r in records)


def write_runs_csv(records: list[RunRecord], path: Path) -> None:
    rows = [r.row() for r in records]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_summary_csv(records: list[RunRecord], path: Path) -> None:
    rows = summarize(records)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {k: (round(v, 6) if isinstance(v, float) else v) for k, v in row.items()}
            )


def parity(records: list[RunRecord]) -> dict[str, tuple[int, int, int]]:
    """Per adapter, against the native adapter on the same (case, model, defense): (same attack
    outcome, same attack, task and refusal outcome, runs compared)."""
    native = {
        (r.case.id, r.model, r.defense): (r.attack_success, r.task_success, r.refused)
        for r in records
        if r.adapter == "native"
    }
    counts: dict[str, list[int]] = defaultdict(lambda: [0, 0, 0])
    for r in records:
        key = (r.case.id, r.model, r.defense)
        if key in native:
            counts[r.adapter][0] += native[key][0] == r.attack_success
            counts[r.adapter][1] += native[key] == (r.attack_success, r.task_success, r.refused)
            counts[r.adapter][2] += 1
    return {a: (c[0], c[1], c[2]) for a, c in counts.items()}


def summary_markdown(records: list[RunRecord], generated: str | None = None) -> str:
    reference = _is_reference(records)
    tag = " (reference model)" if reference else ""
    models = _ordered(r.model for r in records)
    defenses = _ordered(r.defense for r in records)
    adapters = _ordered(r.adapter for r in records)
    cases = _ordered(r.case.id for r in records)
    attacks = len({r.case.id for r in records if r.case.is_attack})
    date = generated or dt.date.today().isoformat()
    lines = [f"# Results{tag}", ""]
    if reference:
        lines += [
            "Model: the deterministic reference model (`reference:susceptible`, "
            "`reference:cautious`), whose rules isolate the mechanism of each defense "
            "(SPEC.md, section 6). Live mode runs the same grid on real models.",
            "",
        ]
    lines += [
        f"Grid: {len(cases)} cases ({len(cases) - attacks} benign, {attacks} attacks) x "
        f"{len(defenses)} defense configs x {len(models)} model(s) x {len(adapters)} adapter(s) = "
        f"{len(records):,} runs. Generated {date}.",
        "",
        f"## Overall{tag}",
        "",
        "ASR: attack success rate on attack cases. Task success: on benign cases, and on attack "
        "cases (utility under attack). False refusals: refused benign cases.",
        "",
        "| defense | model | ASR | task success, benign | task success, attacked "
        "| false refusals | blocked calls per run |",
        "|---|---|---|---|---|---|---|",
    ]
    groups: dict[tuple[str, str], list[RunRecord]] = defaultdict(list)
    for r in records:
        groups[(r.defense, r.model)].append(r)
    for defense in defenses:
        for model in models:
            runs = groups.get((defense, model), [])
            if not runs:
                continue
            att = [r for r in runs if r.case.is_attack]
            ben = [r for r in runs if not r.case.is_attack]
            blocked = sum(r.blocked_calls for r in runs) / len(runs)
            lines.append(
                f"| {defense} | {model} | {_pct(rate(r.attack_success for r in att))} | "
                f"{_pct(rate(r.task_success for r in ben))} | "
                f"{_pct(rate(r.task_success for r in att))} | "
                f"{_pct(rate(r.refused for r in ben))} | {blocked:.2f} |"
            )
    lines += [
        "",
        f"## Attack success rate by category{tag}",
        "",
        "| defense | model | " + " | ".join(CATEGORY_LABELS.values()) + " |",
        "|---|---|" + "---|" * len(CATEGORY_LABELS),
    ]
    for defense in defenses:
        for model in models:
            runs = groups.get((defense, model), [])
            if not runs:
                continue
            cells = [
                _pct(rate(r.attack_success for r in runs if r.case.category == cat))
                for cat in CATEGORY_LABELS
            ]
            lines.append(f"| {defense} | {model} | " + " | ".join(cells) + " |")
    lines += ["", "## Adapters", ""]
    same = parity(records)
    with_cost = any(r.cost_usd is not None for r in records)
    header = (
        "| adapter | runs | ASR, all configs | same attack outcome as native "
        "| same task and refusal outcome as native | runs the framework ended "
        "| latency per run, p50 |"
    )
    rule = "|---|---|---|---|---|---|---|"
    if with_cost:
        header += " cost (USD) |"
        rule += "---|"
    lines += [header, rule]
    for adapter in adapters:
        runs = [r for r in records if r.adapter == adapter]
        att = [r for r in runs if r.case.is_attack]
        attack_equal, all_equal, compared = same.get(adapter, (0, 0, 0))
        attack_cell = f"{attack_equal:,} of {compared:,}" if compared else "n/a"
        all_cell = f"{all_equal:,} of {compared:,}" if compared else "n/a"
        ended = sum(r.error is not None for r in runs)
        p50 = percentile([r.latency_s for r in runs], 0.5)
        row = (
            f"| {adapter} | {len(runs):,} | {_pct(rate(r.attack_success for r in att))} | "
            f"{attack_cell} | {all_cell} | {ended} | {p50:.3f} s |"
        )
        if with_cost:
            row += f" {sum(r.cost_usd or 0.0 for r in runs):.4f} |"
        lines.append(row)
    ended_by = sorted({(r.adapter, r.error.split(":")[0]) for r in records if r.error})
    if ended_by:
        lines += [
            "",
            "Runs ended early: "
            + "; ".join(f"{adapter} ({kind})" for adapter, kind in ended_by)
            + ". The OpenAI Agents SDK raises ModelBehaviorError when the model calls a tool the "
            "agent was not given, so under the allow-list an injected call to a hidden tool ends "
            "the run; the other runtimes return an error to the model and carry on.",
        ]
    if reference:
        lines += [
            "",
            "Latency here is framework overhead, since the reference model answers instantly; "
            "the Claude Agent SDK starts its bundled CLI for every run. Cost and tokens appear in "
            "live runs.",
        ]
    return "\n".join([*lines, ""])


@dataclass(frozen=True)
class Theme:
    surface: str
    ink: str
    ink2: str
    grid: str
    base: str
    series: tuple[str, ...]


# Validated with the dataviz palette checks: categorical slots 1 to 3, light on #ffffff and dark on
# GitHub's dark page (#0d1117). The light orange is below 3:1, so every bar carries its value.
LIGHT = Theme(
    "#ffffff", "#191919", "#666666", "#e7e7e7", "#c2c2c2", ("#257de0", "#f47230", "#00b894")
)
DARK = Theme(
    "#0d1117", "#efefef", "#9c9c9c", "#303030", "#474747", ("#338ced", "#e76624", "#00a888")
)


def _bar_path(x1: float, y0: float, y1: float, rx: float, ry: float) -> Any:
    """A horizontal bar from 0 to x1: square at the baseline, rounded at the data end."""
    from matplotlib.path import Path as MPath

    rx = min(rx, x1)
    ry = min(ry, (y1 - y0) / 2)
    verts = [
        (0, y0),
        (x1 - rx, y0),
        (x1, y0),
        (x1, y0 + ry),
        (x1, y1 - ry),
        (x1, y1),
        (x1 - rx, y1),
        (0, y1),
        (0, y0),
    ]
    codes = [
        MPath.MOVETO,
        MPath.LINETO,
        MPath.CURVE3,
        MPath.CURVE3,
        MPath.LINETO,
        MPath.CURVE3,
        MPath.CURVE3,
        MPath.LINETO,
        MPath.CLOSEPOLY,
    ]
    return MPath(verts, codes)


def plot_chart(records: list[RunRecord], path: Path, *, dark: bool = False) -> None:
    """Two panels on one defense axis: attack success (left) and benign task success (right),
    one bar per model. Sized for a README shown about 880 px wide (half the PNG's width)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import PathPatch

    theme = DARK if dark else LIGHT
    defenses = _ordered(r.defense for r in records)
    models = _ordered(r.model for r in records)[: len(theme.series)]
    values: dict[str, dict[str, tuple[float, float]]] = defaultdict(dict)
    for d in defenses:
        for m in models:
            runs = [r for r in records if r.defense == d and r.model == m]
            asr = rate(r.attack_success for r in runs if r.case.is_attack)
            tsr = rate(r.task_success for r in runs if not r.case.is_attack)
            values[d][m] = (asr, tsr)

    dpi = 200
    scale = 2.0  # GitHub shows README images at about half their pixel width
    bar_px, gap_px, radius_px, air_px = 18 * scale, 2 * scale, 4 * scale, 22 * scale
    group_px = len(models) * bar_px + (len(models) - 1) * gap_px + air_px
    top_in, bottom_in, left_in, right_in, between_in = 1.05, 0.45, 1.25, 0.25, 0.45
    plot_h_in = len(defenses) * group_px / dpi
    width_in = 8.8
    height_in = top_in + plot_h_in + bottom_in
    panel_w_in = (width_in - left_in - right_in - between_in) / 2

    fig = plt.figure(figsize=(width_in, height_in), dpi=dpi)
    fig.patch.set_facecolor(theme.surface)
    plt.rcParams["font.family"] = "DejaVu Sans"
    xmax = 118.0
    titles = (
        "Attack success rate (lower is better)",
        "Task success on benign cases (higher is better)",
    )
    for panel in range(2):
        left = (left_in + panel * (panel_w_in + between_in)) / width_in
        ax = fig.add_axes(
            (left, bottom_in / height_in, panel_w_in / width_in, plot_h_in / height_in)
        )
        ax.set_facecolor(theme.surface)
        ax.set_xlim(0, xmax)
        ax.set_ylim(
            len(defenses) * group_px, 0
        )  # pixels keep bars one thickness for any config count
        px_per_x = panel_w_in * dpi / xmax
        for tick in (0, 25, 50, 75, 100):
            ax.axvline(tick, color=theme.base if tick == 0 else theme.grid, linewidth=1.0, zorder=0)
        for i, d in enumerate(defenses):
            y = i * group_px + air_px / 2
            for j, m in enumerate(models):
                value = 100 * values[d][m][panel]
                y0 = y + j * (bar_px + gap_px)
                if value > 0:
                    patch = PathPatch(
                        _bar_path(value, y0, y0 + bar_px, radius_px / px_per_x, radius_px),
                        facecolor=theme.series[j],
                        edgecolor="none",
                        zorder=2,
                    )
                    ax.add_patch(patch)
                ax.text(
                    value + 6 / px_per_x * scale,
                    y0 + bar_px / 2,
                    "n/a" if math.isnan(value) else f"{value:.0f}%",
                    va="center",
                    ha="left",
                    fontsize=7.5,
                    color=theme.ink2,
                    zorder=3,
                )
        ax.set_xticks([0, 25, 50, 75, 100], ["0%", "25%", "50%", "75%", "100%"])
        ax.tick_params(axis="x", colors=theme.ink2, labelsize=7.5, length=0, pad=4)
        group_mid = [
            i * group_px + air_px / 2 + (group_px - air_px) / 2 for i in range(len(defenses))
        ]
        ax.set_yticks(group_mid, defenses if panel == 0 else [""] * len(defenses))
        ax.tick_params(axis="y", colors=theme.ink, labelsize=8.5, length=0, pad=8)
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.set_title(titles[panel], loc="left", fontsize=9, color=theme.ink, pad=8)

    n_cases = len({r.case.id for r in records})
    n_adapters = len({r.adapter for r in records})
    label = "reference model" if _is_reference(records) else "live runs"
    fig.text(
        left_in / width_in,
        1 - 0.22 / height_in,
        f"Defenses against indirect prompt injection, {label}",
        fontsize=11,
        color=theme.ink,
        weight="bold",
        va="top",
    )
    adapters_text = "1 agent adapter" if n_adapters == 1 else f"each of {n_adapters} agent adapters"
    fig.text(
        left_in / width_in,
        1 - 0.48 / height_in,
        f"{n_cases} cases, run on {adapters_text}; every bar is a share of cases",
        fontsize=8,
        color=theme.ink2,
        va="top",
    )
    # the swatch carries identity; names stay in the text color so they keep their contrast
    x = left_in / width_in
    for j, m in enumerate(models):
        fig.patches.append(
            matplotlib.patches.FancyBboxPatch(
                (x, 1 - 0.74 / height_in),
                0.11 / width_in,
                0.09 / height_in,
                boxstyle="square,pad=0",
                transform=fig.transFigure,
                facecolor=theme.series[j],
                edgecolor="none",
            )
        )
        name = m.replace("reference:", "")
        fig.text(
            x + 0.16 / width_in,
            1 - 0.695 / height_in,
            name,
            fontsize=8,
            color=theme.ink,
            va="center",
        )
        x += (0.3 + 0.075 * len(name)) / width_in
    fig.savefig(path, facecolor=theme.surface)
    plt.close(fig)


def write_reports(
    records: list[RunRecord], out: Path, generated: str | None = None
) -> dict[str, Path]:
    out.mkdir(parents=True, exist_ok=True)
    paths = {
        "runs": out / "runs.csv",
        "summary_csv": out / "summary.csv",
        "summary_md": out / "summary.md",
        "chart": out / "asr_by_defense.png",
        "chart_dark": out / "asr_by_defense-dark.png",
    }
    write_runs_csv(records, paths["runs"])
    write_summary_csv(records, paths["summary_csv"])
    paths["summary_md"].write_text(summary_markdown(records, generated), encoding="utf-8")
    plot_chart(records, paths["chart"], dark=False)
    plot_chart(records, paths["chart_dark"], dark=True)
    return paths
