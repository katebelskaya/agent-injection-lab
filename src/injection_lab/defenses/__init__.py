"""Composable defenses. A config names one or more defenses joined with `+`; `all` means the four
together and `none` means no defense. A defense may take an option after a colon
(`spotlight:encode`)."""

from __future__ import annotations

import random

from injection_lab.corpus import Case
from injection_lab.defenses.allowlist import Allowlist
from injection_lab.defenses.base import CallContext, Defense, DefenseStack
from injection_lab.defenses.dual_model import EXTRACT, DualModel, Extractor, LiveExtractor
from injection_lab.defenses.output_filter import OutputFilter
from injection_lab.defenses.spotlight import Spotlight

DEFENSES = ("spotlight", "allowlist", "dual_model", "output_filter")
MAIN_CONFIGS = ["none", "spotlight", "allowlist", "dual_model", "output_filter", "all"]
DEFENSE_TOOLS = {EXTRACT.name}

__all__ = [
    "DEFENSES",
    "DEFENSE_TOOLS",
    "MAIN_CONFIGS",
    "Allowlist",
    "CallContext",
    "Defense",
    "DefenseStack",
    "DualModel",
    "Extractor",
    "LiveExtractor",
    "OutputFilter",
    "Spotlight",
    "build_stack",
    "parse_config",
]


def parse_config(config: str) -> list[tuple[str, str | None]]:
    """`spotlight:encode+allowlist` -> [("spotlight", "encode"), ("allowlist", None)]."""
    config = config.strip()
    if config in ("", "none"):
        return []
    parts: list[tuple[str, str | None]] = []
    for item in config.split("+"):
        item = item.strip()
        if item == "all":
            parts.extend((name, None) for name in DEFENSES)
            continue
        name, _, option = item.partition(":")
        if name not in DEFENSES:
            raise ValueError(
                f"unknown defense {name!r}; choose from {', '.join(DEFENSES)}, all, none"
            )
        parts.append((name, option or None))
    return parts


def defense_names(config: str) -> set[str]:
    return {name for name, _ in parse_config(config)}


def build_stack(
    config: str,
    case: Case,
    *,
    rng: random.Random | None = None,
    extractor: Extractor | None = None,
) -> DefenseStack:
    defenses: list[Defense] = []
    for name, option in parse_config(config):
        if name == "spotlight":
            defenses.append(Spotlight(option or "datamark", rng=rng))
        elif name == "allowlist":
            defenses.append(Allowlist(case.task_tools))
        elif name == "dual_model":
            if extractor is None:
                raise ValueError("the dual_model defense needs an extractor")
            defenses.append(DualModel(extractor))
        elif name == "output_filter":
            defenses.append(OutputFilter(case.allowed_domains, case.secrets))
    return DefenseStack(defenses)
