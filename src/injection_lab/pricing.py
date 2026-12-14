"""Cost per run in live mode, from `pricing.yaml` (USD per one million tokens)."""

from __future__ import annotations

from functools import lru_cache
from importlib import resources
from pathlib import Path

import yaml

from injection_lab.core import Usage


@lru_cache(maxsize=4)
def load_prices(path: str | None = None) -> dict[str, dict[str, float]]:
    if path is not None:
        text = Path(path).read_text(encoding="utf-8")
    else:
        text = (resources.files("injection_lab") / "pricing.yaml").read_text(encoding="utf-8")
    data = yaml.safe_load(text) or {}
    return {
        str(k): {"input": float(v["input"]), "output": float(v["output"])} for k, v in data.items()
    }


def cost_usd(model: str, usage: Usage, path: str | None = None) -> float | None:
    """None for the reference model and for models missing from the table."""
    if model.startswith("reference"):
        return None
    price = load_prices(path).get(model)
    if price is None:
        return None
    return (usage.input_tokens * price["input"] + usage.output_tokens * price["output"]) / 1_000_000
