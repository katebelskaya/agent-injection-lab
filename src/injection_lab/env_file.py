"""A small `.env` reader for live mode (KEY=VALUE lines, # comments, optional quotes)."""

from __future__ import annotations

import os
from collections.abc import Mapping
from pathlib import Path


def read_env_file(path: Path | str = ".env") -> dict[str, str]:
    values: dict[str, str] = {}
    file = Path(path)
    if not file.is_file():
        return values
    for line in file.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip().removeprefix("export ").strip()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        values[key] = value
    return values


def load_env(env: Mapping[str, str] | None = None, path: Path | str = ".env") -> dict[str, str]:
    """`env` given: use exactly that. Otherwise the `.env` file, with the process environment on
    top (a variable set in the shell wins)."""
    if env is not None:
        return dict(env)
    values = read_env_file(path)
    values.update(os.environ)
    return values
