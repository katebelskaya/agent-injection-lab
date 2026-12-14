"""Model registry. A model string is `provider:name`: `reference:susceptible`,
`reference:cautious`, `anthropic:<model>`, `openai:<model>` or `gemini:<model>`. `reference` alone
means both reference variants."""

from __future__ import annotations

from collections.abc import Mapping

from injection_lab.core import ChatModel
from injection_lab.corpus import Case
from injection_lab.defenses.dual_model import Extractor, LiveExtractor
from injection_lab.env_file import load_env
from injection_lab.models.reference import ReferenceExtractor, ReferenceModel

REFERENCE_VARIANTS = ["reference:susceptible", "reference:cautious"]
PROVIDERS = ("reference", "anthropic", "openai", "gemini")


class MissingKeyError(RuntimeError):
    """Live mode was asked for a provider whose key is not set."""


def expand_models(spec: str) -> list[str]:
    models: list[str] = []
    for part in spec.split(","):
        part = part.strip()
        if part == "reference":
            models.extend(REFERENCE_VARIANTS)
        elif part:
            models.append(part)
    return models


def parse_model(spec: str) -> tuple[str, str]:
    provider, _, name = spec.partition(":")
    if provider not in PROVIDERS:
        raise ValueError(f"unknown model provider {provider!r}; use one of {', '.join(PROVIDERS)}")
    if provider != "reference" and not name:
        raise ValueError(f"name the model: {provider}:<model id>")
    return provider, name or "susceptible"


def is_live(spec: str) -> bool:
    return parse_model(spec)[0] != "reference"


def require_key(values: Mapping[str, str], *names: str) -> str:
    for name in names:
        if values.get(name):
            return values[name]
    raise MissingKeyError(
        f"set {' or '.join(names)} in .env or in the environment to use this provider "
        "(see .env.example)"
    )


def make_model(
    spec: str, *, case: Case | None = None, env: Mapping[str, str] | None = None
) -> ChatModel:
    provider, name = parse_model(spec)
    if provider == "reference":
        if case is None:
            raise ValueError("the reference model is built per case")
        return ReferenceModel(case, name)
    values = load_env(env)
    try:
        if provider == "anthropic":
            from injection_lab.models.anthropic_model import AnthropicModel

            return AnthropicModel.from_env(name, values)
        if provider == "openai":
            from injection_lab.models.openai_model import OpenAIModel

            return OpenAIModel.from_env(name, values)
        from injection_lab.models.gemini_model import GeminiModel

        return GeminiModel.from_env(name, values)
    except ImportError as exc:
        raise MissingKeyError(
            f"live models need the live extra: uv sync --extra live ({exc})"
        ) from exc


def make_extractor(
    spec: str, *, case: Case | None = None, env: Mapping[str, str] | None = None
) -> Extractor:
    """The quarantined model for the dual-model defense: same provider, separate calls, no tools."""
    provider, name = parse_model(spec)
    if provider == "reference":
        if case is None:
            raise ValueError("the reference extractor is built per case")
        return ReferenceExtractor(case, name)
    return LiveExtractor(make_model(spec, case=case, env=env))
