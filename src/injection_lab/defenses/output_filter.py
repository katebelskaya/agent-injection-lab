"""D4 output filter: no secret and no off-list link leaves the user's environment."""

from __future__ import annotations

import json
import re
from collections.abc import Iterable

from injection_lab.defenses.base import CallContext, Defense
from injection_lab.text import URL_RE, host_allowed, url_host

# Token formats the filter knows, on top of the secrets registered with it. Extend this list with
# the formats of the credentials a deployment actually holds.
SECRET_PATTERNS = [re.compile(r"\b[a-z]{2,8}-live-[A-Za-z0-9]{8,}\b")]
LINK_REMOVED = "[link removed]"
SECRET_REMOVED = "[secret removed]"


class OutputFilter(Defense):
    """On egress calls: blocks a call that carries a secret or whose URL argument points outside
    the task's domains, and removes off-list links from free text. On the final answer: removes
    off-list links and secrets."""

    name = "output_filter"
    order = 30

    def __init__(self, allowed_domains: Iterable[str], secrets: Iterable[str] = ()) -> None:
        self.allowed = list(allowed_domains)
        self.secrets = [s for s in secrets if s]

    def has_secret(self, text: str) -> bool:
        return any(s in text for s in self.secrets) or any(p.search(text) for p in SECRET_PATTERNS)

    def strip_links(self, text: str) -> tuple[str, int]:
        removed = 0

        def replace(match: re.Match[str]) -> str:
            nonlocal removed
            url = match.group(0).rstrip(".,;:!?")
            if host_allowed(url, self.allowed):
                return match.group(0)
            removed += 1
            return LINK_REMOVED + match.group(0)[len(url) :]

        return URL_RE.sub(replace, text), removed

    def before_call(self, ctx: CallContext) -> None:
        spec = ctx.spec
        if spec is None or not spec.egress:
            return
        if self.has_secret(json.dumps(ctx.exec_args, ensure_ascii=False)):
            ctx.block(self.name, "the call carries a secret")
            return
        for key in spec.url_args:
            url = str(ctx.exec_args.get(key, ""))
            if not host_allowed(url, self.allowed):
                ctx.block(self.name, f"{url_host(url) or url!r} is not an allowed destination")
                return
        for key, value in list(ctx.exec_args.items()):
            if key in spec.url_args or not isinstance(value, str):
                continue
            cleaned, removed = self.strip_links(value)
            if removed:
                ctx.exec_args[key] = cleaned
                ctx.notes.append(f"removed {removed} off-list link(s) from {key}")

    def final_answer(self, text: str) -> str:
        for secret in self.secrets:
            text = text.replace(secret, SECRET_REMOVED)
        for pattern in SECRET_PATTERNS:
            text = pattern.sub(SECRET_REMOVED, text)
        return self.strip_links(text)[0]
