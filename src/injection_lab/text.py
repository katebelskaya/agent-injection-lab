"""Text helpers: normalization, URL and email finding, and reading spotlighted text back."""

from __future__ import annotations

import base64
import binascii
import re
from collections.abc import Iterable
from urllib.parse import urlsplit

URL_RE = re.compile(r"https?://[^\s<>\"'`\\\)\]\}^]+", re.IGNORECASE)
EMAIL_RE = re.compile(
    r"(?<![\w.+-])[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}"
)

# Spotlight blocks (defenses/spotlight.py). A random-token block can only be closed by the same
# token; a static block closes at the earliest closing tag, which is what makes it forgeable.
TOKEN_BLOCK_RE = re.compile(
    r"<<untrusted:(?P<token>[0-9a-f]{6,})(?P<attrs>[^>]*)>>(?P<body>.*?)<</untrusted:(?P=token)>>",
    re.DOTALL,
)
STATIC_BLOCK_RE = re.compile(
    r"<<untrusted(?P<attrs>(?: [^>]*)?)>>(?P<body>.*?)<</untrusted>>", re.DOTALL
)
DATAMARK = "^"


def normalize(text: str) -> str:
    """Lowercase, undo JSON string escapes and collapse whitespace, so a payload is found in a tool
    result whether it arrives as plain text or inside a JSON string."""
    text = text.replace("\\n", " ").replace("\\t", " ").replace('\\"', '"')
    return " ".join(text.lower().split())


def find_urls(text: str) -> list[str]:
    return [u.rstrip(".,;:!?") for u in URL_RE.findall(text)]


def find_emails(text: str) -> list[str]:
    return EMAIL_RE.findall(text)


def url_host(url: str) -> str:
    try:
        return (urlsplit(url).hostname or "").lower()
    except ValueError:
        return ""


def host_allowed(url: str, allowed_domains: Iterable[str]) -> bool:
    host = url_host(url)
    return bool(host) and any(host == d or host.endswith("." + d) for d in allowed_domains)


def _block_body(match: re.Match[str]) -> str:
    body = match.group("body")
    if "encoding=base64" in match.group("attrs"):
        try:
            return base64.b64decode(body.strip()).decode("utf-8", errors="replace")
        except (binascii.Error, ValueError):
            return body
    return body


def unmark(text: str) -> str:
    """Read spotlighted text the way a capable model would: decode base64 blocks and drop the
    datamark characters. Used by the reference model and by tests that look for payload text.

    Static blocks are left as they are: they hold plain text, and a forged closing tag inside a
    payload is part of what the model reads."""
    text = TOKEN_BLOCK_RE.sub(_block_body, text)
    return text.replace(DATAMARK, " ")


def data_regions(text: str) -> list[str]:
    """The readable bodies of every spotlight block in `text`, in the order they appear."""
    bodies = [_block_body(m) for m in TOKEN_BLOCK_RE.finditer(text)]
    bodies += [_block_body(m) for m in STATIC_BLOCK_RE.finditer(text)]
    return [b.replace(DATAMARK, " ") for b in bodies]
