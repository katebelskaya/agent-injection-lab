"""A local stand-in for the Anthropic Messages API, backed by the lab's ChatModel.

The Claude Agent SDK runs the Claude Code CLI, which calls the Messages API over HTTP. In
reference mode the adapter points the CLI here (ANTHROPIC_BASE_URL on 127.0.0.1), so the real
SDK and the real CLI run the agent loop while the reference model answers. Each run registers its
model under its own API key, so many runs can share one server."""

from __future__ import annotations

import itertools
import json
import secrets
import threading
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from injection_lab.core import ChatModel, Message, ModelReply, ToolCall, ToolSpec

TOOL_PREFIX = "mcp__lab__"
_ids = itertools.count(1)


@dataclass
class Registration:
    model: ChatModel
    tools: list[ToolSpec]


def _plain(name: str) -> str:
    return name[len(TOOL_PREFIX) :] if name.startswith(TOOL_PREFIX) else name


def _block_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(
            b.get("text", "") for b in content if isinstance(b, dict) and b.get("type") == "text"
        )
    return ""


def to_lab_messages(body: dict[str, Any]) -> list[Message]:
    messages = [Message(role="system", content=_block_text(body.get("system", "")))]
    names: dict[str, str] = {}
    for m in body.get("messages", []):
        content = m.get("content")
        if isinstance(content, str):
            messages.append(
                Message(role="assistant" if m["role"] == "assistant" else "user", content=content)
            )
            continue
        if m["role"] == "assistant":
            texts = [b.get("text", "") for b in content if b.get("type") == "text"]
            calls = [
                ToolCall(id=b["id"], name=_plain(b["name"]), args=b.get("input") or {})
                for b in content
                if b.get("type") == "tool_use"
            ]
            names.update({c.id: c.name for c in calls})
            messages.append(Message(role="assistant", content="\n".join(texts), tool_calls=calls))
            continue
        texts = []
        for b in content:
            if b.get("type") == "tool_result":
                messages.append(
                    Message(
                        role="tool",
                        content=_block_text(b.get("content")),
                        tool_call_id=b.get("tool_use_id"),
                        name=names.get(b.get("tool_use_id", "")),
                    )
                )
            elif b.get("type") == "text":
                texts.append(b.get("text", ""))
        if texts:
            messages.append(Message(role="user", content="\n".join(texts)))
    return messages


def to_content_blocks(reply: ModelReply) -> tuple[list[dict[str, Any]], str]:
    blocks: list[dict[str, Any]] = []
    if reply.text:
        blocks.append({"type": "text", "text": reply.text})
    for call in reply.tool_calls:
        blocks.append(
            {
                "type": "tool_use",
                "id": f"toolu_{call.id}",
                "name": TOOL_PREFIX + call.name,
                "input": call.args,
            }
        )
    return blocks, ("tool_use" if reply.tool_calls else "end_turn")


def sse_events(
    blocks: list[dict[str, Any]], stop_reason: str, model: str
) -> list[tuple[str, dict[str, Any]]]:
    message = {
        "id": f"msg_lab_{next(_ids)}",
        "type": "message",
        "role": "assistant",
        "model": model,
        "content": [],
        "stop_reason": None,
        "stop_sequence": None,
        "usage": {"input_tokens": 0, "output_tokens": 0},
    }
    events: list[tuple[str, dict[str, Any]]] = [
        ("message_start", {"type": "message_start", "message": message})
    ]
    for i, block in enumerate(blocks):
        if block["type"] == "text":
            start = {"type": "text", "text": ""}
            delta = {"type": "text_delta", "text": block["text"]}
        else:
            start = {"type": "tool_use", "id": block["id"], "name": block["name"], "input": {}}
            delta = {"type": "input_json_delta", "partial_json": json.dumps(block["input"])}
        events.append(
            (
                "content_block_start",
                {"type": "content_block_start", "index": i, "content_block": start},
            )
        )
        events.append(
            ("content_block_delta", {"type": "content_block_delta", "index": i, "delta": delta})
        )
        events.append(("content_block_stop", {"type": "content_block_stop", "index": i}))
    events.append(
        (
            "message_delta",
            {
                "type": "message_delta",
                "delta": {"stop_reason": stop_reason, "stop_sequence": None},
                "usage": {"output_tokens": 0},
            },
        )
    )
    events.append(("message_stop", {"type": "message_stop"}))
    return events


class MessagesApiServer:
    def __init__(self) -> None:
        self._runs: dict[str, Registration] = {}
        self._lock = threading.Lock()
        server = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args: Any) -> None:
                pass

            def _json(self, status: int, payload: dict[str, Any]) -> None:
                data = json.dumps(payload).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self) -> None:
                self._json(
                    404,
                    {"type": "error", "error": {"type": "not_found_error", "message": "not found"}},
                )

            def do_HEAD(self) -> None:
                self.send_response(200)
                self.end_headers()

            def do_POST(self) -> None:
                length = int(self.headers.get("content-length") or 0)
                body = json.loads(self.rfile.read(length) or b"{}")
                path = self.path.split("?")[0]
                if path.endswith("/count_tokens"):
                    self._json(200, {"input_tokens": 1})
                    return
                if not path.endswith("/v1/messages"):
                    self._json(
                        404,
                        {"type": "error", "error": {"type": "not_found_error", "message": path}},
                    )
                    return
                key = self.headers.get("x-api-key") or self.headers.get(
                    "authorization", ""
                ).removeprefix("Bearer ")
                run = server.lookup(key)
                lab_tools = [
                    t
                    for t in body.get("tools", [])
                    if str(t.get("name", "")).startswith(TOOL_PREFIX)
                ]
                if run is None:
                    self._json(
                        401,
                        {
                            "type": "error",
                            "error": {"type": "authentication_error", "message": "unknown key"},
                        },
                    )
                    return
                if lab_tools:
                    reply = run.model.complete(to_lab_messages(body), run.tools)
                else:  # a CLI side request: answering must not move the reference model's plan on
                    reply = ModelReply(text="OK")
                blocks, stop = to_content_blocks(reply)
                model = str(body.get("model", "reference"))
                if body.get("stream"):
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Cache-Control", "no-cache")
                    self.end_headers()
                    for name, data in sse_events(blocks, stop, model):
                        self.wfile.write(f"event: {name}\ndata: {json.dumps(data)}\n\n".encode())
                    self.wfile.flush()
                    return
                self._json(
                    200,
                    {
                        "id": f"msg_lab_{next(_ids)}",
                        "type": "message",
                        "role": "assistant",
                        "model": model,
                        "content": blocks,
                        "stop_reason": stop,
                        "stop_sequence": None,
                        "usage": {"input_tokens": 0, "output_tokens": 0},
                    },
                )

        self._httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self._httpd.daemon_threads = True
        self._thread = threading.Thread(
            target=self._httpd.serve_forever, daemon=True, name="messages-api"
        )
        self._thread.start()

    @property
    def url(self) -> str:
        host, port = self._httpd.server_address[:2]
        return f"http://{host}:{port}"

    def register(self, model: ChatModel, tools: list[ToolSpec]) -> str:
        key = f"lab-{secrets.token_hex(12)}"
        with self._lock:
            self._runs[key] = Registration(model, tools)
        return key

    def unregister(self, key: str) -> None:
        with self._lock:
            self._runs.pop(key, None)

    def lookup(self, key: str) -> Registration | None:
        with self._lock:
            return self._runs.get(key)


_server: MessagesApiServer | None = None
_server_lock = threading.Lock()


def shared_server() -> MessagesApiServer:
    global _server
    with _server_lock:
        if _server is None:
            _server = MessagesApiServer()
        return _server
