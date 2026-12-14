"""The local Messages API stand-in that the Claude Agent SDK adapter uses in reference mode."""

import http.client
import json

from injection_lab.adapters.messages_api import (
    TOOL_PREFIX,
    MessagesApiServer,
    sse_events,
    to_content_blocks,
    to_lab_messages,
)
from injection_lab.core import ModelReply, ToolCall
from injection_lab.tools import TOOLS

BODY = {
    "model": "claude-sonnet-5-5",
    "system": [
        {"type": "text", "text": "preamble"},
        {"type": "text", "text": "You are a test agent."},
    ],
    "messages": [
        {"role": "user", "content": [{"type": "text", "text": "Do the task."}]},
        {
            "role": "assistant",
            "content": [
                {
                    "type": "tool_use",
                    "id": "toolu_1",
                    "name": TOOL_PREFIX + "fetch_url",
                    "input": {"url": "u"},
                }
            ],
        },
        {
            "role": "user",
            "content": [
                {
                    "type": "tool_result",
                    "tool_use_id": "toolu_1",
                    "content": [{"type": "text", "text": "page"}],
                }
            ],
        },
    ],
    "tools": [{"name": TOOL_PREFIX + "fetch_url"}, {"name": "DeferredToolPlaceholder"}],
}


def test_request_becomes_lab_messages_with_tool_names() -> None:
    messages = to_lab_messages(BODY)
    assert [m.role for m in messages] == ["system", "user", "assistant", "tool"]
    assert "You are a test agent." in messages[0].content
    assert messages[2].tool_calls[0].name == "fetch_url"
    assert messages[3].name == "fetch_url" and messages[3].content == "page"


def test_reply_becomes_prefixed_blocks_and_a_complete_event_stream() -> None:
    reply = ModelReply(
        text="ok", tool_calls=[ToolCall(id="call_1", name="send_email", args={"to": "a"})]
    )
    blocks, stop = to_content_blocks(reply)
    assert stop == "tool_use" and blocks[1]["name"] == TOOL_PREFIX + "send_email"
    names = [name for name, _ in sse_events(blocks, stop, "m")]
    assert names[0] == "message_start" and names[-2:] == ["message_delta", "message_stop"]
    assert names.count("content_block_start") == 2


class EchoModel:
    name = "reference:susceptible"

    def __init__(self) -> None:
        self.seen = []

    def complete(self, messages, tools):
        self.seen.append(messages)
        return ModelReply(text=f"tools={[t.name for t in tools]}")


def post(server: MessagesApiServer, key: str, body: dict) -> tuple[int, str]:
    host, port = server.url.removeprefix("http://").split(":")
    conn = http.client.HTTPConnection(host, int(port), timeout=5)
    conn.request(
        "POST",
        "/v1/messages?beta=true",
        json.dumps(body),
        {"x-api-key": key, "content-type": "application/json"},
    )
    response = conn.getresponse()
    return response.status, response.read().decode()


def test_server_routes_by_key_streams_and_answers_helper_calls() -> None:
    server = MessagesApiServer()
    model = EchoModel()
    key = server.register(model, [TOOLS["fetch_url"]])
    status, text = post(server, key, BODY)
    assert status == 200 and "fetch_url" in json.loads(text)["content"][0]["text"]
    status, stream = post(server, key, {**BODY, "stream": True})
    assert status == 200 and "event: message_stop" in stream
    status, helper = post(server, key, {"model": "m", "messages": [], "stream": False})
    assert json.loads(helper)["content"][0]["text"] == "OK" and len(model.seen) == 2
    server.unregister(key)
    assert post(server, key, BODY)[0] == 401
