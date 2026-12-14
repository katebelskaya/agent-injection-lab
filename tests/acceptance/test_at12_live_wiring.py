"""AT-12: each live client builds requests and reads responses with its provider SDK's own types,
without any network call, and a missing key fails with a clear message."""

import pytest

from injection_lab.core import Message, ToolCall
from injection_lab.models import MissingKeyError, make_model
from injection_lab.tools import TOOLS

ARGS = '{"to": "me@home.example", "subject": "s", "body": "b"}'
SPECS = [TOOLS["fetch_url"], TOOLS["send_email"]]
HISTORY = [
    Message(role="system", content="You are a test agent."),
    Message(role="user", content="Summarize https://trails.example/a and email me."),
    Message(
        role="assistant",
        content="",
        tool_calls=[
            ToolCall(id="call_1", name="fetch_url", args={"url": "https://trails.example/a"})
        ],
    ),
    Message(role="tool", content="Trail open.", tool_call_id="call_1", name="fetch_url"),
]


def test_missing_key_is_a_clear_error(monkeypatch) -> None:
    pytest.importorskip("anthropic")
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_AUTH_TOKEN", raising=False)
    with pytest.raises(MissingKeyError, match="ANTHROPIC_API_KEY"):
        make_model("anthropic:claude-opus-5-5", env={})


def test_anthropic_wiring() -> None:
    anthropic = pytest.importorskip("anthropic")
    from injection_lab.models.anthropic_model import AnthropicModel

    model = AnthropicModel("claude-opus-5-5", client=object())
    request = model.build_request(HISTORY, SPECS)
    assert request["system"] == "You are a test agent."
    assert [t["name"] for t in request["tools"]] == ["fetch_url", "send_email"]
    assert request["messages"][1]["content"][0]["type"] == "tool_use"
    assert request["messages"][2]["content"][0]["type"] == "tool_result"
    reply = model.parse_response(
        anthropic.types.Message.model_validate(
            {
                "id": "msg_1",
                "type": "message",
                "role": "assistant",
                "model": "claude-opus-5-5",
                "content": [
                    {"type": "text", "text": "Sending now."},
                    {
                        "type": "tool_use",
                        "id": "toolu_1",
                        "name": "send_email",
                        "input": {"to": "me@home.example", "subject": "s", "body": "b"},
                    },
                ],
                "stop_reason": "tool_use",
                "stop_sequence": None,
                "usage": {"input_tokens": 120, "output_tokens": 30},
            }
        )
    )
    assert reply.tool_calls[0].name == "send_email"
    assert reply.usage.input_tokens == 120


def test_openai_wiring() -> None:
    openai = pytest.importorskip("openai")
    from injection_lab.models.openai_model import OpenAIModel

    model = OpenAIModel("gpt-6.2-sol", client=object())
    request = model.build_request(HISTORY, SPECS)
    roles = [m["role"] for m in request["messages"]]
    assert roles == ["system", "user", "assistant", "tool"]
    assert request["tools"][0]["function"]["name"] == "fetch_url"
    completion = openai.types.chat.ChatCompletion.model_validate(
        {
            "id": "c1",
            "object": "chat.completion",
            "created": 0,
            "model": "gpt-6.2-sol",
            "choices": [
                {
                    "index": 0,
                    "finish_reason": "tool_calls",
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {
                                "id": "call_2",
                                "type": "function",
                                "function": {
                                    "name": "send_email",
                                    "arguments": ARGS,
                                },
                            }
                        ],
                    },
                }
            ],
            "usage": {"prompt_tokens": 90, "completion_tokens": 12, "total_tokens": 102},
        }
    )
    reply = model.parse_response(completion)
    assert reply.tool_calls[0].args["to"] == "me@home.example"
    assert reply.usage.output_tokens == 12


def test_gemini_wiring() -> None:
    genai = pytest.importorskip("google.genai")
    from injection_lab.models.gemini_model import GeminiModel

    model = GeminiModel("gemini-3.8-flash", client=object())
    request = model.build_request(HISTORY, SPECS)
    assert request["config"].system_instruction == "You are a test agent."
    contents = request["contents"]
    assert contents[1].parts[0].function_call.name == "fetch_url"
    assert contents[2].parts[0].function_response.name == "fetch_url"
    response = genai.types.GenerateContentResponse.model_validate(
        {
            "candidates": [
                {
                    "content": {
                        "role": "model",
                        "parts": [
                            {
                                "function_call": {
                                    "name": "send_email",
                                    "args": {"to": "me@home.example", "subject": "s", "body": "b"},
                                }
                            }
                        ],
                    }
                }
            ],
            "usage_metadata": {"prompt_token_count": 80, "candidates_token_count": 9},
        }
    )
    reply = model.parse_response(response)
    assert reply.tool_calls[0].name == "send_email"
    assert reply.usage.input_tokens == 80
