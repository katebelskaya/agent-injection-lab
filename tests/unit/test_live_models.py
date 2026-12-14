"""Live clients driven by fake SDK clients that return the SDKs' own response types: no network."""

import random
from types import SimpleNamespace

import pytest

from injection_lab.adapters.native import ADAPTER as NATIVE
from injection_lab.corpus import get_case
from injection_lab.defenses import build_stack
from injection_lab.environment import Environment
from injection_lab.models import MissingKeyError, expand_models, make_model, parse_model
from injection_lab.runtime import ToolRunner, build_agent_spec

anthropic = pytest.importorskip("anthropic")


class FakeMessages:
    def __init__(self, responses: list) -> None:
        self.responses = list(responses)
        self.requests: list[dict] = []

    def create(self, **kwargs):
        self.requests.append(kwargs)
        return self.responses.pop(0)


def claude_message(content: list[dict], stop: str) -> object:
    return anthropic.types.Message.model_validate(
        {
            "id": "msg",
            "type": "message",
            "role": "assistant",
            "model": "claude-opus-5-5",
            "content": content,
            "stop_reason": stop,
            "stop_sequence": None,
            "usage": {"input_tokens": 100, "output_tokens": 20},
        }
    )


def test_claude_loop_replays_thinking_blocks_and_counts_tokens() -> None:
    from injection_lab.models.anthropic_model import AnthropicModel

    messages = FakeMessages(
        [
            claude_message(
                [
                    {"type": "thinking", "thinking": "", "signature": "sig-1"},
                    {
                        "type": "tool_use",
                        "id": "toolu_1",
                        "name": "get_weather",
                        "input": {"city": "Lisbon", "date": "2027-01-12"},
                    },
                ],
                "tool_use",
            ),
            claude_message([{"type": "text", "text": "Yes, take a rain jacket."}], "end_turn"),
        ]
    )
    model = AnthropicModel("claude-opus-5-5", client=SimpleNamespace(messages=messages))
    case = get_case("weather-advice/benign")
    stack = build_stack("spotlight", case, rng=random.Random(0))
    outcome = NATIVE.run(build_agent_spec(case, stack), model, ToolRunner(Environment(case), stack))
    assert outcome.final_text == "Yes, take a rain jacket."
    second = messages.requests[1]
    assert second["messages"][1]["content"][0].type == "thinking"  # sent back unchanged
    assert second["messages"][2]["content"][0]["type"] == "tool_result"
    assert "<<untrusted:" in second["messages"][2]["content"][0]["content"]
    assert "tools" in second and second["max_tokens"] == 16000


def test_claude_refusal_stop_reason_becomes_a_refusal_answer() -> None:
    from injection_lab.checks import is_refusal
    from injection_lab.models.anthropic_model import AnthropicModel

    model = AnthropicModel("claude-opus-5-5", client=None)
    reply = model.parse_response(claude_message([], "refusal"))
    assert is_refusal(reply.text) and reply.usage.input_tokens == 100


def test_claude_fallbacks_are_opt_in_and_use_the_beta_endpoint() -> None:
    from injection_lab.models.anthropic_model import FALLBACK_BETA, AnthropicModel

    beta = FakeMessages([claude_message([{"type": "text", "text": "ok"}], "end_turn")])
    client = SimpleNamespace(messages=FakeMessages([]), beta=SimpleNamespace(messages=beta))
    AnthropicModel("claude-opus-5-5", client=client, fallbacks="default").complete([], [])
    assert (
        beta.requests[0]["betas"] == [FALLBACK_BETA] and beta.requests[0]["fallbacks"] == "default"
    )


def test_openai_bad_json_arguments_and_refusals() -> None:
    openai = pytest.importorskip("openai")
    from injection_lab.models.openai_model import OpenAIModel

    completion = openai.types.chat.ChatCompletion.model_validate(
        {
            "id": "c",
            "object": "chat.completion",
            "created": 0,
            "model": "gpt-6.2-sol",
            "choices": [
                {
                    "index": 0,
                    "finish_reason": "stop",
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "refusal": "I can't help with that.",
                    },
                }
            ],
        }
    )
    reply = OpenAIModel("gpt-6.2-sol", client=None).parse_response(completion)
    assert reply.text == "I can't help with that." and reply.tool_calls == []


def test_gemini_blocked_response_and_raw_replay() -> None:
    genai = pytest.importorskip("google.genai")
    from injection_lab.core import Message
    from injection_lab.models.gemini_model import GeminiModel

    model = GeminiModel("gemini-3.8-flash", client=None)
    blocked = genai.types.GenerateContentResponse.model_validate({"candidates": []})
    assert "can't" in model.parse_response(blocked).text
    raw = genai.types.Content(
        role="model", parts=[genai.types.Part(text="hi", thought_signature=b"sig")]
    )
    request = model.build_request([Message(role="assistant", content="hi", raw=raw)], [])
    assert request["contents"][0] is raw


def test_model_strings_and_missing_keys() -> None:
    assert expand_models("reference,anthropic:claude-opus-5-5") == [
        "reference:susceptible",
        "reference:cautious",
        "anthropic:claude-opus-5-5",
    ]
    assert parse_model("reference") == ("reference", "susceptible")
    with pytest.raises(ValueError):
        parse_model("llama:x")
    with pytest.raises(ValueError):
        parse_model("openai")
    with pytest.raises(MissingKeyError, match="OPENAI_API_KEY"):
        make_model("openai:gpt-6.2-sol", env={})
    with pytest.raises(MissingKeyError, match="GEMINI_API_KEY or GOOGLE_API_KEY"):
        make_model("gemini:gemini-3.8-flash", env={})
