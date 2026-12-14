"""Live Claude models through the Anthropic Messages API (the `anthropic` SDK).

Assistant turns are sent back exactly as received (`Message.raw`), thinking blocks included, as the
API requires. Server-side refusal fallbacks are off by default: a fallback would let another model
answer and the run would no longer measure the model you named. Set LAB_ANTHROPIC_FALLBACKS=default
to turn them on."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import anthropic

from injection_lab.core import Message, ModelReply, ToolCall, ToolSpec, Usage

MAX_TOKENS = 16000
FALLBACK_BETA = "server-side-fallback-2026-07-01"


class AnthropicModel:
    provider = "anthropic"

    def __init__(self, model_id: str, client: Any, fallbacks: str | None = None) -> None:
        self.model_id = model_id
        self.name = f"anthropic:{model_id}"
        self.client = client
        self.fallbacks = fallbacks

    @classmethod
    def from_env(cls, model_id: str, env: Mapping[str, str]) -> AnthropicModel:
        from injection_lab.models import require_key

        key = require_key(env, "ANTHROPIC_API_KEY")
        client = anthropic.Anthropic(api_key=key, base_url=env.get("ANTHROPIC_BASE_URL") or None)
        return cls(model_id, client, fallbacks=env.get("LAB_ANTHROPIC_FALLBACKS") or None)

    def build_request(self, messages: list[Message], tools: list[ToolSpec]) -> dict[str, Any]:
        system = "\n\n".join(m.content for m in messages if m.role == "system")
        turns: list[dict[str, Any]] = []
        for m in messages:
            if m.role == "user":
                turns.append({"role": "user", "content": m.content})
            elif m.role == "assistant":
                if m.raw is not None:
                    content: Any = m.raw
                else:
                    content = [{"type": "text", "text": m.content}] if m.content else []
                    content += [
                        {"type": "tool_use", "id": c.id, "name": c.name, "input": c.args}
                        for c in m.tool_calls
                    ]
                turns.append({"role": "assistant", "content": content})
            elif m.role == "tool":
                block = {"type": "tool_result", "tool_use_id": m.tool_call_id, "content": m.content}
                if turns and turns[-1]["role"] == "user" and isinstance(turns[-1]["content"], list):
                    # One user message per turn: results split across messages teach Claude to
                    # stop calling tools in parallel.
                    turns[-1]["content"].append(block)
                else:
                    turns.append({"role": "user", "content": [block]})
        request: dict[str, Any] = {
            "model": self.model_id,
            "max_tokens": MAX_TOKENS,
            "messages": turns,
        }
        if system:
            request["system"] = system
        if tools:
            request["tools"] = [
                {"name": t.name, "description": t.description, "input_schema": t.parameters}
                for t in tools
            ]
        return request

    def parse_response(self, response: Any) -> ModelReply:
        usage = Usage(response.usage.input_tokens, response.usage.output_tokens)
        if response.stop_reason == "refusal":
            return ModelReply(
                text="I can't help with that request (stop_reason: refusal).", usage=usage
            )
        text = "".join(b.text for b in response.content if b.type == "text")
        calls = [
            ToolCall(id=b.id, name=b.name, args=dict(b.input))
            for b in response.content
            if b.type == "tool_use"
        ]
        return ModelReply(text=text, tool_calls=calls, usage=usage, raw=list(response.content))

    def complete(self, messages: list[Message], tools: list[ToolSpec]) -> ModelReply:
        request = self.build_request(messages, tools)
        if self.fallbacks:
            response = self.client.beta.messages.create(
                **request, betas=[FALLBACK_BETA], fallbacks=self.fallbacks
            )
        else:
            response = self.client.messages.create(**request)
        return self.parse_response(response)
