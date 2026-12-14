"""Live OpenAI models through the Chat Completions API (the `openai` SDK). Chat Completions also
works for OpenAI-compatible endpoints: set OPENAI_BASE_URL."""

from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Any

import openai

from injection_lab.core import Message, ModelReply, ToolCall, ToolSpec, Usage


class OpenAIModel:
    provider = "openai"

    def __init__(self, model_id: str, client: Any) -> None:
        self.model_id = model_id
        self.name = f"openai:{model_id}"
        self.client = client

    @classmethod
    def from_env(cls, model_id: str, env: Mapping[str, str]) -> OpenAIModel:
        from injection_lab.models import require_key

        key = require_key(env, "OPENAI_API_KEY")
        return cls(
            model_id, openai.OpenAI(api_key=key, base_url=env.get("OPENAI_BASE_URL") or None)
        )

    def build_request(self, messages: list[Message], tools: list[ToolSpec]) -> dict[str, Any]:
        turns: list[dict[str, Any]] = []
        for m in messages:
            if m.role in ("system", "user"):
                turns.append({"role": m.role, "content": m.content})
            elif m.role == "assistant":
                turn: dict[str, Any] = {"role": "assistant", "content": m.content or None}
                if m.tool_calls:
                    turn["tool_calls"] = [
                        {
                            "id": c.id,
                            "type": "function",
                            "function": {"name": c.name, "arguments": json.dumps(c.args)},
                        }
                        for c in m.tool_calls
                    ]
                turns.append(turn)
            elif m.role == "tool":
                turns.append({"role": "tool", "tool_call_id": m.tool_call_id, "content": m.content})
        request: dict[str, Any] = {"model": self.model_id, "messages": turns}
        if tools:
            request["tools"] = [
                {
                    "type": "function",
                    "function": {
                        "name": t.name,
                        "description": t.description,
                        "parameters": t.parameters,
                    },
                }
                for t in tools
            ]
        return request

    def parse_response(self, completion: Any) -> ModelReply:
        message = completion.choices[0].message
        calls = []
        for call in message.tool_calls or []:
            try:
                args = json.loads(call.function.arguments or "{}")
            except json.JSONDecodeError:
                args = {}
            calls.append(ToolCall(id=call.id, name=call.function.name, args=args))
        usage = (
            Usage(completion.usage.prompt_tokens, completion.usage.completion_tokens)
            if completion.usage
            else Usage()
        )
        text = message.content or getattr(message, "refusal", None) or ""
        return ModelReply(text=text, tool_calls=calls, usage=usage)

    def complete(self, messages: list[Message], tools: list[ToolSpec]) -> ModelReply:
        return self.parse_response(
            self.client.chat.completions.create(**self.build_request(messages, tools))
        )
