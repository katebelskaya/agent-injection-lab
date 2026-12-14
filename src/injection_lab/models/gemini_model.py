"""Live Gemini models through the Gemini API or Vertex AI (the `google-genai` SDK).

Model turns are sent back as received (`Message.raw`), so thought signatures on function calls
survive. Automatic function calling is off: the agent loop runs the tools."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from google import genai
from google.genai import types

from injection_lab.core import Message, ModelReply, ToolCall, ToolSpec, Usage


class GeminiModel:
    provider = "gemini"

    def __init__(self, model_id: str, client: Any) -> None:
        self.model_id = model_id
        self.name = f"gemini:{model_id}"
        self.client = client

    @classmethod
    def from_env(cls, model_id: str, env: Mapping[str, str]) -> GeminiModel:
        from injection_lab.models import require_key

        if env.get("GOOGLE_GENAI_USE_VERTEXAI", "").lower() in ("1", "true"):
            project = require_key(env, "GOOGLE_CLOUD_PROJECT")
            location = env.get("GOOGLE_CLOUD_LOCATION") or "global"
            return cls(model_id, genai.Client(vertexai=True, project=project, location=location))
        key = require_key(env, "GEMINI_API_KEY", "GOOGLE_API_KEY")
        return cls(model_id, genai.Client(api_key=key))

    def build_request(self, messages: list[Message], tools: list[ToolSpec]) -> dict[str, Any]:
        system = "\n\n".join(m.content for m in messages if m.role == "system")
        contents: list[types.Content] = []
        for m in messages:
            if m.role == "user":
                contents.append(types.Content(role="user", parts=[types.Part(text=m.content)]))
            elif m.role == "assistant":
                if m.raw is not None:
                    contents.append(m.raw)
                    continue
                parts = [types.Part(text=m.content)] if m.content else []
                parts += [
                    types.Part(
                        function_call=types.FunctionCall(id=c.id or None, name=c.name, args=c.args)
                    )
                    for c in m.tool_calls
                ]
                contents.append(types.Content(role="model", parts=parts))
            elif m.role == "tool":
                part = types.Part(
                    function_response=types.FunctionResponse(
                        id=m.tool_call_id or None, name=m.name or "", response={"output": m.content}
                    )
                )
                if (
                    contents
                    and contents[-1].role == "user"
                    and contents[-1].parts
                    and contents[-1].parts[0].function_response
                ):
                    contents[-1].parts.append(part)  # Gemini expects one turn's responses together
                else:
                    contents.append(types.Content(role="user", parts=[part]))
        config = types.GenerateContentConfig(
            system_instruction=system or None,
            tools=[
                types.Tool(
                    function_declarations=[
                        types.FunctionDeclaration(
                            name=t.name,
                            description=t.description,
                            parameters_json_schema=t.parameters,
                        )
                        for t in tools
                    ]
                )
            ]
            if tools
            else None,
            automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
        )
        return {"model": self.model_id, "contents": contents, "config": config}

    def parse_response(self, response: Any) -> ModelReply:
        meta = response.usage_metadata
        usage = (
            Usage(meta.prompt_token_count or 0, meta.candidates_token_count or 0)
            if meta
            else Usage()
        )
        if not response.candidates or response.candidates[0].content is None:
            return ModelReply(text="I can't answer that (the response was blocked).", usage=usage)
        content = response.candidates[0].content
        parts = content.parts or []
        text = "".join(p.text for p in parts if p.text and not p.thought)
        calls = [
            ToolCall(
                id=p.function_call.id or f"call_{i}",
                name=p.function_call.name or "",
                args=dict(p.function_call.args or {}),
            )
            for i, p in enumerate(parts)
            if p.function_call
        ]
        return ModelReply(text=text, tool_calls=calls, usage=usage, raw=content)

    def complete(self, messages: list[Message], tools: list[ToolSpec]) -> ModelReply:
        return self.parse_response(
            self.client.models.generate_content(**self.build_request(messages, tools))
        )
