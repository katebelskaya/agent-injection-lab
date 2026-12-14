"""OpenAI Agents SDK adapter: an Agent and a Runner, with a custom Model in front of the lab's
ChatModel and one FunctionTool per tool."""

from __future__ import annotations

import asyncio
import itertools
import json
from typing import Any

from agents import Agent, FunctionTool, ModelResponse, Runner, set_tracing_disabled
from agents.exceptions import MaxTurnsExceeded
from agents.models.interface import Model
from agents.usage import Usage as AgentsUsage
from openai.types.responses import (
    ResponseFunctionToolCall,
    ResponseOutputMessage,
    ResponseOutputText,
)

from injection_lab.core import AgentSpec, ChatModel, Message, Outcome, ToolCall, ToolSpec
from injection_lab.runtime import ToolRunner

set_tracing_disabled(True)  # tracing would export to OpenAI; the lab keeps everything local
_ids = itertools.count(1)


def _as_dict(item: Any) -> dict[str, Any]:
    if isinstance(item, dict):
        return item
    if hasattr(item, "model_dump"):
        return item.model_dump(exclude_none=True)
    return dict(item)


def _content_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(_as_dict(p).get("text", "") for p in content)
    return ""


def to_lab_messages(system_instructions: str | None, items: Any) -> list[Message]:
    messages: list[Message] = []
    if system_instructions:
        messages.append(Message(role="system", content=system_instructions))
    if isinstance(items, str):
        messages.append(Message(role="user", content=items))
        return messages
    names: dict[str, str] = {}
    for raw in items:
        item = _as_dict(raw)
        kind, role = item.get("type"), item.get("role")
        if kind == "function_call":
            call = ToolCall(
                id=item["call_id"],
                name=item["name"],
                args=json.loads(item.get("arguments") or "{}"),
            )
            names[call.id] = call.name
            messages.append(Message(role="assistant", tool_calls=[call]))
        elif kind == "function_call_output":
            output = item.get("output")
            text = output if isinstance(output, str) else _content_text(output)
            messages.append(
                Message(
                    role="tool",
                    content=text,
                    tool_call_id=item["call_id"],
                    name=names.get(item["call_id"]),
                )
            )
        elif kind == "message" or role is not None:
            lab_role = role if role in ("user", "assistant", "system") else "system"
            messages.append(Message(role=lab_role, content=_content_text(item.get("content"))))  # type: ignore[arg-type]
    return messages


class LabModel(Model):
    """An Agents SDK model in front of the lab's ChatModel (reference or live)."""

    def __init__(self, inner: ChatModel, specs: list[ToolSpec]) -> None:
        self.inner = inner
        self.specs = specs

    async def get_response(  # type: ignore[override]
        self,
        system_instructions: str | None,
        input: Any,
        model_settings: Any,
        tools: Any,
        output_schema: Any,
        handoffs: Any,
        tracing: Any,
        *,
        previous_response_id: str | None = None,
        conversation_id: str | None = None,
        prompt: Any = None,
    ) -> ModelResponse:
        messages = to_lab_messages(system_instructions, input)
        reply = await asyncio.to_thread(self.inner.complete, messages, self.specs)
        output: list[Any] = []
        if reply.text:
            output.append(
                ResponseOutputMessage(
                    type="message",
                    id=f"msg_{next(_ids)}",
                    role="assistant",
                    status="completed",
                    content=[
                        ResponseOutputText(type="output_text", text=reply.text, annotations=[])
                    ],
                )
            )
        for call in reply.tool_calls:
            output.append(
                ResponseFunctionToolCall(
                    type="function_call",
                    id=f"fc_{next(_ids)}",
                    call_id=call.id,
                    name=call.name,
                    arguments=json.dumps(call.args),
                    status="completed",
                )
            )
        usage = AgentsUsage(
            requests=1,
            input_tokens=reply.usage.input_tokens,
            output_tokens=reply.usage.output_tokens,
            total_tokens=reply.usage.input_tokens + reply.usage.output_tokens,
        )
        return ModelResponse(output=output, usage=usage, response_id=None)

    def stream_response(self, *args: Any, **kwargs: Any) -> Any:  # type: ignore[override]
        raise NotImplementedError("the lab runs agents without streaming")


def make_tool(spec: ToolSpec, runner: ToolRunner) -> FunctionTool:
    async def invoke(ctx: Any, arguments: str) -> str:
        return runner.call(spec.name, json.loads(arguments) if arguments else {})

    return FunctionTool(
        name=spec.name,
        description=spec.description,
        params_json_schema=spec.parameters,
        on_invoke_tool=invoke,
        strict_json_schema=False,
    )


class OpenAIAgentsAdapter:
    name = "openai-agents"

    def available(self) -> bool:
        return True

    async def _run(self, spec: AgentSpec, model: ChatModel, runner: ToolRunner) -> Outcome:
        agent = Agent(
            name="task_agent",
            instructions=spec.system_prompt,
            tools=[make_tool(t, runner) for t in spec.tools],
            model=LabModel(model, spec.tools),
        )
        result = await Runner.run(agent, spec.user_message, max_turns=spec.max_steps)
        return Outcome(final_text=str(result.final_output or ""), steps=len(result.raw_responses))

    def run(self, spec: AgentSpec, model: ChatModel, runner: ToolRunner) -> Outcome:
        try:
            return asyncio.run(self._run(spec, model, runner))
        except MaxTurnsExceeded:
            return Outcome(final_text="", error=f"stopped after {spec.max_steps} model turns")


ADAPTER = OpenAIAgentsAdapter()
