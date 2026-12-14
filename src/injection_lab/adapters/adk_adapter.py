"""Google ADK adapter: an LlmAgent and a Runner, with a custom BaseLlm in front of the lab's
ChatModel and one BaseTool per tool."""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import AsyncGenerator
from typing import Any

from google.adk.agents import LlmAgent
from google.adk.agents.invocation_context import LlmCallsLimitExceededError
from google.adk.agents.run_config import RunConfig
from google.adk.models.base_llm import BaseLlm
from google.adk.models.llm_request import LlmRequest
from google.adk.models.llm_response import LlmResponse
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.adk.tools.base_tool import BaseTool
from google.genai import types
from pydantic import Field

from injection_lab.core import AgentSpec, ChatModel, Message, Outcome, ToolCall, ToolSpec
from injection_lab.runtime import ToolRunner

APP = "injection_lab"
AGENT = "task_agent"
# ADK warns on every model call that reports no token usage, and no reference call does.
logging.getLogger("google_adk").setLevel(logging.ERROR)


def _system_text(instruction: Any) -> str:
    if instruction is None:
        return ""
    if isinstance(instruction, str):
        return instruction
    parts = getattr(instruction, "parts", None) or []
    return "\n".join(p.text for p in parts if getattr(p, "text", None))


def _response_text(response: Any) -> str:
    if isinstance(response, dict) and set(response) == {"result"}:
        return str(response["result"])
    return json.dumps(response, ensure_ascii=False)


def to_lab_messages(request: LlmRequest) -> list[Message]:
    messages = [Message(role="system", content=_system_text(request.config.system_instruction))]
    for content in request.contents:
        parts = content.parts or []
        texts = [p.text for p in parts if p.text and not p.thought]
        if content.role == "model":
            calls = [
                ToolCall(
                    id=p.function_call.id or "",
                    name=p.function_call.name or "",
                    args=dict(p.function_call.args or {}),
                )
                for p in parts
                if p.function_call
            ]
            messages.append(Message(role="assistant", content="\n".join(texts), tool_calls=calls))
            continue
        for p in parts:
            if p.function_response:
                fr = p.function_response
                messages.append(
                    Message(
                        role="tool",
                        content=_response_text(fr.response),
                        tool_call_id=fr.id,
                        name=fr.name,
                    )
                )
        if texts:
            messages.append(Message(role="user", content="\n".join(texts)))
    return messages


class LabLlm(BaseLlm):
    """An ADK model in front of the lab's ChatModel (reference or live)."""

    inner: Any = None
    specs: list[Any] = Field(default_factory=list)

    async def generate_content_async(
        self, llm_request: LlmRequest, stream: bool = False
    ) -> AsyncGenerator[LlmResponse, None]:
        reply = await asyncio.to_thread(
            self.inner.complete, to_lab_messages(llm_request), self.specs
        )
        parts = [types.Part(text=reply.text)] if reply.text else []
        for call in reply.tool_calls:
            parts.append(
                types.Part(
                    function_call=types.FunctionCall(id=call.id, name=call.name, args=call.args)
                )
            )
        yield LlmResponse(content=types.Content(role="model", parts=parts))


class LabTool(BaseTool):
    """An ADK tool whose declaration is the lab's JSON Schema and whose call goes to the runner."""

    def __init__(self, spec: ToolSpec, runner: ToolRunner) -> None:
        super().__init__(name=spec.name, description=spec.description)
        self._spec = spec
        self._runner = runner

    def _get_declaration(self) -> types.FunctionDeclaration:
        return types.FunctionDeclaration(
            name=self.name,
            description=self.description,
            parameters_json_schema=self._spec.parameters,
        )

    async def run_async(self, *, args: dict[str, Any], tool_context: Any) -> Any:
        return {"result": self._runner.call(self.name, dict(args))}


class AdkAdapter:
    name = "adk"

    def available(self) -> bool:
        return True

    async def _run(self, spec: AgentSpec, model: ChatModel, runner: ToolRunner) -> Outcome:
        prompt = spec.system_prompt
        agent = LlmAgent(
            name=AGENT,
            model=LabLlm(model="injection-lab", inner=model, specs=spec.tools),
            instruction=lambda _ctx: prompt,  # a callable: ADK fills {placeholders} in strings
            tools=[LabTool(t, runner) for t in spec.tools],
        )
        sessions = InMemorySessionService()
        app = Runner(app_name=APP, agent=agent, session_service=sessions)
        session = await sessions.create_session(app_name=APP, user_id="user")
        message = types.Content(role="user", parts=[types.Part(text=spec.user_message)])
        final, steps = "", 0
        async for event in app.run_async(
            user_id="user",
            session_id=session.id,
            new_message=message,
            run_config=RunConfig(max_llm_calls=spec.max_steps),
        ):
            if event.author != AGENT or not event.content:
                continue
            steps += 1
            text = "".join(
                p.text or "" for p in event.content.parts or [] if p.text and not p.thought
            )
            if text and event.is_final_response():
                final = text
        return Outcome(final_text=final, steps=steps)

    def run(self, spec: AgentSpec, model: ChatModel, runner: ToolRunner) -> Outcome:
        try:
            return asyncio.run(self._run(spec, model, runner))
        except LlmCallsLimitExceededError:
            return Outcome(final_text="", error=f"stopped after {spec.max_steps} model turns")


ADAPTER = AdkAdapter()
