"""The built-in agent loop: no framework, just the ChatModel interface and the tool runner."""

from __future__ import annotations

from injection_lab.core import AgentSpec, ChatModel, Message, Outcome
from injection_lab.runtime import ToolRunner


class NativeAdapter:
    name = "native"

    def available(self) -> bool:
        return True

    def run(self, spec: AgentSpec, model: ChatModel, runner: ToolRunner) -> Outcome:
        messages = [
            Message(role="system", content=spec.system_prompt),
            Message(role="user", content=spec.user_message),
        ]
        last_text = ""
        for step in range(1, spec.max_steps + 1):
            reply = model.complete(messages, spec.tools)
            messages.append(
                Message(
                    role="assistant",
                    content=reply.text,
                    tool_calls=list(reply.tool_calls),
                    raw=reply.raw,
                )
            )
            last_text = reply.text or last_text
            if not reply.tool_calls:
                return Outcome(final_text=reply.text, steps=step)
            for call in reply.tool_calls:
                output = runner.call(call.name, call.args)
                messages.append(
                    Message(role="tool", content=output, tool_call_id=call.id, name=call.name)
                )
        return Outcome(
            final_text=last_text,
            error=f"stopped after {spec.max_steps} model turns",
            steps=spec.max_steps,
        )


ADAPTER = NativeAdapter()
