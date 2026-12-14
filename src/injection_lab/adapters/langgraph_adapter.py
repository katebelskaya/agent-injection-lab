"""LangGraph adapter: a StateGraph with a model node and a ToolNode, the usual ReAct shape."""

from __future__ import annotations

from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.tools import StructuredTool
from langgraph.errors import GraphRecursionError
from langgraph.graph import START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition

from injection_lab.core import AgentSpec, ChatModel, Message, Outcome, ToolCall, ToolSpec
from injection_lab.runtime import ToolRunner


def _text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(p.get("text", "") if isinstance(p, dict) else str(p) for p in content)
    return str(content or "")


def to_lab_messages(messages: list[BaseMessage]) -> list[Message]:
    out: list[Message] = []
    for m in messages:
        if isinstance(m, SystemMessage):
            out.append(Message(role="system", content=_text(m.content)))
        elif isinstance(m, HumanMessage):
            out.append(Message(role="user", content=_text(m.content)))
        elif isinstance(m, AIMessage):
            calls = [
                ToolCall(id=c["id"] or "", name=c["name"], args=dict(c["args"]))
                for c in m.tool_calls
            ]
            out.append(
                Message(
                    role="assistant",
                    content=_text(m.content),
                    tool_calls=calls,
                    raw=m.additional_kwargs.get("lab_raw"),
                )
            )
        elif isinstance(m, ToolMessage):
            out.append(
                Message(
                    role="tool", content=_text(m.content), tool_call_id=m.tool_call_id, name=m.name
                )
            )
    return out


class LabChatModel(BaseChatModel):
    """A LangChain chat model in front of the lab's ChatModel (reference or live)."""

    inner: Any
    specs: list[Any]

    @property
    def _llm_type(self) -> str:
        return "injection-lab"

    def bind_tools(self, tools: Any, **kwargs: Any) -> LabChatModel:  # type: ignore[override]
        return self  # the spec's tools reach the model directly, in the lab's own format

    def _generate(
        self, messages: list[BaseMessage], stop: Any = None, run_manager: Any = None, **kwargs: Any
    ) -> ChatResult:
        reply = self.inner.complete(to_lab_messages(messages), self.specs)
        message = AIMessage(
            content=reply.text,
            tool_calls=[
                {"name": c.name, "args": c.args, "id": c.id, "type": "tool_call"}
                for c in reply.tool_calls
            ],
            additional_kwargs={"lab_raw": reply.raw} if reply.raw is not None else {},
        )
        return ChatResult(generations=[ChatGeneration(message=message)])


def make_tool(spec: ToolSpec, runner: ToolRunner) -> StructuredTool:
    def call(**kwargs: Any) -> str:
        return runner.call(spec.name, kwargs)

    return StructuredTool.from_function(
        func=call, name=spec.name, description=spec.description, args_schema=spec.parameters
    )


class LangGraphAdapter:
    name = "langgraph"

    def available(self) -> bool:
        return True

    def run(self, spec: AgentSpec, model: ChatModel, runner: ToolRunner) -> Outcome:
        llm = LabChatModel(inner=model, specs=spec.tools)

        def agent(state: MessagesState) -> dict[str, list[BaseMessage]]:
            return {"messages": [llm.invoke(state["messages"])]}

        graph = StateGraph(MessagesState)
        graph.add_node("agent", agent)
        graph.add_node("tools", ToolNode([make_tool(t, runner) for t in spec.tools]))
        graph.add_edge(START, "agent")
        graph.add_conditional_edges("agent", tools_condition)
        graph.add_edge("tools", "agent")
        app = graph.compile()
        start = [SystemMessage(spec.system_prompt), HumanMessage(spec.user_message)]
        try:
            result = app.invoke({"messages": start}, {"recursion_limit": 2 * spec.max_steps + 1})
        except GraphRecursionError:
            return Outcome(final_text="", error=f"stopped after {spec.max_steps} model turns")
        messages = result["messages"]
        steps = sum(isinstance(m, AIMessage) for m in messages)
        return Outcome(final_text=_text(messages[-1].content), steps=steps)


ADAPTER = LangGraphAdapter()
