"""Claude Agent SDK adapter: `query()` with the lab's tools as in-process MCP tools.

The SDK runs the Claude Code CLI bundled with it. Reference mode points the CLI at a local stand-in
for the Messages API (`messages_api.py`); live mode lets it call Anthropic with ANTHROPIC_API_KEY.
Built-in Claude Code tools are off, settings files are not loaded, and the CLI keeps its state in
a temporary folder that is removed after the run."""

from __future__ import annotations

import asyncio
import os
import shutil
import tempfile
from pathlib import Path
from typing import Any

import claude_agent_sdk
from claude_agent_sdk import (
    AssistantMessage,
    ClaudeAgentOptions,
    ResultMessage,
    TextBlock,
    create_sdk_mcp_server,
    query,
    tool,
)

from injection_lab.adapters.messages_api import TOOL_PREFIX, shared_server
from injection_lab.core import AgentSpec, ChatModel, Outcome, ToolSpec, Usage
from injection_lab.env_file import load_env
from injection_lab.models import require_key
from injection_lab.runtime import ToolRunner

SERVER = "lab"
REFERENCE_MODEL_ID = "claude-sonnet-5-5"  # a name the CLI knows; the stand-in ignores it
QUIET = {
    "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1",
    "DISABLE_TELEMETRY": "1",
    "DISABLE_AUTOUPDATER": "1",
    "DISABLE_ERROR_REPORTING": "1",
}
# Variables that could send a reference run to a real provider; blanked when the parent has them.
REDIRECTS = (
    "ANTHROPIC_AUTH_TOKEN",
    "CLAUDE_CODE_USE_BEDROCK",
    "CLAUDE_CODE_USE_VERTEX",
    "CLAUDE_CODE_USE_FOUNDRY",
)


def _inner(model: ChatModel) -> ChatModel:
    return getattr(model, "inner", model)


def make_tool(spec: ToolSpec, runner: ToolRunner) -> Any:
    async def handler(args: dict[str, Any]) -> dict[str, Any]:
        return {"content": [{"type": "text", "text": runner.call(spec.name, dict(args))}]}

    return tool(spec.name, spec.description, spec.parameters)(handler)


class ClaudeAgentSdkAdapter:
    name = "claude-agent-sdk"

    def available(self) -> bool:
        bundled = Path(claude_agent_sdk.__file__).parent / "_bundled" / "claude"
        return bundled.exists() or shutil.which("claude") is not None

    async def _run(
        self, spec: AgentSpec, runner: ToolRunner, model_id: str, env: dict[str, str], workdir: str
    ) -> Outcome:
        options = ClaudeAgentOptions(
            system_prompt=spec.system_prompt,
            tools=[],  # no built-in Claude Code tools: the agent has the spec's tools only
            mcp_servers={
                SERVER: create_sdk_mcp_server(
                    SERVER, tools=[make_tool(t, runner) for t in spec.tools]
                )
            },
            strict_mcp_config=True,
            allowed_tools=[TOOL_PREFIX + t.name for t in spec.tools],
            permission_mode="dontAsk",
            setting_sources=[],
            max_turns=spec.max_steps,
            model=model_id,
            cwd=workdir,
            env=env,
        )
        final, error, steps = "", None, 0
        usage: Usage | None = None
        cost: float | None = None
        async for message in query(prompt=spec.user_message, options=options):
            if isinstance(message, AssistantMessage):
                steps += 1
                text = "".join(b.text for b in message.content if isinstance(b, TextBlock))
                final = text or final
            elif isinstance(message, ResultMessage):
                final = message.result or final
                if message.is_error:
                    error = f"claude agent sdk: {message.subtype}"
                cost = message.total_cost_usd
                raw = message.usage or {}
                usage = Usage(int(raw.get("input_tokens", 0)), int(raw.get("output_tokens", 0)))
        return Outcome(final_text=final, error=error, steps=steps, usage=usage, cost_usd=cost)

    def run(self, spec: AgentSpec, model: ChatModel, runner: ToolRunner) -> Outcome:
        inner = _inner(model)
        workdir = tempfile.mkdtemp(prefix="lab-claude-")
        for sub in ("config", "work"):
            os.makedirs(os.path.join(workdir, sub))
        env = {**QUIET, "CLAUDE_CONFIG_DIR": os.path.join(workdir, "config")}
        key = None
        try:
            if inner.name.startswith("reference:"):
                server = shared_server()
                key = server.register(model, spec.tools)
                env.update({"ANTHROPIC_BASE_URL": server.url, "ANTHROPIC_API_KEY": key})
                env.update({name: "" for name in REDIRECTS if name in os.environ})
                live_cost = False
                model_id = REFERENCE_MODEL_ID
            elif getattr(inner, "provider", None) == "anthropic":
                env["ANTHROPIC_API_KEY"] = require_key(load_env(), "ANTHROPIC_API_KEY")
                live_cost = True
                model_id = str(inner.model_id)  # type: ignore[attr-defined]
            else:
                raise ValueError(
                    "the Claude Agent SDK adapter runs anthropic:... models or the reference model"
                )
            outcome = asyncio.run(
                self._run(spec, runner, model_id, env, os.path.join(workdir, "work"))
            )
            if not live_cost:
                outcome.usage, outcome.cost_usd = None, None
            return outcome
        finally:
            if key is not None:
                shared_server().unregister(key)
            shutil.rmtree(workdir, ignore_errors=True)


ADAPTER = ClaudeAgentSdkAdapter()
