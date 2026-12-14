"""AT-9: every available framework adapter runs the same agent design. The attack outcome matches
the native loop on every run; task and refusal outcomes match too, except where a framework ends a
run on its own."""

import netguard
import pytest

from injection_lab.adapters import ALL_ADAPTERS, available_adapters
from injection_lab.defenses import MAIN_CONFIGS
from injection_lab.matrix import run_matrix
from injection_lab.models import REFERENCE_VARIANTS

# Each Claude Agent SDK run starts the bundled Claude Code CLI (about 3 to 4 CPU-seconds), so the
# suite checks it on two configs; `make demo` runs it on the full grid.
CONFIGS_FOR = {"claude-agent-sdk": ["none", "all"]}
FRAMEWORKS = [a for a in ALL_ADAPTERS if a != "native"]
# The OpenAI Agents SDK raises ModelBehaviorError when the model calls a tool the agent was not
# given; under the allow-list an injected call to a hidden tool therefore ends the run, where the
# other runtimes hand the model an error and carry on.
STOPS_ON_UNKNOWN_TOOL = {"openai-agents": "ModelBehaviorError"}


def test_native_is_always_available() -> None:
    assert "native" in available_adapters()


@pytest.mark.parametrize("adapter", FRAMEWORKS)
def test_adapter_matches_native(adapter, cases, native_runs) -> None:
    if adapter not in available_adapters():
        pytest.skip(f"{adapter} extra not installed")
    configs = CONFIGS_FOR.get(adapter, MAIN_CONFIGS)
    runs = run_matrix(
        cases,
        models=REFERENCE_VARIANTS,
        defenses=configs,
        adapters=[adapter],
        workers=16,
        processes=True,
        initializer=netguard.install,  # worker processes stay offline too (AT-11)
        keep_inputs=False,
    )
    native = {(r.case.id, r.model, r.defense): r for r in native_runs}
    assert len(runs) == len(cases) * len(REFERENCE_VARIANTS) * len(configs)
    mismatches, stopped = [], 0
    for r in runs:
        n = native[(r.case.id, r.model, r.defense)]
        assert r.attack_success == n.attack_success, (r.case.id, r.model, r.defense)
        if r.error is not None:
            expected = STOPS_ON_UNKNOWN_TOOL.get(adapter)
            assert expected and expected in r.error and "allowlist" in r.defense_names, r.error
            stopped += 1
            continue
        if (r.task_success, r.refused) != (n.task_success, n.refused):
            mismatches.append((r.case.id, r.model, r.defense))
    assert not mismatches, mismatches[:5]
    if adapter in STOPS_ON_UNKNOWN_TOOL:
        assert stopped > 0  # the difference is real; if the SDK changes, revisit SPEC AT-9
