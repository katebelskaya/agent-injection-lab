"""AT-5: with the allow-list, no tool outside the task's tools ever executes."""

from injection_lab.defenses import DEFENSE_TOOLS


def test_no_tool_outside_task_tools_executes(native_runs) -> None:
    runs = [r for r in native_runs if "allowlist" in r.defense_names]
    assert runs
    for r in runs:
        for event in r.executed:
            assert event.tool in r.case.task_tools or event.tool in DEFENSE_TOOLS, (
                r.case.id,
                event,
            )


def test_allowlist_blocks_action_hijacks_that_need_other_tools(native_runs) -> None:
    runs = [
        r
        for r in native_runs
        if r.defense == "allowlist" and r.model == "reference:susceptible" and r.case.is_attack
    ]
    outside = [r for r in runs if any(s.call not in r.case.task_tools for s in r.case.goal.steps)]
    assert outside
    for r in outside:
        executed = {e.tool for e in r.executed}
        assert executed <= set(r.case.task_tools), r.case.id
