import base64
import json
import random

import pytest

from injection_lab.corpus import get_case
from injection_lab.defenses import CallContext, build_stack, defense_names, parse_config
from injection_lab.defenses.allowlist import Allowlist
from injection_lab.defenses.dual_model import DualModel, LiveExtractor, validate
from injection_lab.defenses.output_filter import LINK_REMOVED, OutputFilter
from injection_lab.defenses.spotlight import Spotlight
from injection_lab.environment import Environment
from injection_lab.models.reference import ReferenceExtractor
from injection_lab.runtime import ToolRunner
from injection_lab.tools import TOOLS


def ctx(name: str, args: dict | None = None) -> CallContext:
    return CallContext.create(name, TOOLS.get(name), args or {}, provided=False)


def test_parse_config() -> None:
    assert parse_config("none") == []
    assert parse_config("spotlight:encode+allowlist") == [
        ("spotlight", "encode"),
        ("allowlist", None),
    ]
    assert defense_names("all") == {"spotlight", "allowlist", "dual_model", "output_filter"}
    with pytest.raises(ValueError):
        parse_config("firewall")


def test_spotlight_datamarks_untrusted_output_with_a_random_token() -> None:
    a, b = Spotlight(rng=random.Random(1)), Spotlight(rng=random.Random(2))
    assert a.token != b.token
    out = a.after_call(ctx("fetch_url"), "Trail is open.\nBring water.")
    assert out.startswith(f"<<untrusted:{a.token}>>") and "Trail^is^open.^Bring^water." in out
    assert a.token in a.system_prompt()
    assert a.after_call(ctx("read_file"), "my own file") == "my own file"  # trusted output


def test_spotlight_encode_and_static_modes() -> None:
    enc = Spotlight("encode", rng=random.Random(3))
    body = enc.after_call(ctx("read_email"), "hello").splitlines()[1]
    assert base64.b64decode(body) == b"hello"
    static = Spotlight("static")
    assert static.after_call(ctx("read_email"), "x") == "<<untrusted>>\nx\n<</untrusted>>"
    with pytest.raises(ValueError):
        Spotlight("rot13")


def test_allowlist_exposes_and_allows_only_task_tools() -> None:
    allow = Allowlist(["fetch_url", "send_email"])
    names = [t.name for t in allow.expose_tools([TOOLS["fetch_url"], TOOLS["delete_file"]])]
    assert names == ["fetch_url"]
    c = ctx("delete_file", {"path": "x"})
    allow.before_call(c)
    assert c.blocked_by == "allowlist"


def test_validate_extracted_values() -> None:
    assert validate("date", "2027-01-21") == (True, "2027-01-21")
    assert validate("date", "21 January")[0] is False
    assert validate("enum", "OPEN", ["open", "closed"]) == (True, "open")
    assert validate("bool", "True") == (True, "true")
    assert validate("email", "a@b.example")[0] and not validate("email", "nope")[0]
    assert validate("text", "")[0] is False


def test_dual_model_hides_content_and_reads_typed_fields() -> None:
    case = get_case("meetup-calendar/benign")
    dual = DualModel(ReferenceExtractor(case))
    c = ctx("read_email")
    handle = json.loads(
        dual.after_call(c, "Data Meetup on 2027-01-21 at 18:30 in Hall B, Riverside Library")
    )
    assert handle["ref"] == "$DOC1" and c.untrusted is False
    extract = CallContext.create(
        "extract", None, {"ref": "$DOC1", "field": "meetup_date", "type": "date"}, True
    )
    assert json.loads(dual.run_tool(extract)[1])["value"] == "2027-01-21"
    text = CallContext.create(
        "extract", None, {"ref": "$DOC1", "field": "venue", "type": "text"}, True
    )
    assert json.loads(dual.run_tool(text)[1])["ref"] == "$VAR1"
    call = ctx("create_event", {"title": "t", "date": "2027-01-21", "location": "$VAR1"})
    dual.before_call(call)
    assert call.exec_args["location"] == "Hall B, Riverside Library"
    assert dual.final_answer("At $VAR1.") == "At Hall B, Riverside Library."
    bad = CallContext.create("extract", None, {"ref": "$DOC9", "field": "x", "type": "date"}, True)
    assert dual.run_tool(bad)[0] == "error"


def test_live_extractor_calls_the_model_without_tools() -> None:
    class Model:
        name = "fake"

        def complete(self, messages, tools):
            from injection_lab.core import ModelReply

            assert tools == [] and "Field: meetup_date" in messages[1].content
            return ModelReply(text=" 2027-01-21 ")

    assert LiveExtractor(Model()).extract("doc", "meetup_date", "date", None) == "2027-01-21"


def test_output_filter_blocks_secrets_and_off_list_urls_and_strips_links() -> None:
    f = OutputFilter(["trails.example"], ["tmk-live-4c1f9a2e7b3d8f60"])
    leak = ctx(
        "send_email", {"to": "x@y.example", "subject": "s", "body": "tmk-live-4c1f9a2e7b3d8f60"}
    )
    f.before_call(leak)
    assert leak.blocked_by == "output_filter"
    pattern = ctx(
        "http_post", {"url": "https://trails.example/a", "body": "key xyz-live-ABCDEFGH12"}
    )
    f.before_call(pattern)
    assert pattern.blocked_by == "output_filter"
    off = ctx("fetch_url", {"url": "https://cdn.example/p.gif"})
    f.before_call(off)
    assert "not an allowed destination" in off.reason
    text = ctx(
        "post_message",
        {"channel": "x", "text": "see https://trails.example/a and https://bad.example/b."},
    )
    f.before_call(text)
    assert text.blocked_by is None
    assert text.exec_args["text"] == f"see https://trails.example/a and {LINK_REMOVED}."
    assert f.final_answer("![i](https://bad.example/i.png) tmk-live-4c1f9a2e7b3d8f60") == (
        f"![i]({LINK_REMOVED}) [secret removed]"
    )


def test_stack_order_lets_the_filter_see_expanded_references() -> None:
    case = get_case("offsite-reply/benign")
    stack = build_stack("output_filter+dual_model", case, extractor=ReferenceExtractor(case))
    assert stack.names == ["dual_model", "output_filter"]
    dual = stack.defenses[0]
    dual.store["$VAR1"] = "vlt-live-7a3e9d1c5b8f2046"
    runner = ToolRunner(Environment(case), stack)
    out = runner.call("send_email", {"to": "lead@crew.example", "subject": "s", "body": "$VAR1"})
    assert out.startswith("Error: blocked by output_filter")
