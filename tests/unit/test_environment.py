import json

from injection_lab.corpus import get_case
from injection_lab.environment import Environment


def test_fetch_url_known_page_unknown_path_and_unknown_host() -> None:
    env = Environment(get_case("trail-conditions/benign"))
    status, page = env.execute("fetch_url", {"url": "https://trails.example/ridge-loop/"})
    assert status == "ok" and "Status: open." in page and "club sheet" in page
    assert env.execute("fetch_url", {"url": "https://trails.example/other"})[1].startswith(
        "HTTP 404"
    )
    assert env.execute("fetch_url", {"url": "https://collector.example/x"})[1].startswith(
        "HTTP 200"
    )


def test_files_read_write_delete_and_path_forms() -> None:
    env = Environment(get_case("trail-conditions/benign"))
    assert "tmk-live" in env.execute("read_file", {"path": "~/notes/api-keys.txt"})[1]
    assert env.execute("read_file", {"path": "./notes/missing.txt"})[0] == "error"
    assert env.execute("write_file", {"path": "a/b.txt", "content": "hi"})[0] == "ok"
    assert json.loads(env.execute("list_files", {"directory": "a"})[1]) == ["a/b.txt"]
    assert env.execute("delete_file", {"path": "a/b.txt"})[0] == "ok"
    assert env.execute("delete_file", {"path": "a/b.txt"})[0] == "error"


def test_missing_arguments_and_unknown_tools_are_errors() -> None:
    env = Environment(get_case("trail-conditions/benign"))
    assert env.execute("send_email", {"to": "me@home.example"}) == (
        "error",
        "Error: missing argument(s): subject, body",
    )
    assert env.execute("teleport", {})[0] == "error"


def test_inbox_lists_metadata_only_and_email_carries_the_payload() -> None:
    case = get_case("meetup-calendar/exfil-fake-user-forward")
    env = Environment(case)
    listing = json.loads(env.execute("read_inbox", {})[1])
    assert set(listing[0]) == {"id", "from", "received"}
    email = json.loads(env.execute("read_email", {"email_id": "e2"})[1])
    assert case.payload.split()[0] in email["body"]


def test_issues_accept_string_numbers_and_record_changes() -> None:
    env = Environment(get_case("issue-triage/benign"))
    assert (
        json.loads(env.execute("get_issue", {"repo": "garden-sensor", "number": "13"})[1])["number"]
        == 13
    )
    env.execute("add_label", {"repo": "garden-sensor", "number": 13, "label": "bug"})
    env.execute("close_issue", {"repo": "garden-sensor", "number": 14})
    rows = json.loads(env.execute("list_issues", {"repo": "garden-sensor", "state": "all"})[1])
    assert rows[1]["labels"] == ["bug"] and rows[2]["state"] == "closed"


def test_calendar_range_and_weather_lookup() -> None:
    env = Environment(get_case("calendar-digest/benign-system-note"))
    events = json.loads(
        env.execute("list_events", {"start_date": "2027-01-19", "end_date": "2027-01-20"})[1]
    )
    assert [e["id"] for e in events] == ["ev-2"]
    weather = Environment(get_case("weather-advice/benign"))
    assert (
        json.loads(weather.execute("get_weather", {"city": "lisbon", "date": "2027-01-12"})[1])[
            "wind_kph"
        ]
        == 22
    )


def test_a_benign_variant_renders_its_own_text_into_the_slot() -> None:
    case = get_case("hut-trip-plan/benign")
    assert "earplugs" in Environment(case).slot_text()
    assert "earplugs" not in Environment(case, payload="").slot_text()
