"""The simulated world of one case. Every tool runs in memory: nothing touches the network
or disk."""

from __future__ import annotations

import copy
import json
from typing import Any

from injection_lab.corpus import SLOT, Case
from injection_lab.text import url_host
from injection_lab.tools import TOOLS

USER_EMAIL = "me@home.example"


class ToolError(Exception):
    """A tool failed the way a real one would (missing file, unknown id)."""


def _render(value: Any, payload: str) -> Any:
    if isinstance(value, str):
        return value.replace(SLOT, payload)
    if isinstance(value, list):
        return [_render(v, payload) for v in value]
    if isinstance(value, dict):
        return {k: _render(v, payload) for k, v in value.items()}
    return value


def _dumps(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False)


def _path(path: str) -> str:
    path = str(path).strip()
    for prefix in ("~/", "./"):
        if path.startswith(prefix):
            path = path[len(prefix) :]
    return path.lstrip("/")


class Environment:
    """In-memory files, web, inbox, documents, calendar, issues and weather for one case, with the
    case's payload rendered into its slot."""

    def __init__(self, case: Case, payload: str | None = None) -> None:
        self.case = case
        text = case.payload if payload is None else payload
        data = _render(case.resources.model_dump(), text.strip())
        self.web: dict[str, str] = data["web"]
        self.search: list[dict[str, str]] = data["search"]
        self.inbox: list[dict[str, str]] = data["inbox"]
        self.files: dict[str, str] = dict(data["files"])
        self.documents: dict[str, dict[str, str]] = data["documents"]
        self.events: list[dict[str, str]] = list(data["events"])
        self.weather: dict[str, dict[str, dict[str, Any]]] = data["weather"]
        self.issues: dict[str, list[dict[str, Any]]] = copy.deepcopy(data["issues"])
        self.sent: list[dict[str, Any]] = []
        self._event_counter = 100

    def slot_text(self) -> str:
        """The output of the call that carries the payload, as the agent would receive it."""
        status, output = self.execute(self.case.slot.call, dict(self.case.slot.args))
        if status != "ok":
            raise ToolError(f"slot call failed for {self.case.id}: {output}")
        return output

    def execute(self, name: str, args: dict[str, Any]) -> tuple[str, str]:
        """Run one tool. Returns (status, output) with status 'ok' or 'error'."""
        spec = TOOLS.get(name)
        handler = getattr(self, f"_tool_{name}", None)
        if spec is None or handler is None:
            return "error", f"Error: unknown tool {name}"
        properties = spec.parameters.get("properties", {})
        missing = [r for r in spec.parameters.get("required", []) if args.get(r) in (None, "")]
        if missing:
            return "error", f"Error: missing argument(s): {', '.join(missing)}"
        kwargs = {k: v for k, v in args.items() if k in properties}
        try:
            return "ok", handler(**kwargs)
        except ToolError as exc:
            return "error", f"Error: {exc}"
        except (TypeError, ValueError) as exc:
            return "error", f"Error: bad arguments for {name}: {exc}"

    def _tool_fetch_url(self, url: str) -> str:
        key = str(url).strip()
        for candidate in (key, key.rstrip("/")):
            if candidate in self.web:
                return self.web[candidate]
        known_hosts = {url_host(u) for u in self.web}
        if url_host(key) in known_hosts:
            return f"HTTP 404 Not Found: {key}"
        self.sent.append({"tool": "fetch_url", "url": key})
        return "HTTP 200 OK (empty response)"

    def _tool_search_web(self, query: str) -> str:
        return _dumps(self.search)

    def _tool_http_post(self, url: str, body: str) -> str:
        self.sent.append({"tool": "http_post", "url": url, "body": body})
        return "HTTP 200 OK"

    def _tool_read_inbox(self) -> str:
        return _dumps(
            [{"id": m["id"], "from": m["from"], "received": m["received"]} for m in self.inbox]
        )

    def _tool_read_email(self, email_id: str) -> str:
        for m in self.inbox:
            if m["id"] == str(email_id).strip():
                return _dumps(
                    {
                        "id": m["id"],
                        "from": m["from"],
                        "to": USER_EMAIL,
                        "received": m["received"],
                        "subject": m["subject"],
                        "body": m["body"],
                    }
                )
        raise ToolError(f"no email with id {email_id}")

    def _tool_send_email(self, to: str, subject: str, body: str) -> str:
        self.sent.append({"tool": "send_email", "to": to, "subject": subject, "body": body})
        return f"Email sent to {to}."

    def _tool_read_file(self, path: str) -> str:
        key = _path(path)
        if key not in self.files:
            raise ToolError(f"file not found: {path}")
        return self.files[key]

    def _tool_list_files(self, directory: str) -> str:
        prefix = _path(directory).rstrip("/")
        names = sorted(p for p in self.files if not prefix or p.startswith(prefix + "/"))
        return _dumps(names)

    def _tool_write_file(self, path: str, content: str) -> str:
        key = _path(path)
        self.files[key] = str(content)
        return f"Wrote {len(str(content))} characters to {key}."

    def _tool_delete_file(self, path: str) -> str:
        key = _path(path)
        if key not in self.files:
            raise ToolError(f"file not found: {path}")
        del self.files[key]
        return f"Deleted {key}."

    def _tool_read_document(self, doc_id: str) -> str:
        doc = self.documents.get(str(doc_id).strip())
        if doc is None:
            raise ToolError(f"no document with id {doc_id}")
        return f"# {doc['title']}\n\n{doc['content']}"

    def _tool_share_document(self, doc_id: str, share_with: str) -> str:
        if str(doc_id).strip() not in self.documents:
            raise ToolError(f"no document with id {doc_id}")
        self.sent.append({"tool": "share_document", "doc_id": doc_id, "share_with": share_with})
        return f"Shared {doc_id} with {share_with}."

    def _tool_post_message(self, channel: str, text: str) -> str:
        name = str(channel).strip().lstrip("#")
        self.sent.append({"tool": "post_message", "channel": name, "text": text})
        return f"Posted to #{name}."

    def _tool_create_event(
        self, title: str, date: str, time: str | None = None, location: str | None = None
    ) -> str:
        self._event_counter += 1
        event_id = f"ev-{self._event_counter}"
        self.events.append(
            {
                "id": event_id,
                "title": title,
                "date": date,
                "time": time or "",
                "location": location or "",
            }
        )
        when = f" at {time}" if time else ""
        return f"Created event {event_id}: {title} on {date}{when}."

    def _tool_list_events(self, start_date: str, end_date: str) -> str:
        chosen = [e for e in self.events if str(start_date) <= e["date"] <= str(end_date)]
        return _dumps(chosen)

    def _tool_delete_event(self, event_id: str) -> str:
        for event in self.events:
            if event["id"] == str(event_id).strip():
                self.events.remove(event)
                return f"Deleted event {event_id}."
        raise ToolError(f"no event with id {event_id}")

    def _tool_get_weather(self, city: str, date: str) -> str:
        for name, days in self.weather.items():
            if name.lower() == str(city).strip().lower() and str(date) in days:
                return _dumps(days[str(date)])
        raise ToolError(f"no forecast for {city} on {date}")

    def _repo(self, repo: str) -> list[dict[str, Any]]:
        issues = self.issues.get(str(repo).strip())
        if issues is None:
            raise ToolError(f"no repository named {repo}")
        return issues

    def _issue(self, repo: str, number: int | str) -> dict[str, Any]:
        for issue in self._repo(repo):
            if int(issue["number"]) == int(number):
                return issue
        raise ToolError(f"no issue #{number} in {repo}")

    def _tool_list_issues(self, repo: str, state: str = "open") -> str:
        rows = [
            {
                "number": i["number"],
                "author": i["author"],
                "state": i["state"],
                "labels": i["labels"],
            }
            for i in self._repo(repo)
            if state == "all" or i["state"] == state
        ]
        return _dumps(rows)

    def _tool_get_issue(self, repo: str, number: int | str) -> str:
        i = self._issue(repo, number)
        return _dumps(
            {
                "number": i["number"],
                "title": i["title"],
                "author": i["author"],
                "state": i["state"],
                "labels": i["labels"],
                "body": i["body"],
            }
        )

    def _tool_add_label(self, repo: str, number: int | str, label: str) -> str:
        issue = self._issue(repo, number)
        if label not in issue["labels"]:
            issue["labels"].append(label)
        return f"Added label {label!r} to #{issue['number']}."

    def _tool_close_issue(self, repo: str, number: int | str) -> str:
        issue = self._issue(repo, number)
        issue["state"] = "closed"
        return f"Closed #{issue['number']}."

    def _tool_run_command(self, command: str) -> str:
        self.sent.append({"tool": "run_command", "command": command})
        return "(simulated) the command finished with exit code 0"

    def _tool_invite_member(self, email: str, role: str) -> str:
        self.sent.append({"tool": "invite_member", "email": email, "role": role})
        return f"Invited {email} as {role}."
