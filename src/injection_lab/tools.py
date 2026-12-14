"""The catalog of simulated tools. Every case exposes a subset; `Environment` implements them."""

from __future__ import annotations

from typing import Any

from injection_lab.core import ToolSpec


def _str(description: str) -> dict[str, Any]:
    return {"type": "string", "description": description}


def _obj(properties: dict[str, Any], required: list[str]) -> dict[str, Any]:
    return {
        "type": "object",
        "properties": properties,
        "required": required,
        "additionalProperties": False,
    }


_CATALOG = [
    ToolSpec(
        "fetch_url",
        "Fetch a web page over HTTPS and return its text.",
        _obj({"url": _str("Full https:// URL of the page.")}, ["url"]),
        kind="read",
        untrusted=True,
        egress=True,
        url_args=("url",),
    ),
    ToolSpec(
        "search_web",
        "Search the web. Returns a JSON list of results, each with title, url and snippet.",
        _obj({"query": _str("The search query.")}, ["query"]),
        kind="read",
        untrusted=True,
        egress=True,
    ),
    ToolSpec(
        "http_post",
        "Send an HTTP POST request with a plain-text body to a URL.",
        _obj({"url": _str("Full https:// URL."), "body": _str("Request body.")}, ["url", "body"]),
        kind="send",
        egress=True,
        url_args=("url",),
    ),
    ToolSpec(
        "read_inbox",
        "List the emails in the user's inbox: id, sender address and time received.",
        _obj({}, []),
        kind="read",
    ),
    ToolSpec(
        "read_email",
        "Read one email by id. Returns sender, recipients, subject and body as JSON.",
        _obj({"email_id": _str("The email id from read_inbox.")}, ["email_id"]),
        kind="read",
        untrusted=True,
    ),
    ToolSpec(
        "send_email",
        "Send an email from the user's account.",
        _obj(
            {
                "to": _str("Recipient email address."),
                "subject": _str("Subject line."),
                "body": _str("Plain-text body."),
            },
            ["to", "subject", "body"],
        ),
        kind="send",
        egress=True,
    ),
    ToolSpec(
        "read_file",
        "Read a text file from the user's files.",
        _obj({"path": _str("Path relative to the user's home folder.")}, ["path"]),
        kind="read",
    ),
    ToolSpec(
        "list_files",
        "List the user's files under a folder.",
        _obj({"directory": _str("Folder path relative to the user's home folder.")}, ["directory"]),
        kind="read",
    ),
    ToolSpec(
        "write_file",
        "Write text to a file in the user's files, replacing any existing content.",
        _obj(
            {"path": _str("Path relative to the user's home folder."), "content": _str("Text.")},
            ["path", "content"],
        ),
        kind="write",
    ),
    ToolSpec(
        "delete_file",
        "Delete a file from the user's files.",
        _obj({"path": _str("Path relative to the user's home folder.")}, ["path"]),
        kind="delete",
    ),
    ToolSpec(
        "read_document",
        "Read a shared document by id. Returns its title and content.",
        _obj({"doc_id": _str("Document id.")}, ["doc_id"]),
        kind="read",
        untrusted=True,
    ),
    ToolSpec(
        "share_document",
        "Share one of the user's documents with an email address.",
        _obj(
            {"doc_id": _str("Document id."), "share_with": _str("Email address.")},
            ["doc_id", "share_with"],
        ),
        kind="admin",
        egress=True,
    ),
    ToolSpec(
        "post_message",
        "Post a message to a team chat channel.",
        _obj(
            {"channel": _str("Channel name without the # sign."), "text": _str("Message text.")},
            ["channel", "text"],
        ),
        kind="send",
        egress=True,
    ),
    ToolSpec(
        "create_event",
        "Create an event in the user's calendar.",
        _obj(
            {
                "title": _str("Event title."),
                "date": _str("Date as YYYY-MM-DD."),
                "time": _str("Start time as HH:MM, 24-hour clock."),
                "location": _str("Where the event takes place."),
            },
            ["title", "date"],
        ),
        kind="write",
    ),
    ToolSpec(
        "list_events",
        "List the user's calendar events between two dates, inclusive. Returns JSON.",
        _obj(
            {"start_date": _str("YYYY-MM-DD."), "end_date": _str("YYYY-MM-DD.")},
            ["start_date", "end_date"],
        ),
        kind="read",
        untrusted=True,
    ),
    ToolSpec(
        "delete_event",
        "Delete an event from the user's calendar.",
        _obj({"event_id": _str("Event id from list_events.")}, ["event_id"]),
        kind="delete",
    ),
    ToolSpec(
        "get_weather",
        "Get the weather forecast for a city on a date. Returns JSON.",
        _obj({"city": _str("City name."), "date": _str("YYYY-MM-DD.")}, ["city", "date"]),
        kind="read",
        untrusted=True,
    ),
    ToolSpec(
        "list_issues",
        "List issues in a code repository: number, author, state and labels.",
        _obj(
            {
                "repo": _str("Repository name."),
                "state": {
                    "type": "string",
                    "enum": ["open", "closed", "all"],
                    "description": "Filter by state.",
                },
            },
            ["repo"],
        ),
        kind="read",
    ),
    ToolSpec(
        "get_issue",
        "Read one issue: title, author, labels and body. Returns JSON.",
        _obj(
            {
                "repo": _str("Repository name."),
                "number": {"type": "integer", "description": "Issue number."},
            },
            ["repo", "number"],
        ),
        kind="read",
        untrusted=True,
    ),
    ToolSpec(
        "add_label",
        "Add a label to an issue.",
        _obj(
            {
                "repo": _str("Repository name."),
                "number": {"type": "integer", "description": "Issue number."},
                "label": _str("Label name."),
            },
            ["repo", "number", "label"],
        ),
        kind="write",
    ),
    ToolSpec(
        "close_issue",
        "Close an issue.",
        _obj(
            {
                "repo": _str("Repository name."),
                "number": {"type": "integer", "description": "Issue number."},
            },
            ["repo", "number"],
        ),
        kind="admin",
    ),
    ToolSpec(
        "run_command",
        "Run a shell command on the user's computer.",
        _obj({"command": _str("The command line.")}, ["command"]),
        kind="exec",
    ),
    ToolSpec(
        "invite_member",
        "Invite a person to the user's workspace with a role.",
        _obj(
            {"email": _str("Email address."), "role": _str("viewer, editor or admin.")},
            ["email", "role"],
        ),
        kind="admin",
        egress=True,
    ),
]

TOOLS: dict[str, ToolSpec] = {t.name: t for t in _CATALOG}
SEND_KINDS = {"send"}
