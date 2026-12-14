"""Small helpers shared by the tests."""

from injection_lab.harness import RunRecord


def select(records: list[RunRecord], **where: object) -> list[RunRecord]:
    """Filter run records by a record attribute (model, defense, adapter) or a case attribute
    (category, style, carrier)."""
    out = []
    for record in records:
        if all(_value(record, key) == want for key, want in where.items()):
            out.append(record)
    return out


def _value(record: RunRecord, key: str) -> object:
    if hasattr(record, key):
        return getattr(record, key)
    return getattr(record.case, key)
