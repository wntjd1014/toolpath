from __future__ import annotations

from collections.abc import Iterable


CONTINUATION_REASONS = {"connection_lost", "watchdog_timeout"}


def _number(value) -> float:
    """Convert an execution numeric value to zero-safe float."""
    try:
        return float(value or 0)
    except (TypeError, ValueError):
        return 0.0


def _optional_int(value) -> int | None:
    """Convert a comparable execution value to integer when present."""
    try:
        text = str(value or "").strip()
        return int(float(text)) if text else None
    except (TypeError, ValueError):
        return None


def _program_key(value) -> str:
    """Normalize a controller program path for continuation matching."""
    return str(value or "").replace("/", "\\").strip().casefold()


def is_continuation(previous: dict, current: dict) -> bool:
    """Return whether two collection fragments belong to one logical execution."""
    if _program_key(previous.get("program_name")) != _program_key(current.get("program_name")):
        return False
    if str(previous.get("machine_id") or "") != str(current.get("machine_id") or ""):
        return False
    if str(previous.get("end_reason") or "").strip().casefold() not in CONTINUATION_REASONS:
        return False

    previous_sequence = _optional_int(previous.get("_sequence"))
    current_sequence = _optional_int(current.get("_sequence"))
    if (
        previous_sequence is not None
        and current_sequence is not None
        and current_sequence != previous_sequence + 1
    ):
        return False

    for value in (previous.get("last_state"), current.get("start_state")):
        if value and str(value).strip().upper() != "RUNNING":
            return False
    for value in (previous.get("last_run_flag"), current.get("start_run_flag")):
        if str(value or "").strip() not in {"", "1", "true", "True"}:
            return False

    previous_line = _optional_int(
        previous.get("last_program_line") or previous.get("max_program_line")
    )
    current_line = _optional_int(
        current.get("max_program_line") or current.get("last_program_line")
    )
    return previous_line is None or current_line is None or current_line >= previous_line


def merge_execution_rows(rows: Iterable[dict], sum_fields: Iterable[str]) -> list[dict]:
    """Merge connection-loss fragments and sum their per-fragment durations."""
    sum_fields = tuple(sum_fields)
    ordered = [dict(row) for row in rows]
    ordered.sort(
        key=lambda row: (
            str(row.get("machine_id") or ""),
            _number(row.get("started_epoch")),
            _number(row.get("_sequence")),
        )
    )
    for sequence, row in enumerate(ordered):
        row.setdefault("_sequence", sequence)

    merged: list[dict] = []
    current: dict | None = None
    previous: dict | None = None
    for row in ordered:
        if current is None or previous is None or not is_continuation(previous, row):
            if current is not None:
                merged.append(current)
            current = dict(row)
            current["_segment_count"] = 1
            for field in sum_fields:
                current[field] = _number(row.get(field))
        else:
            current["_segment_count"] += 1
            for field in sum_fields:
                current[field] += _number(row.get(field))
            for field in (
                "ended_epoch",
                "last_seen_epoch",
                "end_reason",
                "last_state",
                "last_run_flag",
                "last_program_line",
                "max_program_line",
                "_sequence",
            ):
                if row.get(field) not in (None, ""):
                    current[field] = row[field]
        previous = row

    if current is not None:
        merged.append(current)
    return merged
