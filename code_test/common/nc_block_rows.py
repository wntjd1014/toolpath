"""Read parsed NC blocks once for one or more feature summaries."""

import csv
import math
from pathlib import Path


def to_float(value):
    """Return a finite number, or None for a blank or nonnumeric value."""
    if isinstance(value, (int, float)):
        return float(value) if math.isfinite(value) else None
    try:
        text = str(value or "").strip()
        if not text or text.upper() == "F MAX":
            return None
        number = float(text)
        return number if math.isfinite(number) else None
    except (TypeError, ValueError):
        return None


def aggregate_block_rows(path, *summarizers):
    """Send each decoded block to the requested summaries in file order."""
    with Path(path).open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        fields = set(reader.fieldnames or [])
        summaries = [summarize(fields) for summarize in summarizers]
        for summary in summaries:
            next(summary)
        for row in reader:
            feed = (row.get("feed_rate") or "").strip()
            block = row, to_float(row.get("move_distance")), feed, to_float(feed)
            for summary in summaries:
                summary.send(block)
        # A sentinel tells each summary to return its final values.
        return tuple(summary.send(None) for summary in summaries)
