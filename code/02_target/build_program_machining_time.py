"""Build program-level machining-time summaries from runtime executions."""

from __future__ import annotations

import argparse
import csv
import sys
from collections import OrderedDict
from datetime import datetime, timedelta, timezone
from pathlib import Path


CODE_ROOT = Path(__file__).resolve().parents[1]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from common.paths import ANALYSIS_ROOT, RUNTIME_CSV_ROOT  # noqa: E402


DEFAULT_SOURCE = RUNTIME_CSV_ROOT / "runtime_program_executions.csv"
DEFAULT_OUTPUT = ANALYSIS_ROOT / "preprocessing" / "program_machining_time.csv"
KST = timezone(timedelta(hours=9))

OUTPUT_FIELDS = [
    "program_name",
    "program_file",
    "first_started_epoch",
    "first_started_at_kst",
    "last_ended_epoch",
    "last_ended_at_kst",
    "execution_count",
    "clean_execution_count",
    "interrupted_execution_count",
    "cut_seconds_total",
    "cut_minutes_total",
    "cut_hours_total",
    "cut_minutes_mean",
    "cut_seconds_min",
    "cut_seconds_max",
    "run_seconds_total",
    "setup_seconds_total",
    "alarm_seconds_total",
    "observed_seconds_total",
]

SUM_FIELDS = [
    "cut_seconds",
    "run_seconds",
    "setup_seconds",
    "alarm_seconds",
    "observed_seconds",
]


def to_float(value: str | None) -> float:
    """Convert an empty or invalid numeric field to zero."""
    try:
        return float(value or 0)
    except (TypeError, ValueError):
        return 0.0


def to_epoch(value: str | None, field_name: str) -> int:
    """Convert a required epoch field to integer seconds."""
    try:
        return int(float(value or ""))
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid {field_name}: {value!r}") from exc


def epoch_to_kst(epoch: int) -> str:
    """Format epoch seconds as Korea Standard Time."""
    return datetime.fromtimestamp(epoch, tz=KST).strftime("%Y-%m-%d %H:%M:%S")


def program_file_from_name(program_name: str) -> str:
    """Extract the NC filename from a controller program path."""
    return program_name.replace("\\", "/").rstrip("/").split("/")[-1]


def as_output_number(value: float) -> int | float:
    """Write integral aggregates as integers and averages as floats."""
    return int(value) if value.is_integer() else value


def build_summary(source_path: Path, output_path: Path) -> int:
    """Aggregate execution rows by case-insensitive controller program path."""
    groups: OrderedDict[str, dict[str, object]] = OrderedDict()

    with source_path.open("r", encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        required = {
            "program_name",
            "started_epoch",
            "ended_epoch",
            "last_seen_epoch",
            "end_reason",
            *SUM_FIELDS,
        }
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Missing required columns: {', '.join(sorted(missing))}")

        for row in reader:
            program_name = (row.get("program_name") or "").strip()
            if not program_name:
                continue
            program_key = program_name.replace("/", "\\").casefold()
            started_epoch = to_epoch(row.get("started_epoch"), "started_epoch")
            ended_epoch = to_epoch(
                row.get("ended_epoch") or row.get("last_seen_epoch"),
                "ended_epoch or last_seen_epoch",
            )

            if program_key not in groups:
                groups[program_key] = {
                    "program_name": program_name,
                    "program_file": program_file_from_name(program_name),
                    "first_started_epoch": started_epoch,
                    "last_ended_epoch": ended_epoch,
                    "execution_count": 0,
                    "clean_execution_count": 0,
                    "cut_seconds": [],
                    "run_seconds_total": 0.0,
                    "setup_seconds_total": 0.0,
                    "alarm_seconds_total": 0.0,
                    "observed_seconds_total": 0.0,
                    "cut_seconds_total": 0.0,
                }

            summary = groups[program_key]
            summary["first_started_epoch"] = min(
                int(summary["first_started_epoch"]), started_epoch
            )
            summary["last_ended_epoch"] = max(
                int(summary["last_ended_epoch"]), ended_epoch
            )
            summary["execution_count"] = int(summary["execution_count"]) + 1
            if (row.get("end_reason") or "").strip() == "program_change":
                summary["clean_execution_count"] = int(summary["clean_execution_count"]) + 1

            cut_seconds = to_float(row.get("cut_seconds"))
            summary["cut_seconds"].append(cut_seconds)
            summary["cut_seconds_total"] += cut_seconds
            for field in SUM_FIELDS[1:]:
                key = f"{field}_total"
                summary[key] += to_float(row.get(field))

    output_rows = []
    for summary in groups.values():
        execution_count = int(summary["execution_count"])
        cuts = summary["cut_seconds"]
        cut_total = float(summary["cut_seconds_total"])
        clean_count = int(summary["clean_execution_count"])
        first_started_epoch = int(summary["first_started_epoch"])
        last_ended_epoch = int(summary["last_ended_epoch"])
        output_rows.append(
            {
                "program_name": summary["program_name"],
                "program_file": summary["program_file"],
                "first_started_epoch": first_started_epoch,
                "first_started_at_kst": epoch_to_kst(first_started_epoch),
                "last_ended_epoch": last_ended_epoch,
                "last_ended_at_kst": epoch_to_kst(last_ended_epoch),
                "execution_count": execution_count,
                "clean_execution_count": clean_count,
                "interrupted_execution_count": execution_count - clean_count,
                "cut_seconds_total": as_output_number(cut_total),
                "cut_minutes_total": cut_total / 60,
                "cut_hours_total": cut_total / 3600,
                "cut_minutes_mean": cut_total / execution_count / 60,
                "cut_seconds_min": as_output_number(min(cuts)),
                "cut_seconds_max": as_output_number(max(cuts)),
                "run_seconds_total": as_output_number(float(summary["run_seconds_total"])),
                "setup_seconds_total": as_output_number(float(summary["setup_seconds_total"])),
                "alarm_seconds_total": as_output_number(float(summary["alarm_seconds_total"])),
                "observed_seconds_total": as_output_number(float(summary["observed_seconds_total"])),
            }
        )

    output_rows.sort(
        key=lambda row: (row["first_started_epoch"], str(row["program_name"]).casefold())
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8-sig", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=OUTPUT_FIELDS)
        writer.writeheader()
        writer.writerows(output_rows)

    if not output_rows:
        raise ValueError("No program rows were created")
    return len(output_rows)


def main() -> None:
    """Parse command-line paths and build the summary CSV."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    count = build_summary(args.source, args.output)
    print(f"created={args.output}")
    print(f"programs={count}")


if __name__ == "__main__":
    main()
