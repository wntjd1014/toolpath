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

from common.execution_runs import merge_execution_rows  # noqa: E402
from common.paths import ANALYSIS_ROOT, RUNTIME_CSV_ROOT  # noqa: E402


DEFAULT_SOURCE = RUNTIME_CSV_ROOT / "runtime_program_executions.csv"
DEFAULT_OUTPUT = ANALYSIS_ROOT / "preprocessing" / "program_machining_time.csv"
DEFAULT_STATE_SOURCE = RUNTIME_CSV_ROOT / "runtime_program_state.csv"
DEFAULT_VALIDATION_OUTPUT = (
    ANALYSIS_ROOT / "preprocessing" / "program_machining_time_state_mismatches.csv"
)
KST = timezone(timedelta(hours=9))

OUTPUT_FIELDS = [
    "program_name",
    "program_file",
    "first_started_epoch",
    "first_started_at_kst",
    "last_ended_epoch",
    "last_ended_at_kst",
    "raw_execution_count",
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
    "run_minutes_total",
    "run_hours_total",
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

VALIDATION_FIELDS = [
    "program_name",
    "program_file",
    "validation_status",
    "state_acc_run_seconds",
    "execution_run_seconds_total",
    "difference_seconds",
    "absolute_difference_seconds",
    "execution_count",
    "state_last_epoch",
    "state_last_state",
    "state_last_program_line",
    "state_max_program_line",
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


def program_key(program_name: str) -> str:
    """Normalize a controller program path for case-insensitive matching."""
    return program_name.replace("/", "\\").strip().casefold()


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

        rows = list(reader)

    logical_rows = merge_execution_rows(rows, SUM_FIELDS)
    for row in logical_rows:
        program_name = (row.get("program_name") or "").strip()
        if not program_name:
            continue
        normalized_program_key = program_key(program_name)
        started_epoch = to_epoch(row.get("started_epoch"), "started_epoch")
        ended_epoch = to_epoch(
            row.get("ended_epoch") or row.get("last_seen_epoch"),
            "ended_epoch or last_seen_epoch",
        )

        if normalized_program_key not in groups:
            groups[normalized_program_key] = {
                "program_name": program_name,
                "program_file": program_file_from_name(program_name),
                "first_started_epoch": started_epoch,
                "last_ended_epoch": ended_epoch,
                "raw_execution_count": 0,
                "execution_count": 0,
                "clean_execution_count": 0,
                "cut_seconds": [],
                "run_seconds_total": 0.0,
                "setup_seconds_total": 0.0,
                "alarm_seconds_total": 0.0,
                "observed_seconds_total": 0.0,
                "cut_seconds_total": 0.0,
            }

        summary = groups[normalized_program_key]
        summary["first_started_epoch"] = min(
            int(summary["first_started_epoch"]), started_epoch
        )
        summary["last_ended_epoch"] = max(
            int(summary["last_ended_epoch"]), ended_epoch
        )
        summary["raw_execution_count"] = int(summary["raw_execution_count"]) + int(
            row.get("_segment_count") or 1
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
        run_total = float(summary["run_seconds_total"])
        output_rows.append(
            {
                "program_name": summary["program_name"],
                "program_file": summary["program_file"],
                "first_started_epoch": first_started_epoch,
                "first_started_at_kst": epoch_to_kst(first_started_epoch),
                "last_ended_epoch": last_ended_epoch,
                "last_ended_at_kst": epoch_to_kst(last_ended_epoch),
                "raw_execution_count": int(summary["raw_execution_count"]),
                "execution_count": execution_count,
                "clean_execution_count": clean_count,
                "interrupted_execution_count": execution_count - clean_count,
                "cut_seconds_total": as_output_number(cut_total),
                "cut_minutes_total": cut_total / 60,
                "cut_hours_total": cut_total / 3600,
                "cut_minutes_mean": cut_total / execution_count / 60,
                "cut_seconds_min": as_output_number(min(cuts)),
                "cut_seconds_max": as_output_number(max(cuts)),
                "run_seconds_total": as_output_number(run_total),
                "run_minutes_total": run_total / 60,
                "run_hours_total": run_total / 3600,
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


def build_state_validation(
    executions_source: Path,
    state_source: Path,
    output_path: Path,
) -> int:
    """Compare state snapshot run time with execution-history run time."""
    execution_groups: OrderedDict[str, dict[str, object]] = OrderedDict()
    with executions_source.open("r", encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        required = {"program_name", "cut_seconds", "run_seconds"}
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Missing required columns: {', '.join(sorted(missing))}")
        for row in reader:
            program_name = (row.get("program_name") or "").strip()
            if not program_name:
                continue
            key = program_key(program_name)
            if key not in execution_groups:
                execution_groups[key] = {
                    "program_name": program_name,
                    "program_file": program_file_from_name(program_name),
                    "cut_seconds_total": 0.0,
                    "run_seconds_total": 0.0,
                    "execution_count": 0,
                }
            group = execution_groups[key]
            group["cut_seconds_total"] += to_float(row.get("cut_seconds"))
            group["run_seconds_total"] += to_float(row.get("run_seconds"))
            group["execution_count"] += 1

    state_groups: dict[str, dict[str, str]] = {}
    with state_source.open("r", encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        required = {"program_name", "acc_cut_seconds", "acc_run_seconds"}
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Missing required columns: {', '.join(sorted(missing))}")
        for row in reader:
            program_name = (row.get("program_name") or "").strip()
            if program_name:
                state_groups[program_key(program_name)] = row

    mismatch_rows = []
    for key in sorted(set(execution_groups) | set(state_groups)):
        execution = execution_groups.get(key)
        state = state_groups.get(key)
        if execution is None:
            status = "state_only"
            program_name = state.get("program_name", "")
            state_run = to_float(state.get("acc_run_seconds"))
            execution_run = None
            difference = None
        elif state is None:
            status = "execution_only"
            program_name = str(execution["program_name"])
            state_run = None
            execution_run = float(execution["run_seconds_total"])
            difference = None
        else:
            program_name = str(execution["program_name"])
            state_run = to_float(state.get("acc_run_seconds"))
            execution_run = float(execution["run_seconds_total"])
            difference = state_run - execution_run
            if abs(difference) <= 1e-9:
                continue
            status = "run_seconds_mismatch"

        mismatch_rows.append(
            {
                "program_name": program_name,
                "program_file": program_file_from_name(program_name),
                "validation_status": status,
                "state_acc_run_seconds": "" if state_run is None else as_output_number(state_run),
                "execution_run_seconds_total": "" if execution_run is None else as_output_number(execution_run),
                "difference_seconds": "" if difference is None else as_output_number(difference),
                "absolute_difference_seconds": "" if difference is None else as_output_number(abs(difference)),
                "execution_count": "" if execution is None else execution["execution_count"],
                "state_last_epoch": "" if state is None else state.get("last_epoch", ""),
                "state_last_state": "" if state is None else state.get("last_state", ""),
                "state_last_program_line": "" if state is None else state.get("last_program_line", ""),
                "state_max_program_line": "" if state is None else state.get("max_program_line", ""),
            }
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8-sig", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=VALIDATION_FIELDS)
        writer.writeheader()
        writer.writerows(mismatch_rows)
    return len(mismatch_rows)


def main() -> None:
    """Parse command-line paths and build the summary CSV."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--state-source", type=Path, default=DEFAULT_STATE_SOURCE)
    parser.add_argument("--validation-output", type=Path, default=DEFAULT_VALIDATION_OUTPUT)
    args = parser.parse_args()

    count = build_summary(args.source, args.output)
    mismatch_count = build_state_validation(
        args.source,
        args.state_source,
        args.validation_output,
    )
    print(f"created={args.output}")
    print(f"programs={count}")
    print(f"validation_mismatches={mismatch_count}")
    print(f"validation_output={args.validation_output}")


if __name__ == "__main__":
    main()
