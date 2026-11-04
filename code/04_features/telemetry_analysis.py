r"""Summarize machining telemetry by work order and controller program.

Run one work order (default: TOOLPATH_DATASET or 26M2270D_F03):
    python telemetry_analysis.py --work-root "C:\Users\admin\Desktop\toolpath"

Run another work order:
    python telemetry_analysis.py --work-root "C:\Users\admin\Desktop\toolpath" --dataset-name 26M3210D_F03

The output is for process analysis, not an input feature table. Telemetry
sample means are unweighted observations, not time-weighted averages. The
feed fields are controller-reported values; verify their validity before
interpreting feed differences. Rapid time cannot be derived reliably from
these files alone, so this script does not estimate rapid_seconds.
"""

from __future__ import annotations

import argparse
import csv
import math
import os
import sys
from dataclasses import dataclass
from pathlib import Path


DATASET_NAME = os.environ.get("TOOLPATH_DATASET", "26M2270D_F03")
SCRIPT_PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_WORK_ROOT = SCRIPT_PROJECT_ROOT if (SCRIPT_PROJECT_ROOT / "data").is_dir() else Path.cwd()

CODE_ROOT = Path(__file__).resolve().parents[1]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from common.paths import get_dataset_paths  # noqa: E402


TELEMETRY_FIELDS = {
    "machine_id", "work_order_no", "program_no", "epoch", "program_lines",
    "feed_rate", "feed_rate_target", "spindle_rpm", "spindle_rpm_target",
    "override_feed", "spindle_load",
}
EXECUTION_FIELDS = {
    "machine_id", "work_order_no", "program_name", "end_reason", "cut_seconds",
    "run_seconds", "setup_seconds", "alarm_seconds",
}
METRICS = (
    "actual_feed", "target_feed", "feed_error", "abs_feed_error",
    "actual_spindle", "target_spindle", "override_feed", "spindle_load",
)
OUTPUT_FIELDS = [
    "work_order_no", "machine_id", "program_name", "program_file",
    "telemetry_samples", "first_epoch", "last_epoch", "unique_program_lines",
    "actual_feed_samples", "actual_feed_mean", "actual_feed_std", "actual_feed_min", "actual_feed_max",
    "target_feed_samples", "target_feed_mean", "target_feed_std", "target_feed_min", "target_feed_max",
    "feed_pairs", "feed_error_mean", "feed_error_abs_mean", "feed_equal_ratio",
    "actual_spindle_samples", "actual_spindle_mean", "actual_spindle_std",
    "target_spindle_samples", "target_spindle_mean",
    "override_feed_mean", "spindle_load_mean",
    "execution_count", "program_change_count", "other_end_count",
    "cut_seconds_total", "run_seconds_total", "setup_seconds_total", "alarm_seconds_total",
]


@dataclass
class RunningStat:
    """Track count, mean, standard deviation, minimum, and maximum online."""

    count: int = 0
    mean: float = 0.0
    m2: float = 0.0
    minimum: float | None = None
    maximum: float | None = None

    def add(self, value: float | None) -> None:
        """Include a finite numeric observation when one exists."""
        if value is None:
            return
        self.count += 1
        delta = value - self.mean
        self.mean += delta / self.count
        self.m2 += delta * (value - self.mean)
        self.minimum = value if self.minimum is None else min(self.minimum, value)
        self.maximum = value if self.maximum is None else max(self.maximum, value)

    @property
    def std(self) -> float | str:
        """Return population standard deviation or blank for no observations."""
        return math.sqrt(max(self.m2 / self.count, 0.0)) if self.count else ""

    @property
    def value(self) -> float | str:
        """Return the mean or blank for no observations."""
        return self.mean if self.count else ""


def number(value: str | None) -> float | None:
    """Parse a finite CSV number and leave missing or invalid values blank."""
    try:
        result = float(value) if value is not None and value.strip() else None
    except (TypeError, ValueError):
        return None
    return result if result is not None and math.isfinite(result) else None


def program_key(work_order: str, machine: str, name: str) -> tuple[str, str, str]:
    """Identify one controller program within a work order and machine."""
    return (work_order.strip().casefold(), machine.strip().casefold(), name.strip().replace("/", "\\").casefold())


def require_columns(reader: csv.DictReader, required: set[str], path: Path) -> None:
    """Reject files missing fields required for a comparable summary."""
    missing = required - set(reader.fieldnames or [])
    if missing:
        raise ValueError(f"{path}: missing columns {', '.join(sorted(missing))}")


def new_group(work_order: str, machine: str, program: str) -> dict:
    """Initialize a program-level telemetry and execution accumulator."""
    return {
        "work_order_no": work_order,
        "machine_id": machine,
        "program_name": program,
        "telemetry_samples": 0,
        "first_epoch": None,
        "last_epoch": None,
        "program_lines": set(),
        "stats": {metric: RunningStat() for metric in METRICS},
        "feed_pairs": 0,
        "feed_equal": 0,
        "execution_count": 0,
        "program_change_count": 0,
        "cut_seconds_total": 0.0,
        "run_seconds_total": 0.0,
        "setup_seconds_total": 0.0,
        "alarm_seconds_total": 0.0,
    }


def collect_telemetry(path: Path, groups: dict, default_work_order: str) -> int:
    """Stream telemetry rows into program-level sample statistics."""
    skipped = 0
    with path.open("r", encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        require_columns(reader, TELEMETRY_FIELDS, path)
        for row in reader:
            program = (row["program_no"] or "").strip()
            if not program:
                skipped += 1
                continue
            work_order = (row["work_order_no"] or "").strip() or default_work_order
            machine = (row["machine_id"] or "").strip()
            key = program_key(work_order, machine, program)
            group = groups.get(key)
            if group is None:
                group = groups[key] = new_group(work_order, machine, program)
            group["telemetry_samples"] += 1
            epoch = number(row["epoch"])
            if epoch is not None:
                group["first_epoch"] = epoch if group["first_epoch"] is None else min(group["first_epoch"], epoch)
                group["last_epoch"] = epoch if group["last_epoch"] is None else max(group["last_epoch"], epoch)
            line = (row["program_lines"] or "").strip()
            if line:
                group["program_lines"].add(line)
            actual_feed = number(row["feed_rate"])
            target_feed = number(row["feed_rate_target"])
            stats = group["stats"]
            stats["actual_feed"].add(actual_feed)
            stats["target_feed"].add(target_feed)
            stats["actual_spindle"].add(number(row["spindle_rpm"]))
            stats["target_spindle"].add(number(row["spindle_rpm_target"]))
            stats["override_feed"].add(number(row["override_feed"]))
            stats["spindle_load"].add(number(row["spindle_load"]))
            if actual_feed is not None and target_feed is not None:
                error = actual_feed - target_feed
                group["feed_pairs"] += 1
                group["feed_equal"] += math.isclose(actual_feed, target_feed, rel_tol=0, abs_tol=1e-6)
                stats["feed_error"].add(error)
                stats["abs_feed_error"].add(abs(error))
    return skipped


def collect_executions(path: Path, groups: dict, default_work_order: str) -> int:
    """Add controller-reported execution durations to the same program groups."""
    skipped = 0
    with path.open("r", encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        require_columns(reader, EXECUTION_FIELDS, path)
        for row in reader:
            program = (row["program_name"] or "").strip()
            if not program:
                skipped += 1
                continue
            work_order = (row["work_order_no"] or "").strip() or default_work_order
            machine = (row["machine_id"] or "").strip()
            key = program_key(work_order, machine, program)
            group = groups.get(key)
            if group is None:
                group = groups[key] = new_group(work_order, machine, program)
            group["execution_count"] += 1
            group["program_change_count"] += (row["end_reason"] or "").strip() == "program_change"
            for field in ("cut_seconds", "run_seconds", "setup_seconds", "alarm_seconds"):
                group[f"{field}_total"] += number(row[field]) or 0.0
    return skipped


def output_row(group: dict) -> dict:
    """Convert one accumulator into the documented CSV columns."""
    stats = group["stats"]
    program = group["program_name"]
    feed_pairs = group["feed_pairs"]
    return {
        "work_order_no": group["work_order_no"],
        "machine_id": group["machine_id"],
        "program_name": program,
        "program_file": program.replace("\\", "/").rstrip("/").split("/")[-1],
        "telemetry_samples": group["telemetry_samples"],
        "first_epoch": group["first_epoch"] if group["first_epoch"] is not None else "",
        "last_epoch": group["last_epoch"] if group["last_epoch"] is not None else "",
        "unique_program_lines": len(group["program_lines"]),
        "actual_feed_samples": stats["actual_feed"].count,
        "actual_feed_mean": stats["actual_feed"].value,
        "actual_feed_std": stats["actual_feed"].std,
        "actual_feed_min": stats["actual_feed"].minimum if stats["actual_feed"].count else "",
        "actual_feed_max": stats["actual_feed"].maximum if stats["actual_feed"].count else "",
        "target_feed_samples": stats["target_feed"].count,
        "target_feed_mean": stats["target_feed"].value,
        "target_feed_std": stats["target_feed"].std,
        "target_feed_min": stats["target_feed"].minimum if stats["target_feed"].count else "",
        "target_feed_max": stats["target_feed"].maximum if stats["target_feed"].count else "",
        "feed_pairs": feed_pairs,
        "feed_error_mean": stats["feed_error"].value,
        "feed_error_abs_mean": stats["abs_feed_error"].value,
        "feed_equal_ratio": group["feed_equal"] / feed_pairs if feed_pairs else "",
        "actual_spindle_samples": stats["actual_spindle"].count,
        "actual_spindle_mean": stats["actual_spindle"].value,
        "actual_spindle_std": stats["actual_spindle"].std,
        "target_spindle_samples": stats["target_spindle"].count,
        "target_spindle_mean": stats["target_spindle"].value,
        "override_feed_mean": stats["override_feed"].value,
        "spindle_load_mean": stats["spindle_load"].value,
        "execution_count": group["execution_count"],
        "program_change_count": group["program_change_count"],
        "other_end_count": group["execution_count"] - group["program_change_count"],
        "cut_seconds_total": group["cut_seconds_total"],
        "run_seconds_total": group["run_seconds_total"],
        "setup_seconds_total": group["setup_seconds_total"],
        "alarm_seconds_total": group["alarm_seconds_total"],
    }


def build_summary(telemetry: Path, executions: Path, output: Path, default_work_order: str) -> tuple[int, int, int]:
    """Aggregate both files and write one row per work order, machine, and program."""
    groups: dict[tuple[str, str, str], dict] = {}
    skipped_telemetry = collect_telemetry(telemetry, groups, default_work_order)
    skipped_executions = collect_executions(executions, groups, default_work_order)
    rows = [output_row(group) for group in groups.values()]
    rows.sort(key=lambda row: (row["work_order_no"].casefold(), row["machine_id"].casefold(), row["program_name"].casefold()))
    if not rows:
        raise ValueError("No telemetry or execution programs found")
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8-sig", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=OUTPUT_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    return len(rows), skipped_telemetry, skipped_executions


def runtime_csv_root(work_root: Path, dataset_name: str) -> Path:
    """Find a flat runtime CSV folder or the single bundled runtime CSV folder."""
    machining = work_root / "data" / dataset_name / "시계열 data" / "가공"
    if (machining / "machining_telemetry.csv").is_file():
        return machining
    bundles = sorted(path for path in machining.glob(f"max3_{dataset_name}_raw_*") if path.is_dir())
    if len(bundles) != 1:
        raise ValueError(f"Expected one runtime bundle under {machining}; found {len(bundles)}")
    return bundles[0] / "csv"


def main() -> None:
    """Resolve one dataset's source paths and produce a program summary CSV."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset-name", default=DATASET_NAME)
    parser.add_argument("--work-root", type=Path, default=DEFAULT_WORK_ROOT, help="data 및 analysis 폴더가 있는 작업 루트")
    parser.add_argument("--telemetry", type=Path, help="machining_telemetry.csv 경로")
    parser.add_argument("--executions", type=Path, help="runtime_program_executions.csv 경로")
    parser.add_argument("--output", type=Path, help="집계 결과 CSV 경로")
    args = parser.parse_args()
    runtime_csv = runtime_csv_root(args.work_root, args.dataset_name) if not (args.telemetry and args.executions) else None
    telemetry = args.telemetry or runtime_csv / "machining_telemetry.csv"
    executions = args.executions or runtime_csv / "runtime_program_executions.csv"
    paths = get_dataset_paths(args.dataset_name, args.work_root)
    output = args.output or paths.feature_engineering_root / "telemetry_program_summary.csv"
    for path in (telemetry, executions):
        if not path.is_file():
            parser.error(f"Source CSV not found: {path}")
    count, skipped_telemetry, skipped_executions = build_summary(telemetry, executions, output, args.dataset_name)
    print(f"output={output}")
    print(f"programs={count} skipped_telemetry={skipped_telemetry} skipped_executions={skipped_executions}")


if __name__ == "__main__":
    main()
