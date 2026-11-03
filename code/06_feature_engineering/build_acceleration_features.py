r"""Build program-level acceleration features from compact_results.json.

Examples:
    python build_acceleration_features.py
    python build_acceleration_features.py --dataset 26M3210D_F03
    python build_acceleration_features.py --input "C:\path\compact_results.json" --output "C:\path\acceleration_features.csv"
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path, PurePosixPath


CODE_ROOT = Path(__file__).resolve().parents[1]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from common.paths import DATASET_NAME, get_dataset_paths  # noqa: E402


CATEGORIES = ("normal", "moderate", "strong", "severe", "rapid")
FEATURE_FIELDS = [
    "accel_original_segment_count",
    *(f"accel_{name}_ratio" for name in CATEGORIES),
    *(f"accel_{name}_segments_est" for name in CATEGORIES),
]
OUTPUT_FIELDS = [
    "work_order",
    "program_file",
    "program_id",
    "process_folder",
    "accel_status",
    "accel_profile_name",
    "accel_error",
    *FEATURE_FIELDS,
]


def find_compact_results(data_root: Path) -> Path:
    """Find the single compact_results.json under one work-order folder."""
    candidates = sorted(data_root.rglob("compact_results.json"))
    if not candidates:
        raise FileNotFoundError(f"compact_results.json not found under: {data_root}")
    if len(candidates) > 1:
        raise RuntimeError(f"Multiple compact_results.json files found; use --input: {candidates}")
    return candidates[0]


def program_identity(source_relative_path: str) -> tuple[str, str, str]:
    """Build program file, process folder, and program ID from a relative NC path."""
    normalized = str(source_relative_path or "").strip().replace("\\", "/")
    path = PurePosixPath(normalized)
    if not normalized or not path.name:
        raise ValueError("source_relative_path is empty")
    process_folder = "/".join(path.parts[:-1])
    return path.name, process_folder, normalized


def numeric_value(record: dict, key: str) -> float:
    """Read a required finite, non-negative numeric value from one record."""
    value = record.get(key)
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise ValueError(f"{key} must be numeric: {value!r}")
    number = float(value)
    if not math.isfinite(number) or number < 0:
        raise ValueError(f"{key} must be finite and non-negative: {value!r}")
    return number


def build_feature_values(record: dict) -> dict:
    """Create ratio and estimated-count features for one successful program."""
    original_count = numeric_value(record, "original_segment_count")
    sampled_count = numeric_value(record, "sampled_segment_count")
    if sampled_count <= 0:
        raise ValueError("sampled_segment_count must be greater than zero")

    counts = {name: numeric_value(record, f"segment_{name}_count") for name in CATEGORIES}
    unknown_count = numeric_value(record, "segment_unknown_count")
    if not math.isclose(sum(counts.values()) + unknown_count, sampled_count, abs_tol=1e-9):
        raise ValueError("segment category counts do not equal sampled_segment_count")

    ratios = {name: count / sampled_count for name, count in counts.items()}
    return {
        "accel_original_segment_count": int(original_count) if original_count.is_integer() else original_count,
        **{f"accel_{name}_ratio": ratios[name] for name in CATEGORIES},
        **{f"accel_{name}_segments_est": original_count * ratios[name] for name in CATEGORIES},
    }


def build_rows(payload: dict, work_order: str) -> list[dict]:
    """Convert compact result records into one output row per NC program."""
    records = payload.get("records")
    if not isinstance(records, list):
        raise ValueError("compact_results.json must contain a records list")

    rows = []
    seen_ids = set()
    for record in records:
        program_file, process_folder, program_id = program_identity(record.get("source_relative_path", ""))
        normalized_id = program_id.casefold()
        if normalized_id in seen_ids:
            raise ValueError(f"Duplicate program_id: {program_id}")
        seen_ids.add(normalized_id)

        status = str(record.get("status") or "").strip().lower()
        row = {
            "work_order": work_order,
            "program_file": program_file,
            "program_id": program_id,
            "process_folder": process_folder,
            "accel_status": status,
            "accel_profile_name": record.get("profile_name", ""),
            "accel_error": record.get("error", ""),
            **{field: "" for field in FEATURE_FIELDS},
        }
        if status == "success":
            row.update(build_feature_values(record))
        rows.append(row)
    return rows


def build_acceleration_features(input_path: Path, output_path: Path, work_order: str) -> None:
    """Read compact results and write a program-level acceleration Feature CSV."""
    with input_path.open("r", encoding="utf-8-sig") as file:
        payload = json.load(file)
    rows = build_rows(payload, work_order)
    if not rows:
        raise ValueError(f"No records found in: {input_path}")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=OUTPUT_FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    success_count = sum(row["accel_status"] == "success" for row in rows)
    print(f"records={len(rows)}")
    print(f"success={success_count}")
    print(f"failed={len(rows) - success_count}")
    print(f"input={input_path}")
    print(f"output={output_path}")


def main() -> None:
    """Parse command-line arguments and build acceleration features."""
    parser = argparse.ArgumentParser(description="Build acceleration features from compact_results.json.")
    parser.add_argument("--dataset", default=DATASET_NAME, help="Work-order folder name under /toolpath/data")
    parser.add_argument("--input", type=Path, help="Optional compact_results.json path")
    parser.add_argument("--output", type=Path, help="Optional output CSV path")
    args = parser.parse_args()

    paths = get_dataset_paths(args.dataset)
    input_path = args.input or find_compact_results(paths.data_root)
    output_path = args.output or paths.analysis_root / "feature_engineering" / "acceleration_features.csv"
    build_acceleration_features(input_path, output_path, args.dataset)


if __name__ == "__main__":
    main()
