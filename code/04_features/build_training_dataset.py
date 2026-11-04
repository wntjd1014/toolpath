from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path


CODE_ROOT = Path(__file__).resolve().parents[1]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from common.paths import ANALYSIS_ROOT, DATASET_NAME, MODEL_ROOT  # noqa: E402


DEFAULT_FEATURES = MODEL_ROOT / "features" / f"program_features_{DATASET_NAME}.csv"
DEFAULT_TARGET = ANALYSIS_ROOT / "preprocessing" / "program_machining_time_with_process.csv"
LEGACY_TARGET = ANALYSIS_ROOT / "공통" / "program_machining_time_with_process.csv"
DEFAULT_OUTPUT = MODEL_ROOT / "datasets" / f"model1_training_{DATASET_NAME}.csv"


def normalize_program_id(value):
    """Normalize separators and case for program ID matching."""
    parts = [part.strip() for part in str(value or "").replace("\\", "/").split("/") if part.strip()]
    return "/".join(parts).casefold()


def get_program_id(row):
    """Read a program ID or construct it from process folder and file name."""
    if row.get("program_id"):
        return normalize_program_id(row["program_id"])
    process_folder = str(row.get("process_folder") or "").strip()
    program_file = str(row.get("program_file") or "").strip()
    if not process_folder or not program_file:
        return ""
    return normalize_program_id(f"{process_folder}/{program_file}")


def to_float(value):
    """Convert a CSV value to a non-null floating-point number."""
    try:
        text = str(value or "").strip()
        return float(text) if text else None
    except (TypeError, ValueError):
        return None


def resolve_target_path(target_path):
    """Use the process-aware target path or the legacy process-aware location."""
    target_path = Path(target_path)
    if target_path.exists():
        return target_path
    if target_path == DEFAULT_TARGET and LEGACY_TARGET.exists():
        return LEGACY_TARGET
    return target_path


def read_targets(target_path, target_column, min_clean_executions):
    """Read valid program targets indexed by normalized program ID."""
    target_path = resolve_target_path(target_path)
    if not target_path.exists():
        raise FileNotFoundError(f"Target CSV not found: {target_path}")

    targets = {}
    with target_path.open("r", newline="", encoding="utf-8-sig") as fh:
        reader = csv.DictReader(fh)
        fields = reader.fieldnames or []
        required = {"program_file", target_column}
        missing = required - set(fields)
        if missing:
            raise ValueError(f"Target CSV missing columns: {sorted(missing)}")
        for row in reader:
            key = get_program_id(row)
            value = to_float(row.get(target_column))
            clean_count = to_float(row.get("clean_execution_count"))
            if not key or value is None or value <= 0:
                continue
            if clean_count is not None and clean_count < min_clean_executions:
                continue
            if key in targets:
                raise ValueError(f"Duplicate target program_id after normalization: {key}")
            targets[key] = value
    return targets, target_path


def build_training_dataset(features_path, target_path, output_path, target_column, min_clean_executions):
    """Join program features and machining-time targets into a training CSV."""
    features_path = Path(features_path)
    output_path = Path(output_path)
    targets, resolved_target_path = read_targets(target_path, target_column, min_clean_executions)
    if not features_path.exists():
        raise FileNotFoundError(f"Feature CSV not found: {features_path}")

    rows = []
    feature_count = 0
    unmatched_count = 0
    matched_keys = set()
    with features_path.open("r", newline="", encoding="utf-8-sig") as fh:
        reader = csv.DictReader(fh)
        feature_fields = reader.fieldnames or []
        if "program_file" not in feature_fields or "process_folder" not in feature_fields:
            raise ValueError("Feature CSV must contain program_file and process_folder")
        for row in reader:
            feature_count += 1
            key = get_program_id(row)
            target = targets.get(key)
            if target is None:
                unmatched_count += 1
                continue
            output_row = dict(row)
            output_row[target_column] = target
            rows.append(output_row)
            matched_keys.add(key)

    if not rows:
        raise ValueError("No feature rows matched the target CSV")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(feature_fields) + ([target_column] if target_column not in feature_fields else [])
    with output_path.open("w", newline="", encoding="utf-8-sig") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    print(f"features={feature_count}")
    print(f"target_rows_after_filter={len(targets)}")
    print(f"matched_rows={len(rows)}")
    print(f"unmatched_feature_rows={unmatched_count}")
    print(f"unmatched_target_rows={len(set(targets) - matched_keys)}")
    print(f"target_source={resolved_target_path}")
    print(f"output={output_path}")


def main():
    """Parse paths and build the Model 1 training dataset."""
    parser = argparse.ArgumentParser(description="Build Model 1 NC-only training data.")
    parser.add_argument("--features", type=Path, default=DEFAULT_FEATURES)
    parser.add_argument("--target", type=Path, default=DEFAULT_TARGET)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--target-column", default="run_minutes_total")
    parser.add_argument("--min-clean-executions", type=float, default=0)
    args = parser.parse_args()
    build_training_dataset(
        args.features,
        args.target,
        args.output,
        args.target_column,
        args.min_clean_executions,
    )


if __name__ == "__main__":
    main()
