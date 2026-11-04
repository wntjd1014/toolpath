r"""Build matched NC-only and NC-plus-acceleration datasets for Model 2.

Run after creating acceleration_features.csv for each work order:
    python "C:\Users\admin\Desktop\toolpath\code\06_feature_engineering\build_model2_training_dataset.py"
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
from pathlib import Path


CODE_ROOT = Path(__file__).resolve().parents[1]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from common.paths import ANALYSIS_BASE_ROOT, get_feature_engineering_root, get_model_paths  # noqa: E402


ACCEL_FEATURES = [
    "accel_original_segment_count",
    "accel_moderate_ratio",
    "accel_strong_ratio",
    "accel_severe_ratio",
    "accel_rapid_ratio",
]


def normalize_program_id(value: str) -> str:
    """Normalize separators and case for program ID matching."""
    parts = [part.strip() for part in str(value or "").replace("\\", "/").split("/") if part.strip()]
    return "/".join(parts).casefold()


def finite_float(value) -> float | None:
    """Convert a value to a finite float or return None."""
    try:
        number = float(str("" if value is None else value).strip())
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def read_csv(path: Path) -> tuple[list[str], list[dict]]:
    """Read a UTF-8 CSV and return its fields and rows."""
    if not path.exists():
        raise FileNotFoundError(f"CSV not found: {path}")
    with path.open("r", encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        return list(reader.fieldnames or []), list(reader)


def read_acceleration_features(path: Path) -> dict[str, dict]:
    """Read successful acceleration rows indexed by normalized program ID."""
    fields, rows = read_csv(path)
    required = {"program_id", "accel_status", *ACCEL_FEATURES}
    missing = required - set(fields)
    if missing:
        raise ValueError(f"Acceleration CSV missing columns: {sorted(missing)}")

    features = {}
    for row in rows:
        if str(row.get("accel_status") or "").strip().casefold() != "success":
            continue
        key = normalize_program_id(row.get("program_id", ""))
        values = {field: finite_float(row.get(field)) for field in ACCEL_FEATURES}
        if not key or any(value is None for value in values.values()):
            continue
        if key in features:
            raise ValueError(f"Duplicate acceleration program_id: {key}")
        features[key] = values
    return features


def write_csv(path: Path, fieldnames: list[str], rows: list[dict]) -> None:
    """Write rows to a UTF-8 CSV file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def build_work_order_dataset(model1_path: Path, acceleration_path: Path, nc_only_path: Path, nc_accel_path: Path) -> tuple[int, int]:
    """Create paired NC-only and NC-plus-acceleration rows for one work order."""
    fields, model1_rows = read_csv(model1_path)
    if "program_id" not in fields:
        raise ValueError(f"Model 1 dataset missing program_id: {model1_path}")
    acceleration = read_acceleration_features(acceleration_path)

    nc_only_rows = []
    nc_accel_rows = []
    seen_ids = set()
    for row in model1_rows:
        key = normalize_program_id(row.get("program_id", ""))
        if not key or key in seen_ids:
            if key in seen_ids:
                raise ValueError(f"Duplicate Model 1 program_id: {key}")
            continue
        seen_ids.add(key)
        accel_values = acceleration.get(key)
        if accel_values is None:
            continue
        nc_only_rows.append(dict(row))
        nc_accel_rows.append({**row, **accel_values})

    if not nc_accel_rows:
        raise ValueError(f"No Model 1 rows matched acceleration features: {model1_path}")
    write_csv(nc_only_path, fields, nc_only_rows)
    write_csv(nc_accel_path, fields + ACCEL_FEATURES, nc_accel_rows)
    return len(model1_rows), len(nc_accel_rows)


def build_all_datasets(analysis_root: Path, output_root: Path, dataset: str | None = None) -> None:
    """Build paired Model 1 and Model 2 datasets for one or every work order."""
    dataset_root = get_model_paths(analysis_root, "model1").datasets_root
    model1_paths = (
        [dataset_root / f"model1_training_{dataset}.csv"]
        if dataset
        else sorted(dataset_root.glob("model1_training_*.csv"))
    )
    model1_paths = [path for path in model1_paths if path.is_file()]
    if not model1_paths:
        raise FileNotFoundError(f"No Model 1 datasets found under: {analysis_root}")

    total_input = 0
    total_matched = 0
    for model1_path in model1_paths:
        work_order = model1_path.stem.removeprefix("model1_training_")
        acceleration_path = get_feature_engineering_root(analysis_root, work_order) / "acceleration_features.csv"
        output_name = f"model1_training_{work_order}.csv"
        input_count, matched_count = build_work_order_dataset(
            model1_path,
            acceleration_path,
            output_root / "nc_only" / output_name,
            output_root / "nc_accel" / output_name,
        )
        total_input += input_count
        total_matched += matched_count
        print(f"{work_order}: model1={input_count} matched={matched_count}")

    print(f"total_model1={total_input}")
    print(f"total_common_rows={total_matched}")
    print(f"output={output_root}")


def main() -> None:
    """Parse paths and build Model 2 training datasets."""
    parser = argparse.ArgumentParser(description="Build paired Model 1 and Model 2 datasets.")
    parser.add_argument("--analysis-root", type=Path, default=ANALYSIS_BASE_ROOT)
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--dataset", help="단일 작업번호. 생략하면 전체 작업번호")
    args = parser.parse_args()
    output_root = args.output_root or get_model_paths(args.analysis_root, "model2").datasets_root
    build_all_datasets(args.analysis_root, output_root, args.dataset)


if __name__ == "__main__":
    main()
