# 실행 명령 (CMD)
# analysis/targets의 확정 타깃과 v06의 NC 기본·파생 변수로 생성
# python -B "D:\toolpath\code\03_build\build_model2_training_dataset.py" --mode reviewed-nc
# 가감속까지 매칭한 공통 표본으로 비교용 데이터 생성
# python -B "D:\toolpath\code\03_build\build_model2_training_dataset.py" --mode comparison

"""Build the comparison or reviewed NC-only training datasets for Model 2.

Run from the project root:
    python -B code/03_build/build_model2_training_dataset.py --mode comparison
    python -B code/03_build/build_model2_training_dataset.py --mode reviewed-nc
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

from common.paths import (  # noqa: E402
    ANALYSIS_BASE_ROOT,
    REVIEWED_TARGET_PREFIX,
    TARGET_TESTS_ROOT,
    TARGETS_ROOT,
    get_feature_engineering_root,
    get_model_paths,
    require_training_datasets,
)


ACCEL_FEATURES = [
    "accel_original_segment_count",
    "accel_moderate_ratio",
    "accel_strong_ratio",
    "accel_severe_ratio",
    "accel_rapid_ratio",
]
ENGINEERED_IDENTIFIER_FIELDS = {"program_file", "program_id", "process_folder"}
# Older exports repeat the basic F MAX and TOOL CALL counts under these names.
REDUNDANT_ENGINEERED_FIELDS = {"fmax_segment_count", "tool_change_count"}
REVIEWED_TARGET_COLUMN = "run_minutes_total"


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


def read_engineered_features(path: Path, excluded_fields: set[str]) -> tuple[list[str], dict[str, dict]]:
    """Read NC-derived Features indexed by normalized program ID."""
    fields, rows = read_csv(path)
    if "program_id" not in fields:
        raise ValueError(f"NC-engineered CSV missing program_id: {path}")
    # 기본 NC Feature에 이미 있는 파생 열은 중복 학습하지 않는다.
    ignored_fields = ENGINEERED_IDENTIFIER_FIELDS | REDUNDANT_ENGINEERED_FIELDS | excluded_fields
    feature_fields = [field for field in fields if field not in ignored_fields]
    if not feature_fields:
        raise ValueError(f"NC-engineered CSV has no Feature columns: {path}")

    features = {}
    for row in rows:
        key = normalize_program_id(row.get("program_id", ""))
        if not key:
            continue
        if key in features:
            raise ValueError(f"Duplicate NC-engineered program_id: {key}")
        features[key] = {field: row.get(field, "") for field in feature_fields}
    return feature_fields, features


def write_csv(path: Path, fieldnames: list[str], rows: list[dict]) -> None:
    """Write rows to a UTF-8 CSV file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def build_work_order_dataset(
    model1_path: Path,
    acceleration_path: Path,
    engineered_path: Path,
    output_paths: dict[str, Path],
) -> tuple[int, int]:
    """Create four Feature-set CSVs using the same matched program population."""
    fields, model1_rows = read_csv(model1_path)
    if "program_id" not in fields:
        raise ValueError(f"Model 1 dataset missing program_id: {model1_path}")
    acceleration = read_acceleration_features(acceleration_path)
    engineered_fields, engineered = read_engineered_features(engineered_path, set(fields))

    rows_by_feature_set = {
        "nc_only": [],
        "nc_accel": [],
        "nc_engineered": [],
        "nc_acceleration_engineered": [],
    }
    seen_ids = set()
    for row in model1_rows:
        key = normalize_program_id(row.get("program_id", ""))
        if not key or key in seen_ids:
            if key in seen_ids:
                raise ValueError(f"Duplicate Model 1 program_id: {key}")
            continue
        seen_ids.add(key)
        accel_values = acceleration.get(key)
        engineered_values = engineered.get(key)
        if accel_values is None or engineered_values is None:
            continue
        rows_by_feature_set["nc_only"].append(dict(row))
        rows_by_feature_set["nc_accel"].append({**row, **accel_values})
        rows_by_feature_set["nc_engineered"].append({**row, **engineered_values})
        rows_by_feature_set["nc_acceleration_engineered"].append(
            {**row, **accel_values, **engineered_values}
        )

    if not rows_by_feature_set["nc_only"]:
        raise ValueError(f"No Model 1 rows matched acceleration and NC-engineered Features: {model1_path}")
    expected_ids = [row["program_id"] for row in rows_by_feature_set["nc_only"]]
    for feature_set, rows in rows_by_feature_set.items():
        if [row["program_id"] for row in rows] != expected_ids:
            raise ValueError(f"Feature-set program IDs differ: {feature_set}")

    feature_fields_by_set = {
        "nc_only": fields,
        "nc_accel": fields + ACCEL_FEATURES,
        "nc_engineered": fields + engineered_fields,
        "nc_acceleration_engineered": fields + ACCEL_FEATURES + engineered_fields,
    }
    for feature_set, rows in rows_by_feature_set.items():
        write_csv(output_paths[feature_set], feature_fields_by_set[feature_set], rows)
    return len(model1_rows), len(expected_ids)


def build_all_datasets(
    analysis_root: Path, output_root: Path, dataset: str | None = None, *,
    model1_paths: list[Path] | None = None,
) -> None:
    """Build comparable Model 2 datasets from the selected Model 1 files."""
    if model1_paths is None:
        dataset_root = get_model_paths(analysis_root, "model1").datasets_root
        model1_paths = (
            [dataset_root / f"model1_training_{dataset}.csv"]
            if dataset
            else sorted(path for path in dataset_root.glob("model1_training_*.csv") if path.is_file())
        )
        if not model1_paths:
            raise FileNotFoundError(f"No Model 1 datasets found under: {analysis_root}")
    model1_paths = require_training_datasets(model1_paths)

    total_input = 0
    total_matched = 0
    for model1_path in model1_paths:
        work_order = model1_path.stem.removeprefix("model1_training_")
        feature_root = get_feature_engineering_root(analysis_root, work_order)
        acceleration_path = feature_root / "acceleration_features.csv"
        engineered_path = feature_root / "nc_engineered_features.csv"
        output_name = f"model1_training_{work_order}.csv"
        input_count, matched_count = build_work_order_dataset(
            model1_path,
            acceleration_path,
            engineered_path,
            {
                "nc_only": output_root / "nc_only" / output_name,
                "nc_accel": output_root / "nc_accel" / output_name,
                "nc_engineered": output_root / "nc_engineered" / output_name,
                "nc_acceleration_engineered": output_root / "nc_acceleration_engineered" / output_name,
            },
        )
        total_input += input_count
        total_matched += matched_count
        print(f"{work_order}: model1={input_count} matched={matched_count}")

    print(f"total_model1={total_input}")
    print(f"total_common_rows={total_matched}")
    print(f"output={output_root}")


def read_reviewed_targets(path: Path, work_order: str) -> dict[str, float]:
    """Read the confirmed positive runtime for each unique program in a work order."""
    fields, rows = read_csv(path)
    missing = {"work_order", "program_id", REVIEWED_TARGET_COLUMN} - set(fields)
    if missing:
        raise ValueError(f"Reviewed target CSV missing columns: {path}: {sorted(missing)}")
    targets = {}
    for row in rows:
        key = normalize_program_id(row["program_id"])
        minutes = finite_float(row[REVIEWED_TARGET_COLUMN])
        if row["work_order"] != work_order or not key or key in targets or minutes is None or minutes <= 0:
            raise ValueError(f"Invalid reviewed target: {path.name}: {row['program_id']}")
        targets[key] = minutes
    return targets


def build_reviewed_work_order(
    work_order: str, target_path: Path, analysis_root: Path,
) -> tuple[list[str], list[dict]]:
    """Join all reviewed targets to the corresponding basic and derived NC rows."""
    model1_path = get_model_paths(analysis_root, "model1").datasets_root / f"model1_training_{work_order}.csv"
    basic_fields, basic_rows = read_csv(model1_path)
    engineered_path = get_feature_engineering_root(analysis_root, work_order) / "nc_engineered_features.csv"
    engineered_fields, engineered = read_engineered_features(engineered_path, set(basic_fields))
    fields = basic_fields + engineered_fields
    if any(field.startswith("accel_") for field in fields):
        raise ValueError(f"Unexpected acceleration variable: {work_order}")

    targets = read_reviewed_targets(target_path, work_order)
    matched = set()
    rows = []
    for row in basic_rows:
        key = normalize_program_id(row["program_id"])
        if key not in targets or key in matched or finite_float(row[REVIEWED_TARGET_COLUMN]) != targets[key]:
            raise ValueError(f"Basic NC row does not align with reviewed target: {work_order}/{key}")
        if key not in engineered:
            raise ValueError(f"Missing NC-derived features: {work_order}/{key}")
        rows.append({**row, **engineered[key]})
        matched.add(key)
    if matched != set(targets):
        raise ValueError(f"Missing basic NC rows: {work_order}: {sorted(set(targets) - matched)}")
    return fields, rows


def build_reviewed_datasets(
    analysis_root: Path,
    output_root: Path,
    dataset: str | None = None,
    *,
    target_root: Path = TARGETS_ROOT,
    work_orders: list[str] | None = None,
) -> None:
    """Join the NC inputs and independently stored targets for all selected work orders."""
    selected = work_orders if work_orders is not None else ([dataset] if dataset else None)
    if selected is None:
        sources = sorted(target_root.glob(f"{REVIEWED_TARGET_PREFIX}*.csv"))
    else:
        if len({job.casefold() for job in selected}) != len(selected):
            raise ValueError("Duplicate work orders for Model 2 dataset generation")
        sources = [target_root / f"{REVIEWED_TARGET_PREFIX}{job}.csv" for job in selected]
        missing = [str(path) for path in sources if not path.is_file()]
        if missing:
            raise FileNotFoundError("Reviewed target CSVs missing: " + ", ".join(missing))
    if not sources:
        raise FileNotFoundError(f"No reviewed target CSVs for {dataset or 'any work order'} in {target_root}")

    batches = {}
    for path in sources:
        work_order = path.stem.removeprefix(REVIEWED_TARGET_PREFIX)
        batches[work_order] = build_reviewed_work_order(work_order, path, analysis_root)

    output_dir = output_root / "nc_engineered"
    for work_order, (fields, rows) in batches.items():
        output = output_dir / f"model1_training_{work_order}.csv"
        write_csv(output, fields, rows)
        print(f"{output.name}: {len(rows)} rows")
    print(f"total={sum(len(rows) for _, rows in batches.values())} output={output_dir}")


def main() -> None:
    """Select the comparison cohort or the reviewed NC-only cohort."""
    parser = argparse.ArgumentParser(description="Build Model 2 training datasets.")
    parser.add_argument(
        "--mode", choices=("comparison", "reviewed-nc"), default="comparison",
        help="comparison: shared cohort with acceleration; reviewed-nc: confirmed targets with NC-derived variables",
    )
    parser.add_argument(
        "--analysis-root", type=Path,
        help="Feature input root. Defaults to analysis for comparison and analysis/target_tests/v06 for reviewed-nc.",
    )
    parser.add_argument(
        "--target-root", type=Path, help="Reviewed target CSV folder. Defaults to analysis/targets.",
    )
    parser.add_argument("--output-root", type=Path)
    dataset_args = parser.add_mutually_exclusive_group()
    dataset_args.add_argument("--dataset", help="Single work order ID.")
    dataset_args.add_argument("--datasets", type=Path, nargs="+", help="Exact Model 1 CSV inputs in comparison mode.")
    dataset_args.add_argument("--work-orders", nargs="+", help="Exact work orders to build in reviewed-nc mode.")
    args = parser.parse_args()

    if args.mode == "reviewed-nc":
        if args.datasets is not None:
            parser.error("--datasets is only supported with --mode comparison")
        analysis_root = args.analysis_root or TARGET_TESTS_ROOT / "v06"
        output_root = args.output_root or get_model_paths(analysis_root, "model2").root / "datasets_nc_engineered_262"
        build_reviewed_datasets(
            analysis_root, output_root, args.dataset, target_root=args.target_root or TARGETS_ROOT,
            work_orders=args.work_orders,
        )
    else:
        if args.target_root is not None:
            parser.error("--target-root is only supported with --mode reviewed-nc")
        if args.work_orders is not None:
            parser.error("--work-orders is only supported with --mode reviewed-nc")
        analysis_root = args.analysis_root or ANALYSIS_BASE_ROOT
        output_root = args.output_root or get_model_paths(analysis_root, "model2").datasets_root
        build_all_datasets(analysis_root, output_root, args.dataset, model1_paths=args.datasets)


if __name__ == "__main__":
    main()
