# 실행 명령 (CMD)
# python -B "D:\toolpath\code\03_build\build_acceleration_features.py" --dataset 26M3210D_F03

r"""Build program-level acceleration features from compact_results.json.

Examples:
    python build_acceleration_features.py
    python code\03_build\build_acceleration_features.py --dataset 26M2270D_F03
    python code\03_build\build_acceleration_features.py --dataset 26M3210D_F03
    python code\03_build\build_acceleration_features.py --dataset 26M3710Z_F03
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

from common.paths import DATASET_NAME, get_dataset_paths, get_model_paths  # noqa: E402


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
STATISTICS_FIELDS = [
    "dataset",
    "metric",
    "program_count",
    "ratio_percent",
    "denominator",
    "description",
]


def find_compact_results(data_root: Path) -> Path:
    """Find the single compact_results.json under one work-order folder."""
    candidates = sorted(data_root.rglob("compact_results.json"))
    if not candidates:
        raise FileNotFoundError(f"compact_results.json not found under: {data_root}")
    if len(candidates) > 1:
        raise RuntimeError(f"Multiple compact_results.json files found; use --input: {candidates}")
    return candidates[0]


def program_identity(
    source_relative_path: str,
    structure_map: dict[str, str] | None = None,
) -> tuple[str, str, str]:
    """Build program file, process folder, and program ID from a relative NC path."""
    normalized = str(source_relative_path or "").strip().replace("\\", "/")
    if structure_map:
        mapped_path = structure_map.get(normalize_program_id(normalized))
        if mapped_path is None:
            parts = PurePosixPath(normalized).parts
            if len(parts) > 1:
                # 가감속 결과에만 있는 최상위 래퍼 폴더(FORCE 등)를 제거해 재조회한다.
                mapped_path = structure_map.get(normalize_program_id("/".join(parts[1:])))
        normalized = mapped_path or normalized
    path = PurePosixPath(normalized)
    if not normalized or not path.name:
        raise ValueError("source_relative_path is empty")
    process_folder = "/".join(path.parts[:-1])
    return path.name, process_folder, normalized


def normalize_program_id(value: str) -> str:
    """Normalize program IDs for case-insensitive path matching."""
    return "/".join(
        part.strip()
        for part in str(value or "").replace("\\", "/").split("/")
        if part.strip()
    ).casefold()


def read_structure_map(manifest_path: Path | None) -> dict[str, str]:
    """Read raw-to-normalized NC program IDs from the structure manifest."""
    if manifest_path is None or not manifest_path.is_file():
        return {}
    with manifest_path.open("r", encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        required = {"source_relative_path", "normalized_relative_path"}
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"NC structure manifest missing columns: {sorted(missing)}")
        return {
            normalize_program_id(row["source_relative_path"]): row["normalized_relative_path"]
            for row in reader
            if normalize_program_id(row.get("source_relative_path", ""))
        }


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


def build_rows(payload: dict, work_order: str, structure_map: dict[str, str] | None = None) -> list[dict]:
    """Convert compact result records into one output row per NC program."""
    records = payload.get("records")
    if not isinstance(records, list):
        raise ValueError("compact_results.json must contain a records list")

    rows = []
    seen_ids = set()
    for record in records:
        program_file, process_folder, program_id = program_identity(
            record.get("source_relative_path", ""), structure_map
        )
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


def read_training_program_ids(training_path: Path) -> set[str]:
    """Read unique Model 1 program IDs used as the acceleration-match population."""
    if not training_path.is_file():
        raise FileNotFoundError(f"Model 1 training CSV not found: {training_path}")
    with training_path.open("r", encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        if "program_id" not in (reader.fieldnames or []):
            raise ValueError(f"Model 1 training CSV missing program_id: {training_path}")
        program_ids = {normalize_program_id(row.get("program_id", "")) for row in reader}
    program_ids.discard("")
    return program_ids


def build_match_statistics(
    payload: dict,
    dataset: str,
    training_ids: set[str],
    structure_map: dict[str, str] | None = None,
) -> list[dict]:
    """Summarize Model 1 program coverage by acceleration-source and processing status."""
    records = payload.get("records")
    if not isinstance(records, list):
        raise ValueError("compact_results.json must contain a records list")

    accel_statuses: dict[str, str] = {}
    for record in records:
        _, _, program_id = program_identity(record.get("source_relative_path", ""), structure_map)
        key = normalize_program_id(program_id)
        if key in accel_statuses:
            raise ValueError(f"Duplicate acceleration program_id: {program_id}")
        accel_statuses[key] = str(record.get("status") or "").strip().casefold()

    source_ids = set(accel_statuses)
    matched_ids = training_ids & source_ids
    success_ids = {key for key in matched_ids if accel_statuses[key] == "success"}
    non_success_ids = matched_ids - success_ids
    missing_ids = training_ids - source_ids
    source_only_ids = source_ids - training_ids

    def row(metric: str, count: int, denominator: int, description: str) -> dict:
        return {
            "dataset": dataset,
            "metric": metric,
            "program_count": count,
            "ratio_percent": round(count / denominator * 100, 2) if denominator else "",
            "denominator": denominator,
            "description": description,
        }

    return [
        row("model1_training_programs", len(training_ids), len(training_ids), "Model 1 학습 프로그램 수"),
        row("training_programs_with_acceleration_source", len(matched_ids), len(training_ids), "가감속 원본 레코드가 있는 학습 프로그램 수"),
        row("training_programs_acceleration_success", len(success_ids), len(training_ids), "가감속 Feature 생성 성공 학습 프로그램 수"),
        row("training_programs_acceleration_non_success", len(non_success_ids), len(training_ids), "가감속 원본은 있으나 Feature 생성 상태가 success가 아닌 학습 프로그램 수"),
        row("training_programs_without_acceleration_source", len(missing_ids), len(training_ids), "가감속 원본 레코드가 없는 학습 프로그램 수"),
        row("acceleration_records", len(source_ids), len(source_ids), "가감속 계산 원본 프로그램 레코드 수"),
        row("acceleration_records_not_in_training", len(source_only_ids), len(source_ids), "가감속 원본에는 있으나 Model 1 학습 대상이 아닌 프로그램 수"),
    ]


def write_csv(path: Path, fields: list[str], rows: list[dict]) -> None:
    """Write rows to a UTF-8 CSV file with a fixed field order."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def build_acceleration_features(
    input_path: Path,
    output_path: Path,
    work_order: str,
    training_path: Path,
    statistics_path: Path,
    structure_map: dict[str, str] | None = None,
) -> None:
    """Read compact results and write a program-level acceleration Feature CSV."""
    with input_path.open("r", encoding="utf-8-sig") as file:
        payload = json.load(file)
    source_rows = build_rows(payload, work_order, structure_map)
    if not source_rows:
        raise ValueError(f"No records found in: {input_path}")
    training_ids = read_training_program_ids(training_path)
    rows = [row for row in source_rows if normalize_program_id(row["program_id"]) in training_ids]
    if not rows:
        raise ValueError(f"No acceleration records matched Model 1 training programs: {training_path}")

    write_csv(output_path, OUTPUT_FIELDS, rows)
    statistics = build_match_statistics(payload, work_order, training_ids, structure_map)
    write_csv(statistics_path, STATISTICS_FIELDS, statistics)

    success_count = sum(row["accel_status"] == "success" for row in rows)
    print(f"source_records={len(source_rows)}")
    print(f"records={len(rows)}")
    print(f"success={success_count}")
    print(f"failed={len(rows) - success_count}")
    print(f"input={input_path}")
    print(f"output={output_path}")
    print(f"statistics={statistics_path}")


def main() -> None:
    """Parse command-line arguments and build acceleration features."""
    parser = argparse.ArgumentParser(description="Build acceleration features from compact_results.json.")
    parser.add_argument("--dataset", default=DATASET_NAME, help="Work-order folder name under /toolpath/data")
    parser.add_argument("--input", type=Path, help="Optional compact_results.json path")
    parser.add_argument("--output", type=Path, help="Optional output CSV path")
    parser.add_argument("--training", type=Path, help="Optional Model 1 training CSV path")
    parser.add_argument("--statistics-output", type=Path, help="Optional acceleration-match statistics CSV path")
    parser.add_argument("--structure-manifest", type=Path, help="Raw-to-normalized NC path manifest")
    args = parser.parse_args()

    paths = get_dataset_paths(args.dataset)
    input_path = args.input or find_compact_results(paths.data_root)
    output_path = args.output or paths.feature_engineering_root / "acceleration_features.csv"
    training_path = args.training or get_model_paths(paths.analysis_base_root, "model1").datasets_root / f"model1_training_{args.dataset}.csv"
    statistics_path = args.statistics_output or paths.feature_engineering_root / "acceleration_match_statistics.csv"
    structure_map = read_structure_map(args.structure_manifest or paths.nc_structure_manifest)
    build_acceleration_features(
        input_path,
        output_path,
        args.dataset,
        training_path,
        statistics_path,
        structure_map,
    )


if __name__ == "__main__":
    main()
