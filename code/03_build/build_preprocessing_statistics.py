# 실행 명령 (CMD)
# python -B "D:\toolpath\code\03_build\build_preprocessing_statistics.py" --dataset 26M3210D_F03
# python -B "D:\toolpath\code\03_build\build_preprocessing_statistics.py" --all-datasets

"""Summarize NC parsing, detected cycles, cycle Targets, and training eligibility.

Run: python code/03_build/build_preprocessing_statistics.py --dataset 26M2270D_F03
Run all: python code/03_build/build_preprocessing_statistics.py --all-datasets
Outputs: analysis/<작업번호>/통계/전처리_요약통계.csv, 공정별_요약통계.csv
All output: analysis/통계/전체_작업번호별_전처리_요약통계.csv
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path


CODE_ROOT = Path(__file__).resolve().parents[1]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from common.paths import ANALYSIS_BASE_ROOT, DATASET_NAME, WORK_ROOT, get_dataset_paths  # noqa: E402


SYSTEM_PROGRAM_FILES = frozenset({
    "main pgm.h",
    "$mdi.h",
    "tool_check_main2.h",
    "worming up2.h",
})


def read_rows(path: Path, required: set[str]) -> list[dict[str, str]]:
    """Load a CSV and verify the columns needed for the statistics."""
    if not path.is_file():
        raise FileNotFoundError(f"전처리 결과 파일이 없습니다: {path}")
    with path.open("r", newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"필수 컬럼이 없습니다 ({path}): {sorted(missing)}")
        return list(reader)


def program_id(value: str) -> str:
    """Normalize separators and case for Windows program-path comparisons."""
    return "/".join(part.strip() for part in value.replace("\\", "/").split("/") if part.strip()).casefold()


def unique_ids(rows: list[dict[str, str]], field: str, source: Path) -> set[str]:
    """Require one non-empty row per program ID in a prepared CSV."""
    ids = [program_id(row.get(field, "")) for row in rows]
    if not all(ids) or len(ids) != len(set(ids)):
        raise ValueError(f"빈 값 또는 중복 {field}이 있습니다: {source}")
    return set(ids)


def number(value: str) -> float | None:
    """Convert finite numeric CSV values while preserving missing values."""
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def count(value: str, field: str) -> int:
    """Read a nonnegative integer count from a source row."""
    result = number(value)
    if result is None or result < 0 or not result.is_integer():
        raise ValueError(f"유효하지 않은 {field}: {value!r}")
    return int(result)


def percentage(part: int | float, whole: int | float) -> float | str:
    """Return a 0–100 percentage, leaving a zero-denominator rate blank."""
    return round(part / whole * 100, 2) if whole else ""


def average_minutes(seconds: list[float]) -> float | str:
    """Return the mean total machining time per program in minutes."""
    return round(sum(seconds) / len(seconds) / 60, 2) if seconds else ""


def is_system_program(row: dict[str, str]) -> bool:
    """Identify configured controller system programs by their file name."""
    return row["program_file"].strip().casefold() in SYSTEM_PROGRAM_FILES


def write_rows(path: Path, rows: list[dict[str, object]]) -> None:
    """Write one table with stable column order and UTF-8 Excel compatibility."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def transpose_summary(summary: dict[str, object]) -> list[dict[str, object]]:
    """Convert one wide summary row into metric/value rows."""
    return [{"항목": field, "값": value} for field, value in summary.items()]


def discover_datasets(data_root: Path) -> list[str]:
    """Find work-order folders that contain an NC data directory."""
    if not data_root.is_dir():
        raise FileNotFoundError(f"데이터 루트 폴더가 없습니다: {data_root}")
    datasets = sorted(
        path.name
        for path in data_root.iterdir()
        if path.is_dir() and (path / "nc data").is_dir()
    )
    if not datasets:
        raise ValueError(f"NC 데이터가 있는 작업번호 폴더가 없습니다: {data_root}")
    return datasets


def build_statistics(dataset: str, output_dir: Path | None = None, training_target_path: Path | None = None) -> tuple[Path, Path]:
    """Reconcile NC files, detected cycles, cycle Targets, Features, and training rows."""
    if not dataset or dataset in {".", ".."} or Path(dataset).name != dataset:
        raise ValueError(f"작업번호에는 폴더 이름만 입력하세요: {dataset!r}")
    paths = get_dataset_paths(dataset)
    nc_root = paths.nc_root
    if not nc_root.is_dir():
        raise FileNotFoundError(f"NC 원본 폴더가 없습니다: {nc_root}")

    nc_files = [path for path in nc_root.rglob("*") if path.is_file() and path.suffix.casefold() == ".h"]
    if not nc_files:
        raise ValueError(f".H 파일이 없습니다: {nc_root}")
    # Keep every normalized process level so nested NC groups remain distinct.
    nc_ids = {program_id(str(path.relative_to(nc_root))) for path in nc_files}
    if len(nc_ids) != len(nc_files):
        raise ValueError("NC 상대경로가 중복되어 program_id가 중복됩니다")

    prepared = paths.preprocessing_root
    parse_path = paths.parsed_nc_root / "_관리" / "nc_parsing_statistics.csv"
    cycle_details_path = paths.analysis_root / "validation" / "program_cycle_details.csv"
    cycle_target_path = prepared / "program_cycle_target.csv"
    training_target_path = training_target_path or paths.reviewed_target_path
    cycle_audit_path = prepared / "program_cycle_target_audit.csv"
    features_path = paths.model1.features_root / f"program_features_{dataset}.csv"
    training_path = paths.model1.datasets_root / f"model1_training_{dataset}.csv"

    parsed = read_rows(parse_path, {"relative_path", "status"})
    cycles = read_rows(cycle_details_path, {"program_id", "program_file", "process_folder", "cycle_no", "run_seconds"})
    targets = read_rows(cycle_target_path, {"program_id", "program_file", "process_folder", "valid_cycle_count", "target_method", "run_minutes_total"})
    training_targets = read_rows(training_target_path, {"program_id", "program_file", "run_minutes_total"})
    audit = read_rows(cycle_audit_path, {"program_id", "valid_cycle", "used_in_target", "invalid_reason", "coverage_basis"})
    features = read_rows(features_path, {"program_id", "process_folder"})
    training = read_rows(training_path, {"program_id", "run_minutes_total"})

    parsed_ids = {program_id(row["relative_path"]) for row in parsed}
    if parsed_ids != nc_ids or len(parsed) != len(nc_files):
        raise ValueError("NC 파싱 통계의 프로그램 목록이 현재 원본 NC 파일과 다릅니다")

    feature_ids = unique_ids(features, "program_id", features_path)
    target_ids = unique_ids(targets, "program_id", cycle_target_path)
    training_target_ids = unique_ids(training_targets, "program_id", training_target_path)
    training_ids = unique_ids(training, "program_id", training_path)
    if not feature_ids <= nc_ids:
        raise ValueError("Feature에 원본 NC 파일에 없는 program_id가 있습니다")
    if not target_ids <= nc_ids:
        raise ValueError("회차 Target에 원본 NC 파일에 없는 program_id가 있습니다")

    target_by_id = {program_id(row["program_id"]): row for row in targets}
    target_minutes = {
        key: number(row["run_minutes_total"])
        for key, row in target_by_id.items()
    }
    if any(value is None or value <= 0 for value in target_minutes.values()):
        raise ValueError("회차 Target에 0 이하 또는 숫자가 아닌 run_minutes_total이 있습니다")
    if not training_target_ids <= nc_ids:
        raise ValueError("학습 기준 Target에 원본 NC 파일에 없는 program_id가 있습니다")
    training_targets_by_id = {program_id(row["program_id"]): row for row in training_targets}
    training_target_minutes = {key: number(row["run_minutes_total"]) for key, row in training_targets_by_id.items()}
    if any(value is None or value <= 0 for value in training_target_minutes.values()):
        raise ValueError("학습 기준 Target에 0 이하 또는 숫자가 아닌 run_minutes_total이 있습니다")
    eligible_ids = training_target_ids & feature_ids
    if training_ids != eligible_ids:
        raise ValueError("학습 CSV의 program_id가 현재 Feature·학습 기준 Target 조건과 다릅니다. 학습 CSV를 재생성하세요")
    for row in training:
        key = program_id(row["program_id"])
        actual = number(row["run_minutes_total"])
        expected = training_target_minutes[key]
        if actual is None or not math.isclose(actual, expected, rel_tol=1e-9, abs_tol=1e-6):
            raise ValueError(f"학습 CSV와 학습 기준 Target의 시간이 다릅니다: {key}")

    cycle_ids = {program_id(row["program_id"]) for row in cycles if program_id(row["program_id"])}
    cycle_seconds = [value for row in cycles if (value := number(row["run_seconds"])) is not None]
    invalid_cycles = sum(str(row["valid_cycle"]).strip().casefold() not in {"true", "1", "y", "yes"} for row in audit)
    if any(count(row["valid_cycle_count"], "valid_cycle_count") < 1 for row in targets):
        raise ValueError("회차 Target에 유효 회차가 없는 프로그램이 있습니다")
    target_methods = Counter(row["target_method"] for row in targets)
    target_minute_values = [float(target_minutes[key]) for key in target_ids]
    training_minute_values = [number(row["run_minutes_total"]) for row in training]
    system_targets = [row for row in targets if is_system_program(row)]
    training_rows = [training_targets_by_id[key] for key in training_ids]
    training_non_system_rows = [row for row in training_rows if not is_system_program(row)]
    parsed_status = Counter(row["status"] for row in parsed)

    summary = {
        "작업번호": dataset,
        "원본 NC 파일(개)": len(nc_files),
        "NC 파싱 성공(개)": parsed_status["ok"],
        "검출된 실행 회차(건)": len(cycles),
        "회차가 검출된 프로그램(개)": len(cycle_ids),
        "유효하지 않은 회차(건)": invalid_cycles,
        "본체 기준 적용 회차(건)": sum(row["coverage_basis"] == "body" for row in audit),
        "본체 시작점 확인 필요 회차(건)": sum(row["coverage_basis"] == "full_program_fallback" for row in audit),
        "본체 관측 구간 비율 미달 회차(건)": sum("insufficient_body_observed_line_span" in row["invalid_reason"].split(";") for row in audit),
        "전체 구간 대체 기준 미달 회차(건)": sum("insufficient_observed_line_span" in row["invalid_reason"].split(";") for row in audit),
        "회차 Target 프로그램(개)": len(targets),
        "첫 유효 회차 Target(개)": target_methods["first_valid"],
        "평균 회차 Target(개)": target_methods["mean"],
        "중앙값 회차 Target(개)": target_methods["median"],
        "Feature 생성 프로그램(개)": len(features),
        "학습 기준 Target 프로그램(개)": len(training_targets),
        "학습에 사용한 프로그램(개)": len(training),
        "Target은 있으나 Feature가 없는 프로그램(개)": len(training_target_ids - feature_ids),
        "원본 NC 중 회차 Target이 없는 프로그램(개)": len(nc_ids - target_ids),
        "검출 회차 실행시간 합계(시간)": round(sum(cycle_seconds) / 3600, 3),
        "회차 Target 시간 합계(시간)": round(sum(target_minute_values) / 60, 3),
        "학습 Target 시간 합계(시간)": round(sum(value for value in training_minute_values if value is not None) / 60, 3),
        "회차 Target 중 학습에 포함된 비율(%)": percentage(len(training_ids & target_ids), len(targets)),
        "학습 기준 Target 중 학습에 포함된 비율(%)": percentage(len(training), len(training_targets)),
        "시스템 프로그램(개)": len(system_targets),
        "시스템 제외 학습에 사용한 프로그램(개)": len(training_non_system_rows),
        "회차 Target 프로그램 1개당 평균시간(분)": round(sum(target_minute_values) / len(target_minute_values), 2) if target_minute_values else "",
    }

    parse_by_id = {program_id(row["relative_path"]): row for row in parsed}
    nc_by_process = defaultdict(set)
    for key in nc_ids:
        nc_by_process["/".join(key.split("/")[:-1])].add(key)
    target_by_process = defaultdict(set)
    for row in targets:
        target_by_process[program_id(row["process_folder"])].add(program_id(row["program_id"]))

    process_rows = []
    for process in sorted(nc_by_process):
        process_ids = nc_by_process[process]
        process_target_ids = target_by_process[process]
        process_training_ids = {key for key in training_ids if "/".join(key.split("/")[:-1]) == process}
        process_training_minutes = [float(training_target_minutes[key]) for key in process_training_ids]
        process_rows.append({
            "작업번호": dataset,
            "공정": process,
            "원본 NC 파일(개)": len(process_ids),
            "NC 파싱 성공(개)": sum(parse_by_id[key]["status"] == "ok" for key in process_ids),
            "회차 Target 프로그램(개)": len(process_target_ids),
            "회차 Target이 없는 NC 파일(개)": len(process_ids - process_target_ids),
            "학습에 사용한 프로그램(개)": len(process_training_ids),
            "학습 Target 시간 합계(시간)": round(sum(process_training_minutes) / 60, 3),
            "학습 Target 시간 합계(분)": round(sum(process_training_minutes), 2),
            "학습 프로그램 1개당 평균시간(분)": round(sum(process_training_minutes) / len(process_training_minutes), 2) if process_training_minutes else "",
        })

    if sum(row["원본 NC 파일(개)"] for row in process_rows) != len(nc_files) or sum(row["학습에 사용한 프로그램(개)"] for row in process_rows) != len(training):
        raise ValueError("공정별 집계가 전체 통계와 다릅니다")

    destination = output_dir or paths.statistics_root
    overview_path = destination / "전처리_요약통계.csv"
    process_path = destination / "공정별_요약통계.csv"
    write_rows(overview_path, transpose_summary(summary))
    write_rows(process_path, process_rows)
    return overview_path, process_path


def build_all_statistics(output_dir: Path | None = None) -> Path:
    """Build per-work-order statistics and one transposed comparison table."""
    datasets = discover_datasets(WORK_ROOT / "data")
    summaries: dict[str, dict[str, str]] = {}
    metric_order: list[str] | None = None

    for dataset in datasets:
        overview_path, _ = build_statistics(dataset)
        rows = read_rows(overview_path, {"항목", "값"})
        metrics = [row["항목"] for row in rows]
        if not all(metrics) or len(metrics) != len(set(metrics)):
            raise ValueError(f"빈 값 또는 중복 통계 항목이 있습니다: {overview_path}")
        if metric_order is None:
            metric_order = metrics
        elif metrics != metric_order:
            raise ValueError(f"작업번호별 통계 항목 또는 순서가 다릅니다: {dataset}")
        summaries[dataset] = {row["항목"]: row["값"] for row in rows}
        if summaries[dataset].get("작업번호") != dataset:
            raise ValueError(f"요약통계의 작업번호가 폴더명과 다릅니다: {overview_path}")

    comparison_rows = []
    for metric in (field for field in metric_order or [] if field != "작업번호"):
        row: dict[str, object] = {"항목": metric}
        row.update({dataset: summaries[dataset][metric] for dataset in datasets})
        comparison_rows.append(row)

    destination = output_dir or ANALYSIS_BASE_ROOT / "통계"
    output_path = destination / "전체_작업번호별_전처리_요약통계.csv"
    write_rows(output_path, comparison_rows)
    return output_path


def main() -> None:
    """Write statistics for one work order or every discovered work order."""
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dataset", help="작업번호. 생략 시 common/paths.py의 DATASET_NAME")
    mode.add_argument("--all-datasets", action="store_true", help="data 아래 전체 작업번호의 통계를 생성")
    parser.add_argument(
        "--output-dir",
        type=Path,
        help="단일 실행 결과 또는 전체 비교 CSV의 결과 폴더",
    )
    parser.add_argument("--training-target", type=Path, help="단일 작업번호의 학습 기준 타깃 CSV")
    args = parser.parse_args()
    if args.all_datasets and args.training_target:
        parser.error("--training-target은 단일 작업번호에만 사용할 수 있습니다.")
    if args.all_datasets:
        print(build_all_statistics(args.output_dir))
    else:
        for path in build_statistics(args.dataset or DATASET_NAME, args.output_dir, args.training_target):
            print(path)


if __name__ == "__main__":
    main()
