"""Summarize NC parsing, runtime matching, and training eligibility by work order.

Run: python code/04_features/build_preprocessing_statistics.py --dataset 26M2270D_F03
Outputs: 분석 데이터/<작업번호>/통계/전처리_요약통계.csv, 공정별_요약통계.csv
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

from common.paths import DATASET_NAME, WORK_ROOT  # noqa: E402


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


def write_rows(path: Path, rows: list[dict[str, object]]) -> None:
    """Write one table with stable column order and UTF-8 Excel compatibility."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def build_statistics(dataset: str, output_dir: Path | None = None) -> tuple[Path, Path]:
    """Reconcile source programs, mapped targets, and training rows for one work order."""
    if not dataset or dataset in {".", ".."} or Path(dataset).name != dataset:
        raise ValueError(f"작업번호에는 폴더 이름만 입력하세요: {dataset!r}")
    data_root = WORK_ROOT / "data" / dataset
    analysis_root = WORK_ROOT / "분석 데이터" / dataset
    nc_root = data_root / "nc data"
    if not nc_root.is_dir():
        raise FileNotFoundError(f"NC 원본 폴더가 없습니다: {nc_root}")

    nc_files = [path for path in nc_root.rglob("*") if path.is_file() and path.suffix.casefold() == ".h"]
    if not nc_files:
        raise ValueError(f".H 파일이 없습니다: {nc_root}")
    # Keep every directory level so nested NC groups (for example FORCE/TB4) remain distinct.
    nc_ids = {program_id(str(path.relative_to(nc_root))) for path in nc_files}
    if len(nc_ids) != len(nc_files):
        raise ValueError("NC 상대경로가 중복되어 program_id가 중복됩니다")

    prepared = analysis_root / "preprocessing"
    model = analysis_root.parent / "model1"
    parse_path = analysis_root / "nc data" / "_관리" / "nc_parsing_statistics.csv"
    raw_target_path = prepared / "program_machining_time.csv"
    mapped_path = prepared / "program_machining_time_with_process.csv"
    issues_path = prepared / "program_mapping_issues.csv"
    features_path = model / "features" / f"program_features_{dataset}.csv"
    training_path = model / "datasets" / f"model1_training_{dataset}.csv"

    parsed = read_rows(parse_path, {"relative_path", "status"})
    raw_targets = read_rows(raw_target_path, {"program_name", "program_file", "execution_count", "clean_execution_count", "interrupted_execution_count", "run_seconds_total"})
    mapped = read_rows(mapped_path, {"program_name", "program_id", "program_file", "process_folder", "mapping_status", "execution_count", "clean_execution_count", "interrupted_execution_count", "run_seconds_total"})
    issues = read_rows(issues_path, {"issue_type"})
    features = read_rows(features_path, {"program_id", "process_folder"})
    training = read_rows(training_path, {"program_id", "run_seconds_total"})

    parsed_ids = {program_id(row["relative_path"]) for row in parsed}
    if parsed_ids != nc_ids or len(parsed) != len(nc_files):
        raise ValueError("NC 파싱 통계의 프로그램 목록이 현재 원본 NC 파일과 다릅니다")
    raw_by_name = {row["program_name"]: row for row in raw_targets}
    if len(raw_by_name) != len(raw_targets):
        raise ValueError("실행시간 원본에 중복 program_name이 있습니다")
    mapped_by_name = defaultdict(list)
    for row in mapped:
        mapped_by_name[row["program_name"]].append(row)
    if raw_by_name.keys() != mapped_by_name.keys():
        raise ValueError("실행시간 원본과 공정 매칭 결과의 프로그램 목록이 다릅니다")
    for name, raw in raw_by_name.items():
        for field in ("execution_count", "clean_execution_count", "interrupted_execution_count", "run_seconds_total"):
            raw_value = number(raw[field])
            mapped_values = [number(row[field]) for row in mapped_by_name[name]]
            if raw_value is None or any(value is None for value in mapped_values):
                raise ValueError(f"숫자가 아닌 {field} 값이 있습니다: {name}")
            if not math.isclose(raw_value, sum(mapped_values), rel_tol=1e-9, abs_tol=1e-6):
                raise ValueError(f"실행시간 원본과 공정 매칭 결과의 {field} 합계가 다릅니다: {name}")
    feature_ids = unique_ids(features, "program_id", features_path)
    training_ids = unique_ids(training, "program_id", training_path)
    if not feature_ids <= nc_ids:
        raise ValueError("Feature에 원본 NC 파일에 없는 program_id가 있습니다")

    statuses = Counter(row["mapping_status"] for row in mapped)
    if set(statuses) - {"matched", "ambiguous", "not_found"}:
        raise ValueError(f"알 수 없는 매칭 상태: {set(statuses) - {'matched', 'ambiguous', 'not_found'}}")
    matched = [row for row in mapped if row["mapping_status"] == "matched"]
    matched_names = {row["program_name"] for row in matched}
    matched_ids = unique_ids(matched, "program_id", mapped_path)
    if not matched_ids <= nc_ids:
        raise ValueError("매칭 결과에 원본 NC 파일에 없는 program_id가 있습니다")
    issue_counts = Counter(row["issue_type"] for row in issues)
    if issue_counts["actual_only"] != statuses["not_found"] or issue_counts["ambiguous"] != statuses["ambiguous"]:
        raise ValueError("매칭 이슈 파일과 매칭 결과의 상태별 건수가 다릅니다")

    excluded = Counter()
    eligible: dict[str, dict[str, str]] = {}
    for row in matched:
        key = program_id(row["program_id"])
        seconds = number(row["run_seconds_total"])
        clean = number(row["clean_execution_count"])
        if seconds is None or seconds < 0:
            excluded["invalid_target"] += 1
        elif clean is not None and clean < 1:
            excluded["no_clean_execution"] += 1
        elif key not in feature_ids:
            excluded["no_feature"] += 1
        else:
            eligible[key] = row

    if training_ids != set(eligible):
        raise ValueError("학습 CSV의 program_id가 현재 매칭·Feature·정상 실행 조건과 다릅니다. 학습 CSV를 재생성하세요")
    for row in training:
        key = program_id(row["program_id"])
        actual = number(row["run_seconds_total"])
        expected = number(eligible[key]["run_seconds_total"])
        if actual is None or not math.isclose(actual, expected, rel_tol=1e-9, abs_tol=1e-6):
            raise ValueError(f"학습 Target과 매칭 결과의 실행시간이 다릅니다: {key}")

    nc_without_target = nc_ids - matched_ids
    target_filenames = {row["program_file"].strip().casefold() for row in raw_targets}
    nc_without_filename = {key for key in nc_without_target if key.split("/")[-1] not in target_filenames}
    if issue_counts["nc_only"] != len(nc_without_filename):
        raise ValueError("매칭 이슈 파일의 nc_only 건수가 현재 NC 원본과 다릅니다")
    all_times = [value for row in raw_targets if (value := number(row["run_seconds_total"])) is not None]
    training_times = [number(eligible[key]["run_seconds_total"]) for key in training_ids]
    all_seconds = sum(all_times)
    training_seconds = sum(training_times)
    parsed_status = Counter(row["status"] for row in parsed)

    summary = {
        "작업번호": dataset,
        "원본 NC 파일(개)": len(nc_files),
        "NC 파싱 성공(개)": parsed_status["ok"],
        "실측 로그에 등장한 프로그램(개)": len(raw_targets),
        "실측 프로그램 실행 기록(건)": sum(count(row["execution_count"], "execution_count") for row in raw_targets),
        "프로그램 변경으로 종료된 실행(건)": sum(count(row["clean_execution_count"], "clean_execution_count") for row in raw_targets),
        "그 외 종료 사유의 실행(건)": sum(count(row["interrupted_execution_count"], "interrupted_execution_count") for row in raw_targets),
        "NC 파일과 연결된 실측 프로그램(개)": len(matched_names),
        "NC 파일과 연결되지 않은 실측 프로그램(개)": statuses["ambiguous"] + statuses["not_found"],
        "학습에 사용한 프로그램(개)": len(training),
        "학습에서 제외한 실측 프로그램(개)": statuses["ambiguous"] + statuses["not_found"] + sum(excluded.values()),
        "실측 프로그램의 누적 실행시간 합계(시간)": round(all_seconds / 3600, 3),
        "학습 프로그램의 누적 실행시간 합계(시간)": round(training_seconds / 3600, 3),
        "전체 실측 실행시간 중 학습에 포함된 비율(%)": percentage(training_seconds, all_seconds),
        "실행시간이 없거나 숫자가 아닌 실측 프로그램(개)": len(raw_targets) - len(all_times),
        "실측 프로그램 1개당 평균 누적 실행시간(분)": average_minutes(all_times),
        "학습 프로그램 1개당 평균 누적 실행시간(분)": average_minutes(training_times),
    }

    if summary["실측 프로그램 실행 기록(건)"] != summary["프로그램 변경으로 종료된 실행(건)"] + summary["그 외 종료 사유의 실행(건)"]:
        raise ValueError("정상/중단 실행 건수 합계가 전체 실행 건수와 다릅니다")
    if len(nc_files) != len(matched_ids) + len(nc_without_target):
        raise ValueError("NC 파일 수와 매칭 상태별 합계가 다릅니다")
    if len(raw_targets) != len(matched_names) + statuses["ambiguous"] + statuses["not_found"]:
        raise ValueError("실측 프로그램 수와 매칭 상태별 합계가 다릅니다")
    if len(matched) != len(training) + sum(excluded.values()):
        raise ValueError("매칭된 NC 프로그램 수와 학습·제외 프로그램 합계가 다릅니다")

    parse_by_id = {program_id(row["relative_path"]): row for row in parsed}
    nc_by_process = defaultdict(set)
    for key in nc_ids:
        nc_by_process["/".join(key.split("/")[:-1])].add(key)
    matched_by_process = defaultdict(list)
    for row in matched:
        matched_by_process[row["process_folder"]].append(row)

    process_rows = []
    for process in sorted(nc_by_process):
        process_ids = nc_by_process[process]
        process_matched = matched_by_process[process]
        process_training = [
            eligible[key]
            for key in training_ids
            if "/".join(key.split("/")[:-1]) == process
        ]
        process_training_times = [number(row["run_seconds_total"]) for row in process_training]
        process_train_total = sum(process_training_times)
        process_rows.append({
            "작업번호": dataset,
            "공정": process,
            "원본 NC 파일(개)": len(process_ids),
            "NC 파싱 성공(개)": sum(parse_by_id[key]["status"] == "ok" for key in process_ids),
            "NC 파일과 연결된 실측 프로그램(개)": len(process_matched),
            "실측 프로그램에 연결되지 않은 NC 파일(개)": len(process_ids - matched_ids),
            "학습에 사용한 프로그램(개)": len(process_training),
            "학습 프로그램의 누적 실행시간 합계(시간)": round(process_train_total / 3600, 3),
            "학습 프로그램 1개당 평균 누적 실행시간(분)": average_minutes(process_training_times),
        })

    if sum(row["원본 NC 파일(개)"] for row in process_rows) != len(nc_files) or sum(row["학습에 사용한 프로그램(개)"] for row in process_rows) != len(training):
        raise ValueError("공정별 집계가 전체 통계와 다릅니다")

    destination = output_dir or analysis_root / "통계"
    overview_path = destination / "전처리_요약통계.csv"
    process_path = destination / "공정별_요약통계.csv"
    write_rows(overview_path, [summary])
    write_rows(process_path, process_rows)
    return overview_path, process_path


def main() -> None:
    """Read command-line options and write two statistics CSVs for one work order."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default=DATASET_NAME, help="작업번호. 기본값은 common/paths.py의 DATASET_NAME")
    parser.add_argument("--output-dir", type=Path, help="결과 폴더. 기본값은 분석 데이터/<작업번호>/통계")
    args = parser.parse_args()
    for path in build_statistics(args.dataset, args.output_dir):
        print(path)


if __name__ == "__main__":
    main()
