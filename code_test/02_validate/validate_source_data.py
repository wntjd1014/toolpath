"""원천 NC와 실측 실행 데이터를 작업번호 단위로 검증한다.

Run: python code/02_validate/validate_source_data.py 26M2270D_F03
Run: python code/02_validate/validate_source_data.py 26M3210D_F03
Run: python code/02_validate/validate_source_data.py 26M3710Z_F03
Run: python code/02_validate/validate_source_data.py 26M4230D_F03
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
from collections import Counter
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
CODE_ROOT = Path(__file__).resolve().parents[1]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from common.paths import get_dataset_paths  # noqa: E402
from common.runtime_samples import SAMPLE_IDENTITY_COLUMNS, check_sample_identity  # noqa: E402


def read_csv(path: Path) -> list[dict[str, str]]:
    """UTF-8-SIG 또는 CP949 CSV를 읽는다."""
    for encoding in ("utf-8-sig", "utf-8", "cp949"):
        try:
            with path.open("r", newline="", encoding=encoding) as handle:
                return list(csv.DictReader(handle))
        except UnicodeDecodeError:
            continue
    raise UnicodeError(f"CSV 인코딩을 읽을 수 없습니다: {path}")


def number(value: str | None) -> float | None:
    """유한한 숫자만 float로 변환한다."""
    try:
        result = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def append_summary(rows: list[dict[str, object]], name: str, result: str, value: object, detail: str) -> None:
    """검증 요약 행을 추가한다."""
    rows.append({"check_name": name, "result": result, "value": value, "detail": detail})


def append_issue(
    rows: list[dict[str, object]],
    source: str,
    issue_type: str,
    issue_column: str,
    source_value: object,
    severity: str,
    detail: str,
    relative_path: str = "",
) -> None:
    """원천 데이터 검증 이슈 행을 추가한다."""
    rows.append(
        {
            "source": source,
            "relative_path": relative_path,
            "issue_type": issue_type,
            "issue_column": issue_column,
            "source_value": source_value,
            "severity": severity,
            "detail": detail,
        }
    )


def find_runtime_execution_file(machining_root: Path) -> Path | None:
    """시계열 데이터 안의 runtime_program_executions.csv를 하나 찾는다."""
    direct = machining_root / "runtime_program_executions.csv"
    if direct.is_file():
        return direct
    candidates = sorted(machining_root.rglob("runtime_program_executions.csv")) if machining_root.exists() else []
    return candidates[0] if len(candidates) == 1 else None


def validate_nc_files(nc_root: Path, summary: list[dict[str, object]], issues: list[dict[str, object]]) -> None:
    """원본 NC 파일 존재 여부와 파일명 중복을 검증한다."""
    nc_files = sorted(path for path in nc_root.rglob("*") if path.is_file() and path.suffix.casefold() == ".h")
    append_summary(summary, "nc_file_count", "pass" if nc_files else "error", len(nc_files), "원본 .H NC 파일 수")
    names = Counter(path.name.casefold() for path in nc_files)
    duplicate_names = {name: count for name, count in names.items() if count > 1}
    for name, count in duplicate_names.items():
        relative_paths = [
            str(path.relative_to(nc_root)).replace("\\", "/")
            for path in nc_files if path.name.casefold() == name
        ]
        source_file_name = Path(relative_paths[0]).name
        append_issue(
            issues, "nc_data", "duplicate_file_name", "program_file", source_file_name, "warning",
            f"같은 NC 파일명 {source_file_name}이 서로 다른 공정 경로에 {count}개 존재합니다.",
            "; ".join(relative_paths),
        )
    append_summary(
        summary, "duplicate_nc_file_name_count", "warning" if duplicate_names else "pass",
        len(duplicate_names), "서로 다른 경로에 중복된 NC 파일명 수",
    )


def validate_runtime_data(
    runtime_file: Path | None,
    dataset: str,
    summary: list[dict[str, object]],
    issues: list[dict[str, object]],
) -> None:
    """원본 프로그램 실행 로그의 키·시간·작업번호를 검증한다."""
    if runtime_file is None:
        append_summary(summary, "runtime_program_executions_file", "error", 0, "파일을 찾지 못했습니다.")
        return

    rows = read_csv(runtime_file)
    required = {"execution_key", "program_name", "work_order_no", "started_epoch", "ended_epoch", "run_seconds"}
    columns = set(rows[0]) if rows else set()
    missing = sorted(required - columns)
    if missing:
        append_summary(summary, "runtime_required_columns", "error", len(missing), f"누락 컬럼: {', '.join(missing)}")
        return

    append_summary(summary, "runtime_execution_row_count", "pass" if rows else "error", len(rows), "원본 프로그램 실행 로그 행 수")
    execution_keys = Counter(row.get("execution_key", "") for row in rows)
    duplicate_count = sum(count - 1 for key, count in execution_keys.items() if key and count > 1)
    append_summary(summary, "runtime_duplicate_execution_key_rows", "error" if duplicate_count else "pass", duplicate_count, "중복 execution_key 초과 행 수")

    non_numeric_time_count = 0
    active_missing_end_count = 0
    end_before_start_count = 0
    negative_run_seconds_count = 0
    wrong_work_order_count = 0
    for row in rows:
        program_name = row.get("program_name", "").replace("\\", "/").split("/")[-1]
        is_active = row.get("active", "").strip().casefold() in {"t", "true", "1", "y", "yes"}
        started = number(row.get("started_epoch"))
        ended = number(row.get("ended_epoch"))
        run_seconds = number(row.get("run_seconds"))
        raw_time_values = {
            "started_epoch": row.get("started_epoch", ""),
            "ended_epoch": row.get("ended_epoch", ""),
            "run_seconds": row.get("run_seconds", ""),
        }
        parsed_time_values = {
            "started_epoch": started,
            "ended_epoch": ended,
            "run_seconds": run_seconds,
        }
        invalid_columns = [name for name, value in parsed_time_values.items() if value is None]
        if invalid_columns:
            has_invalid_completed_time = False
            for column in invalid_columns:
                is_open_execution = is_active and column == "ended_epoch"
                if is_open_execution:
                    active_missing_end_count += 1
                else:
                    has_invalid_completed_time = True
                append_issue(
                    issues, "runtime_program_executions", "missing_or_non_numeric_time",
                    column, raw_time_values[column], "warning" if is_open_execution else "error",
                    (
                        "실행 중(active=t)인 기록이라 종료시각이 아직 없습니다."
                        if is_open_execution
                        else f"{column} 값이 비어 있거나 숫자로 변환되지 않습니다."
                    ),
                    program_name,
                )
            non_numeric_time_count += int(has_invalid_completed_time)
        if started is not None and ended is not None and ended < started:
            end_before_start_count += 1
            append_issue(issues, "runtime_program_executions", "end_before_start", "ended_epoch", row.get("ended_epoch", ""), "error", f"시작시각={row.get('started_epoch', '')}보다 종료시각이 빠릅니다.", program_name)
        if run_seconds is not None and run_seconds < 0:
            negative_run_seconds_count += 1
            append_issue(issues, "runtime_program_executions", "negative_run_seconds", "run_seconds", row.get("run_seconds", ""), "error", "운행시간이 음수입니다.", program_name)
        if row.get("work_order_no", "").strip() != dataset:
            wrong_work_order_count += 1
            append_issue(issues, "runtime_program_executions", "work_order_mismatch", "work_order_no", row.get("work_order_no", ""), "warning", "로그의 작업번호가 검증 대상과 다릅니다.", program_name)

    append_summary(summary, "runtime_missing_or_non_numeric_time_rows", "error" if non_numeric_time_count else "pass", non_numeric_time_count, "시작·종료·운행시간 중 비어 있거나 숫자 변환이 불가한 행 수")
    append_summary(summary, "runtime_active_execution_missing_end_rows", "warning" if active_missing_end_count else "pass", active_missing_end_count, "실행 중(active=t)이라 종료시각이 없는 행 수")
    append_summary(summary, "runtime_end_before_start_rows", "error" if end_before_start_count else "pass", end_before_start_count, "종료시각이 시작시각보다 빠른 행 수")
    append_summary(summary, "runtime_negative_run_seconds_rows", "error" if negative_run_seconds_count else "pass", negative_run_seconds_count, "운행시간이 음수인 행 수")
    append_summary(summary, "runtime_work_order_mismatch_rows", "warning" if wrong_work_order_count else "pass", wrong_work_order_count, "작업번호가 다른 실행 로그 행 수")


def validate_runtime_samples(
    samples_file: Path,
    summary: list[dict[str, object]],
    issues: list[dict[str, object]],
    *,
    work_order: str,
) -> None:
    """Validate sample identity and numeric fields required for cycle detection."""
    if not samples_file.is_file():
        append_summary(summary, "runtime_samples_file", "error", 0, "runtime_samples.csv를 찾지 못했습니다.")
        return
    rows = read_csv(samples_file)
    required = SAMPLE_IDENTITY_COLUMNS | {"program_name", "program_line", "epoch", "run_seconds_inc", "cut_seconds_inc", "tool_no"}
    columns = set(rows[0]) if rows else set()
    missing = sorted(required - columns)
    if missing:
        append_summary(summary, "runtime_samples_required_columns", "error", len(missing), f"누락 컬럼: {', '.join(missing)}")
        return
    optional_numeric = required - SAMPLE_IDENTITY_COLUMNS - {"epoch", "program_name"}
    invalid_count = sum(
        number(row.get("epoch")) is None
        or any(str(row.get(field) or "").strip() and number(row.get(field)) is None for field in optional_numeric)
        for row in rows
    )
    empty_program_count = sum(not str(row.get("program_name") or "").strip() for row in rows)
    first_rows_by_id: dict[int, int] = {}
    identity_counts: Counter[str] = Counter()
    for row_number, row in enumerate(rows, start=2):
        _, identity_errors = check_sample_identity(row, row_number, work_order, first_rows_by_id)
        for kind, column, detail in identity_errors:
            identity_counts[kind] += 1
            append_issue(issues, "runtime_samples", kind, column, row.get(column, ""), "error",
                         f"CSV {row_number}행. {detail}", samples_file.name)
    for kind, detail in (
        ("work_order_mismatch", "작업번호가 다르거나 비어 있는 샘플 행 수"),
        ("invalid_id", "정수 ID가 없는 샘플 행 수"),
        ("duplicate_id", "파일 내 기존 ID를 반복한 샘플 행 수"),
    ):
        count = identity_counts[kind]
        append_summary(summary, f"runtime_samples_{kind}_rows", "error" if count else "pass", count, detail)
    append_summary(summary, "runtime_samples_row_count", "pass" if rows else "error", len(rows), "회차 검출 입력 샘플 행 수")
    append_summary(summary, "runtime_samples_invalid_numeric_rows", "error" if invalid_count else "pass", invalid_count, "회차 검출 숫자 컬럼 오류 행 수")
    append_summary(summary, "runtime_samples_empty_program_rows", "warning" if empty_program_count else "pass", empty_program_count, "program_name 공란 행 수")
    if invalid_count:
        append_issue(issues, "runtime_samples", "invalid_numeric_value", "numeric_fields", invalid_count, "error", "회차 검출에 필요한 숫자 컬럼을 확인하세요.")


def write_csv(path: Path, rows: list[dict[str, object]], columns: list[str]) -> None:
    """빈 결과도 헤더를 유지해 UTF-8-SIG CSV로 저장한다."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def has_validation_errors(summary: list[dict[str, object]], issues: list[dict[str, object]]) -> bool:
    """검증 요약 또는 상세 이슈에 error가 있으면 True를 반환한다."""
    return any(row.get("result") == "error" for row in summary) or any(
        row.get("severity") == "error" for row in issues
    )


def main() -> int:
    """원천 데이터 검증 결과를 analysis 작업번호 validation 폴더에 저장한다."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work_order", help="작업번호. 예: 26M3210D_F03")
    parser.add_argument("--work-root", type=Path, help="data와 analysis 폴더가 있는 작업 루트")
    parser.add_argument("--runtime-root", type=Path, help="검증할 시계열 가공 번들 경로")
    args = parser.parse_args()

    paths = get_dataset_paths(args.work_order, args.work_root or PROJECT_ROOT, args.runtime_root)
    nc_root = paths.nc_root
    output_root = paths.analysis_root / "validation"
    summary: list[dict[str, object]] = []
    issues: list[dict[str, object]] = []

    validate_nc_files(nc_root, summary, issues)
    runtime_file = paths.runtime_csv_root / "runtime_program_executions.csv"
    validate_runtime_data(runtime_file if runtime_file.is_file() else None, args.work_order, summary, issues)
    validate_runtime_samples(paths.runtime_csv_root / "runtime_samples.csv", summary, issues, work_order=args.work_order)

    write_csv(output_root / "source_validation_summary.csv", summary, ["check_name", "result", "value", "detail"])
    write_csv(output_root / "source_validation_issues.csv", issues, ["source", "relative_path", "issue_type", "issue_column", "source_value", "severity", "detail"])
    error_count = sum(row.get("result") == "error" for row in summary)
    print(f"원천 데이터 검증 완료: {output_root} (error={error_count})")
    return 1 if has_validation_errors(summary, issues) else 0


if __name__ == "__main__":
    raise SystemExit(main())
