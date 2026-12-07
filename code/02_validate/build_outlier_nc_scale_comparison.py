"""Compare machining-time outlier candidates with NC program scale features.

실행 예시
---------
python "D:\\toolpath\\code\\02_validate\\build_outlier_nc_scale_comparison.py"
"""

from __future__ import annotations

import csv
import statistics
from pathlib import Path


ANALYSIS_ROOT = Path(r"D:\toolpath\analysis")
DATASET_ROOT = ANALYSIS_ROOT / "model1" / "datasets"
DEFAULT_OUTPUT = Path(r"C:\Users\admin\Downloads\program_time_outlier_nc_scale_comparison.csv")
SUMMARY_OUTPUT = Path(r"C:\Users\admin\Downloads\program_time_outlier_inquiry_summary.csv")
NC_SCALE_OUTPUT = Path(r"C:\Users\admin\Downloads\program_time_outlier_nc_scale_table.csv")
TIME_FIT_OUTPUT = Path(r"C:\Users\admin\Downloads\program_time_outlier_time_fit_table.csv")
SUPPLIER_INQUIRY_OUTPUT = Path(r"C:\Users\admin\Downloads\program_time_outlier_supplier_inquiry_table.csv")
FEATURE_COLUMNS = (
    "motion_block_count",
    "total_move_distance",
    "nc_line_count",
    "tool_call_count",
)


def to_float(value: str | None) -> float | None:
    """Convert a CSV value to a finite float when possible."""
    try:
        number = float(str(value or "").strip())
    except (TypeError, ValueError):
        return None
    return number if number == number and abs(number) != float("inf") else None


def read_csv(path: Path) -> list[dict[str, str]]:
    """Read one UTF-8 CSV into row dictionaries."""
    with path.open("r", encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


def match_training_row(
    candidate: dict[str, str], training_by_id: dict[str, dict[str, str]], training_rows: list[dict[str, str]]
) -> tuple[dict[str, str], str]:
    """Match one validation candidate to its current training row."""
    candidate_program_id = candidate.get("program_id", "")
    row = training_by_id.get(candidate_program_id)
    if row is not None:
        return row, "program_id"
    same_file_rows = [
        item
        for item in training_rows
        if str(item.get("program_file") or "").casefold()
        == str(candidate.get("program_file") or "").casefold()
    ]
    if len(same_file_rows) != 1:
        raise ValueError(
            f"학습 CSV에서 이상치 후보를 유일하게 찾지 못했습니다: {candidate_program_id}"
        )
    return same_file_rows[0], "program_file_unique_fallback"


def percentile_rank(value: float, values: list[float]) -> float | None:
    """Return an inclusive percentile rank for one value in a reference set."""
    if not values:
        return None
    return 100.0 * sum(item <= value for item in values) / len(values)


def median_ratio(rows: list[dict[str, str]], denominator_column: str) -> float | None:
    """Calculate median minutes per positive NC-scale unit in peer rows."""
    ratios = []
    for row in rows:
        minutes = to_float(row.get("run_minutes_total"))
        denominator = to_float(row.get(denominator_column))
        if minutes is not None and denominator is not None and denominator > 0:
            ratios.append(minutes / denominator)
    return statistics.median(ratios) if ratios else None


def mean_ratio(rows: list[dict[str, str]], denominator_column: str) -> float | None:
    """Calculate mean minutes per positive NC-scale unit in normal peer rows."""
    ratios = []
    for row in rows:
        minutes = to_float(row.get("run_minutes_total"))
        denominator = to_float(row.get(denominator_column))
        if minutes is not None and denominator is not None and denominator > 0:
            ratios.append(minutes / denominator)
    return statistics.fmean(ratios) if ratios else None


def expected_minutes(value: float | None, minutes_per_unit: float | None) -> float | None:
    """Estimate program time from a peer median unit-time ratio."""
    if value is None or minutes_per_unit is None:
        return None
    return value * minutes_per_unit


def mean_value(rows: list[dict[str, str]], column: str) -> float | None:
    """Calculate the arithmetic mean of one numeric peer Feature."""
    values = [value for value in (to_float(row.get(column)) for row in rows) if value is not None]
    return statistics.fmean(values) if values else None


def ratio_or_none(numerator: float | None, denominator: float | None) -> float | None:
    """Divide two values only when the denominator is positive."""
    if numerator is None or denominator is None or denominator <= 0:
        return None
    return numerator / denominator


def classify_candidate(
    actual_minutes: float,
    lower_bound: float | None,
    upper_bound: float | None,
    motion_percentile: float | None,
    distance_percentile: float | None,
    actual_to_expected_motion: float | None,
    actual_to_expected_distance: float | None,
) -> str:
    """Assign a review direction without treating a statistical candidate as an error."""
    scale_is_large = (motion_percentile or 0) >= 90 and (distance_percentile or 0) >= 90
    expected_ratios = [
        ratio for ratio in (actual_to_expected_motion, actual_to_expected_distance) if ratio is not None
    ]
    ratio_median = statistics.median(expected_ratios) if expected_ratios else None
    if upper_bound is not None and actual_minutes > upper_bound:
        if expected_ratios and min(expected_ratios) <= 0.75 and max(expected_ratios) >= 1.5:
            return "명령·거리 기준 상충: NC 규모 산정 검토"
        if scale_is_large and ratio_median is not None and ratio_median >= 1.5:
            return "NC 규모 큼 + 시간 비율 높음: 실행 이력·매칭 확인"
        if scale_is_large:
            return "NC 규모가 커 장시간일 가능성"
        if ratio_median is not None and ratio_median >= 1.5:
            return "NC 규모 대비 장시간: 실행 이력·매칭 확인"
        return "장시간 후보: NC 규모와 실행 이력 확인"
    if lower_bound is not None and actual_minutes < lower_bound:
        if ratio_median is not None and ratio_median <= 0.7:
            return "NC 규모 대비 단시간: 로그 누락·매칭 확인"
        return "단시간 후보: NC 규모와 실행 이력 확인"
    return "통계 기준 재확인"


def build_rows() -> list[dict[str, object]]:
    """Join time-outlier candidates to training features and calculate peer comparisons."""
    output_rows = []
    for candidate_path in sorted(ANALYSIS_ROOT.glob("*/validation/program_time_outlier_candidates.csv")):
        work_order = candidate_path.parent.parent.name
        training_path = DATASET_ROOT / f"model1_training_{work_order}.csv"
        if not training_path.is_file():
            raise FileNotFoundError(f"학습 CSV를 찾지 못했습니다: {training_path}")
        training_rows = read_csv(training_path)
        training_by_id = {row.get("program_id", ""): row for row in training_rows}
        candidates = [
            row for row in read_csv(candidate_path) if row.get("metric") == "run_minutes_total"
        ]
        matched_candidates = [
            (candidate, *match_training_row(candidate, training_by_id, training_rows))
            for candidate in candidates
        ]
        outlier_program_ids = {row.get("program_id", "") for _, row, _ in matched_candidates}
        for candidate, row, feature_match_method in matched_candidates:
            candidate_program_id = candidate.get("program_id", "")
            program_id = row.get("program_id", "")
            actual_minutes = to_float(row.get("run_minutes_total"))
            lower_bound = to_float(candidate.get("lower_bound"))
            upper_bound = to_float(candidate.get("upper_bound"))
            scope = candidate.get("reference_scope", "")
            reference_rows = (
                [item for item in training_rows if item.get("process_folder") == row.get("process_folder")]
                if scope == "process_folder"
                else list(training_rows)
            )
            peer_rows = [
                item for item in reference_rows if item.get("program_id") not in outlier_program_ids
            ]
            values = {column: to_float(row.get(column)) for column in FEATURE_COLUMNS}
            percentiles = {
                column: percentile_rank(
                    values[column],
                    [value for value in (to_float(item.get(column)) for item in reference_rows) if value is not None],
                )
                if values[column] is not None
                else None
                for column in FEATURE_COLUMNS
            }
            minutes_per_motion = mean_ratio(peer_rows, "motion_block_count")
            minutes_per_distance = mean_ratio(peer_rows, "total_move_distance")
            expected_by_motion = expected_minutes(values["motion_block_count"], minutes_per_motion)
            expected_by_distance = expected_minutes(values["total_move_distance"], minutes_per_distance)
            actual_to_expected_motion = ratio_or_none(actual_minutes, expected_by_motion)
            actual_to_expected_distance = ratio_or_none(actual_minutes, expected_by_distance)
            output_rows.append(
                {
                    "work_order": work_order,
                    "candidate_program_id": candidate_program_id,
                    "candidate_process_folder": candidate.get("process_folder", ""),
                    "program_id": program_id,
                    "process_folder": row.get("process_folder", ""),
                    "feature_match_method": feature_match_method,
                    "run_minutes_total": actual_minutes,
                    "peer_mean_run_minutes_total": mean_value(peer_rows, "run_minutes_total"),
                    "lower_bound": lower_bound,
                    "upper_bound": upper_bound,
                    "reference_scope": scope,
                    "reference_program_count": candidate.get("reference_program_count", ""),
                    "comparison_program_count": len(peer_rows),
                    "motion_block_count": values["motion_block_count"],
                    "peer_mean_motion_block_count": mean_value(peer_rows, "motion_block_count"),
                    "motion_block_percentile": percentiles["motion_block_count"],
                    "total_move_distance": values["total_move_distance"],
                    "peer_mean_total_move_distance": mean_value(peer_rows, "total_move_distance"),
                    "total_move_distance_percentile": percentiles["total_move_distance"],
                    "nc_line_count": values["nc_line_count"],
                    "nc_line_count_percentile": percentiles["nc_line_count"],
                    "tool_call_count": values["tool_call_count"],
                    "tool_call_count_percentile": percentiles["tool_call_count"],
                    "expected_minutes_by_motion": expected_by_motion,
                    "milliseconds_per_motion": ratio_or_none(actual_minutes * 60000 if actual_minutes is not None else None, values["motion_block_count"]),
                    "peer_mean_milliseconds_per_motion": minutes_per_motion * 60000 if minutes_per_motion is not None else None,
                    "actual_to_expected_motion": actual_to_expected_motion,
                    "expected_minutes_by_distance": expected_by_distance,
                    "milliseconds_per_distance": ratio_or_none(actual_minutes * 60000 if actual_minutes is not None else None, values["total_move_distance"]),
                    "peer_mean_milliseconds_per_distance": minutes_per_distance * 60000 if minutes_per_distance is not None else None,
                    "actual_to_expected_distance": actual_to_expected_distance,
                    "review_direction": classify_candidate(
                        actual_minutes or 0,
                        lower_bound,
                        upper_bound,
                        percentiles["motion_block_count"],
                        percentiles["total_move_distance"],
                        actual_to_expected_motion,
                        actual_to_expected_distance,
                    ),
                }
            )
    return output_rows


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    """Write comparison rows as a UTF-8 CSV file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0]) if rows else []
    with path.open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def write_inquiry_summary(path: Path, rows: list[dict[str, object]]) -> None:
    """Write the compact numerical table for supplier outlier inquiries."""
    fields = [
        "work_order", "program_id", "run_minutes_total", "reference_scope", "reference_program_count",
        "comparison_program_count",
        "motion_block_count", "peer_mean_motion_block_count",
        "total_move_distance", "peer_mean_total_move_distance",
        "milliseconds_per_motion", "peer_mean_milliseconds_per_motion", "actual_to_expected_motion",
        "milliseconds_per_distance", "peer_mean_milliseconds_per_distance", "actual_to_expected_distance",
    ]
    compact_rows = [{field: row.get(field, "") for field in fields} for row in rows]
    write_csv(path, compact_rows)


def rounded(value: object, digits: int = 2) -> object:
    """Round numeric output values while preserving blank values and identifiers."""
    return round(float(value), digits) if isinstance(value, (int, float)) else value


def write_supplier_tables(rows: list[dict[str, object]]) -> None:
    """Write the agreed NC-scale and time-fit inquiry tables with Korean headers."""
    nc_scale_fields = [
        "작업번호", "프로그램", "실제 가동시간(분)", "비교 프로그램 수", "이동 명령 수",
        "동종 평균 이동 명령 수", "전체 이동거리", "동종 평균 이동거리",
    ]
    time_fit_fields = [
        "작업번호", "프로그램", "실제 가동시간(분)", "비교 프로그램 수",
        "명령당 시간(ms)", "동종 평균 명령당 시간(ms)", "평균 대비 배수(명령)",
        "거리당 시간(ms)", "동종 평균 거리당 시간(ms)", "평균 대비 배수(거리)",
    ]
    nc_scale_rows = []
    time_fit_rows = []
    for row in rows:
        identifier = row.get("program_id", "")
        nc_scale_rows.append(
            {
                "작업번호": row.get("work_order", ""),
                "프로그램": identifier,
                "실제 가동시간(분)": rounded(row.get("run_minutes_total")),
                "비교 프로그램 수": row.get("comparison_program_count", ""),
                "이동 명령 수": rounded(row.get("motion_block_count"), 0),
                "동종 평균 이동 명령 수": rounded(row.get("peer_mean_motion_block_count")),
                "전체 이동거리": rounded(row.get("total_move_distance")),
                "동종 평균 이동거리": rounded(row.get("peer_mean_total_move_distance")),
            }
        )
        time_fit_rows.append(
            {
                "작업번호": row.get("work_order", ""),
                "프로그램": identifier,
                "실제 가동시간(분)": rounded(row.get("run_minutes_total")),
                "비교 프로그램 수": row.get("comparison_program_count", ""),
                "명령당 시간(ms)": rounded(row.get("milliseconds_per_motion")),
                "동종 평균 명령당 시간(ms)": rounded(row.get("peer_mean_milliseconds_per_motion")),
                "평균 대비 배수(명령)": rounded(row.get("actual_to_expected_motion")),
                "거리당 시간(ms)": rounded(row.get("milliseconds_per_distance")),
                "동종 평균 거리당 시간(ms)": rounded(row.get("peer_mean_milliseconds_per_distance")),
                "평균 대비 배수(거리)": rounded(row.get("actual_to_expected_distance")),
            }
        )
    write_csv(NC_SCALE_OUTPUT, nc_scale_rows)
    write_csv(TIME_FIT_OUTPUT, time_fit_rows)


def one_decimal(value: object) -> str:
    """Format one numeric inquiry value to exactly one decimal place."""
    return f"{float(value):.1f}" if isinstance(value, (int, float)) else ""


def write_supplier_inquiry_table(rows: list[dict[str, object]]) -> None:
    """Write the final eight-column supplier inquiry table."""
    fields = [
        "작업번호", "프로그램", "실제 가동시간(분)", "동일 공정 평균 시간(분)",
        "이동 명령 수", "동일 공정 평균 이동 명령 수",
        "명령당 시간(ms)", "동일 공정 평균 명령당 시간(ms)",
    ]
    inquiry_rows = [
        {
            "작업번호": row.get("work_order", ""),
            "프로그램": row.get("program_id", ""),
            "실제 가동시간(분)": one_decimal(row.get("run_minutes_total")),
            "동일 공정 평균 시간(분)": one_decimal(row.get("peer_mean_run_minutes_total")),
            "이동 명령 수": one_decimal(row.get("motion_block_count")),
            "동일 공정 평균 이동 명령 수": one_decimal(row.get("peer_mean_motion_block_count")),
            "명령당 시간(ms)": one_decimal(row.get("milliseconds_per_motion")),
            "동일 공정 평균 명령당 시간(ms)": one_decimal(row.get("peer_mean_milliseconds_per_motion")),
        }
        for row in rows
    ]
    write_csv(SUPPLIER_INQUIRY_OUTPUT, inquiry_rows)


def main() -> None:
    """Create the outlier and NC-scale comparison CSV."""
    rows = build_rows()
    write_csv(DEFAULT_OUTPUT, rows)
    write_inquiry_summary(SUMMARY_OUTPUT, rows)
    write_supplier_tables(rows)
    write_supplier_inquiry_table(rows)
    print(f"rows={len(rows)}")
    print(f"output={DEFAULT_OUTPUT}")
    print(f"summary_output={SUMMARY_OUTPUT}")
    print(f"nc_scale_output={NC_SCALE_OUTPUT}")
    print(f"time_fit_output={TIME_FIT_OUTPUT}")
    print(f"supplier_inquiry_output={SUPPLIER_INQUIRY_OUTPUT}")


if __name__ == "__main__":
    main()
