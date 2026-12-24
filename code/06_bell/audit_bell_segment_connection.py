"""기존 보정 CSV에서 계산 구간 수와 연속 가감속 연결 비율을 교차 집계한다.

실행: python -B code/06_bell/audit_bell_segment_connection.py
입력: bell/test/bell_continuous_connection_calibration_v06/<작업번호>/program_comparison.csv
출력: bell/test/bell_segment_connection_audit_v06/summary.csv 및 작업번호별 상세
"""

import argparse
import math
from collections import Counter
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory

from compare_bell_continuous_calibration import ROOT, WORK_ORDERS
from compare_bell_continuous_wape_calibration import EXPECTED_COUNTS
from compare_bell_telemetry import rows as csv_rows
from estimate_bell_time import normalize_id, number, write_rows


INPUT_FIELDS = (
    "work_order", "program_id", "planned_segments", "connection_ratio",
    "v06_actual_minutes", "connection_adjusted_minutes", "connection_adjusted_error_minutes",
)
GROUPS = ("at_or_below_median", "above_median")


def read_job(path, job):
    """저장된 보정 결과를 읽고 해당 작업번호의 표본 수와 필수 값을 확인한다."""
    seen = set()
    records = []
    for row in csv_rows(path, *INPUT_FIELDS):
        name = row["program_id"]
        key = normalize_id(name)
        count = number(row["planned_segments"])
        ratio = number(row["connection_ratio"])
        actual = number(row["v06_actual_minutes"])
        predicted = number(row["connection_adjusted_minutes"])
        error = number(row["connection_adjusted_error_minutes"])
        if (
            row["work_order"] != job or not key or key in seen
            or count is None or count < 1 or not count.is_integer()
            or ratio is None or not 0 <= ratio <= 1
            or actual is None or actual <= 0 or predicted is None or predicted <= 0 or error is None
            or not math.isclose(predicted - actual, error, rel_tol=0, abs_tol=0.000002)
        ):
            raise ValueError(f"{path}: 프로그램 식별자 또는 보정 수치 오류 ({name})")
        seen.add(key)
        records.append({
            "work_order": job, "program_id": name, "planned_segments": int(count),
            "connection_ratio": ratio, "v06_actual_minutes": actual,
            "connection_adjusted_minutes": predicted, "signed_error_minutes": error,
            "signed_error_pct": 100 * error / actual, "absolute_error_minutes": abs(error),
            "error_direction": "over" if error > 0 else "under" if error < 0 else "exact",
        })
    if len(records) != EXPECTED_COUNTS[job]:
        raise ValueError(f"{path}: v06 표본 {len(records)}개, 예상 {EXPECTED_COUNTS[job]}개")
    return records


def group_programs(records):
    """작업번호 내 두 지표의 중앙값을 각각 구해 네 조합으로 나눈다."""
    segment_cutoff = median(row["planned_segments"] for row in records)
    connection_cutoff = median(row["connection_ratio"] for row in records)
    groups = {(segments, connection): [] for segments in GROUPS for connection in GROUPS}
    for row in records:
        segments = GROUPS[row["planned_segments"] > segment_cutoff]
        connection = GROUPS[row["connection_ratio"] > connection_cutoff]
        row.update(segment_group=segments, connection_group=connection)
        groups[segments, connection].append(row)
    return groups, segment_cutoff, connection_cutoff


def summary_row(records, job, groups, cutoffs, job_error, overall_error):
    """과대·과소 건수, 합산 오차율, 절대오차와 기여도를 계산한다."""
    directions = Counter(row["error_direction"] for row in records)
    actual = math.fsum(row["v06_actual_minutes"] for row in records)
    signed = math.fsum(row["signed_error_minutes"] for row in records)
    absolute = math.fsum(row["absolute_error_minutes"] for row in records)
    return {
        "work_order": job, "segment_group": groups[0], "connection_group": groups[1],
        "job_median_planned_segments": cutoffs[0], "job_median_connection_ratio": cutoffs[1],
        "programs": len(records), "over_programs": directions["over"],
        "under_programs": directions["under"], "exact_programs": directions["exact"],
        "actual_minutes": actual, "signed_error_minutes": signed,
        "signed_error_pct": 100 * signed / actual if actual else None,
        "absolute_error_minutes": absolute, "wape_pct": 100 * absolute / actual if actual else None,
        "job_absolute_error_share_pct": 100 * absolute / job_error if job_error else None,
        "overall_absolute_error_share_pct": 100 * absolute / overall_error if overall_error else None,
    }


def self_check():
    """중앙값 동점 처리와 오차 방향 및 기여도 집계를 확인한다."""
    records = [
        {"planned_segments": count, "connection_ratio": ratio, "error_direction": direction,
         "v06_actual_minutes": 10, "signed_error_minutes": error, "absolute_error_minutes": abs(error)}
        for count, ratio, direction, error in ((2, 0.1, "under", -2), (2, 0.1, "over", 1), (8, 0.4, "over", 3))
    ]
    groups, segments, connection = group_programs(records)
    key = (GROUPS[0], GROUPS[0])
    result = summary_row(groups[key], "test", key, (segments, connection), 6, 12)
    assert len(groups) == 4 and sum(map(len, groups.values())) == 3
    assert result["over_programs"] == result["under_programs"] == 1
    assert result["signed_error_pct"] == -5 and result["overall_absolute_error_share_pct"] == 25


def main():
    """작업번호 5개와 전체 요약을 별도 폴더에 저장한다."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=ROOT)
    parser.add_argument("--calibration-root", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--self-check", action="store_true")
    args = parser.parse_args()
    if args.self_check:
        self_check()
        return

    tests = args.project_root / "bell/test"
    source = args.calibration_root or tests / "bell_continuous_connection_calibration_v06"
    output = args.output_dir or tests / "bell_segment_connection_audit_v06"
    if output.exists():
        parser.error(f"출력 폴더가 이미 있습니다. {output}")

    jobs = {job: read_job(source / job / "program_comparison.csv", job) for job in WORK_ORDERS}
    all_records = [row for records in jobs.values() for row in records]
    overall_error = math.fsum(row["absolute_error_minutes"] for row in all_records)
    results = [summary_row(all_records, "", ("all", "all"), (None, None), None, overall_error)]
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        stage = Path(temp) / "result"
        stage.mkdir()
        for job, records in jobs.items():
            groups, segments, connection = group_programs(records)
            job_error = math.fsum(row["absolute_error_minutes"] for row in records)
            cutoffs = (segments, connection)
            report = [summary_row(records, job, ("all", "all"), cutoffs, job_error, overall_error)]
            report.extend(
                summary_row(group_rows, job, key, cutoffs, job_error, overall_error)
                for key, group_rows in groups.items()
            )
            results.extend(report)
            for row in records:
                row["overall_absolute_error_share_pct"] = (
                    100 * row["absolute_error_minutes"] / overall_error if overall_error else None
                )
            folder = stage / job
            folder.mkdir()
            write_rows(folder / "program_comparison.csv", records, tuple(records[0]))
            write_rows(folder / "summary.csv", report, tuple(report[0]))
        write_rows(stage / "summary.csv", results, tuple(results[0]))
        stage.rename(output)
    print(output, flush=True)


if __name__ == "__main__":
    main()
