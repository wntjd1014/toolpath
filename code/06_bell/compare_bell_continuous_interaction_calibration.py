"""기존 보정 CSV에서 로그 구간 수와 연결 비율의 상호작용을 교차 검증한다.

실행: python -B code/06_bell/compare_bell_continuous_interaction_calibration.py
입력: bell/test/bell_continuous_connection_calibration_v06/<작업번호>/program_comparison.csv
출력: bell/test/bell_continuous_interaction_calibration_v06/wape_summary.csv 및 작업번호별 상세
"""

import argparse
import math
from pathlib import Path
from tempfile import TemporaryDirectory

from audit_bell_segment_connection import read_job
from compare_bell_continuous_connection_calibration import compare_connections
from compare_bell_continuous_segment_calibration import ROOT, WORK_ORDERS, fit_segment_adjustment
from compare_bell_telemetry import rows as csv_rows
from estimate_bell_time import normalize_id, number, write_rows


def read_programs(path, job):
    """검증된 평가 행에 보정 전 연속 가감속 예측시간을 연결한다."""
    programs = read_job(path, job)
    original = {
        normalize_id(row["program_id"]): number(row["original_minutes"])
        for row in csv_rows(path, "program_id", "original_minutes")
    }
    for row in programs:
        minutes = original[normalize_id(row["program_id"])]
        if minutes is None or minutes <= 0:
            raise ValueError(f"{path}: 보정 전 예측시간 오류 ({row['program_id']})")
        row["original_minutes"] = minutes
    return programs


def fit_interaction(points):
    """기존 보정 잔차에 대해 상호작용 항 하나의 가중 기울기를 구한다."""
    variance = math.fsum(original * term**2 for original, term, _ in points)
    return math.fsum(term * residual for _, term, residual in points) / variance if variance else 0.0


def compare_fold(programs, holdout):
    """학습용 네 작업번호에서만 계수를 적합해 저장된 평가 예측에 더한다."""
    baseline, info = compare_connections(programs, holdout)
    training_jobs = [job for job in programs if job != holdout]
    training = [row for job in training_jobs for row in programs[job]]
    ratio = baseline[0]["sum_ratio_factor"]
    segment_center, segment_slope, segment_min, segment_max = fit_segment_adjustment(training, ratio)
    connection_center = info["connection_ratio_center"]
    connection_slope = info["connection_ratio_slope"]
    connection_min = info["connection_ratio_min"]
    connection_max = info["connection_ratio_max"]

    points = []
    for row in training:
        x = math.log(row["planned_segments"]) - segment_center
        y = row["connection_ratio"] - connection_center
        original = row["original_minutes"]
        baseline_minutes = original * (ratio + segment_slope * x + connection_slope * y)
        # 다른 평가 회차에서 저장된 잔차는 이번 평가 작업번호의 실측을 사용했을 수 있다.
        points.append((original, x * y, row["v06_actual_minutes"] - baseline_minutes))
    coefficient = fit_interaction(points)

    records = []
    for row in programs[holdout]:
        log_segments = math.log(row["planned_segments"])
        x = min(max(log_segments, segment_min), segment_max) - segment_center
        y = min(max(row["connection_ratio"], connection_min), connection_max) - connection_center
        term = x * y
        delta = row["original_minutes"] * coefficient * term
        predicted = row["connection_adjusted_minutes"] + delta
        if not math.isfinite(predicted) or predicted <= 0:
            raise ValueError(f"{holdout}/{row['program_id']}: 상호작용 적용 후 예측시간 오류")
        records.append({
            **row, "interaction_term": term, "interaction_coefficient": coefficient,
            "interaction_delta_minutes": delta, "interaction_adjusted_minutes": predicted,
            "interaction_adjusted_error_minutes": row["signed_error_minutes"] + delta,
        })
    return records, {
        "training_work_orders": ",".join(training_jobs), "training_programs": len(training),
        "segment_log_center": segment_center, "connection_ratio_center": connection_center,
        "interaction_coefficient": coefficient,
    }


def summarize(records, job="", fit=None):
    """같은 실측시간 합계를 분모로 기존·추가 보정의 오차율을 계산한다."""
    actual = math.fsum(row["v06_actual_minutes"] for row in records)
    result = {
        "work_order": job, "compared_programs": len(records), "v06_actual_minutes": actual,
        **dict.fromkeys(("training_work_orders", "training_programs", "segment_log_center",
                         "connection_ratio_center", "interaction_coefficient")),
        **(fit or {}),
    }
    for method, field in (("connection_adjusted", "signed_error_minutes"),
                          ("interaction_adjusted", "interaction_adjusted_error_minutes")):
        errors = [row[field] for row in records]
        result[f"{method}_wape_pct"] = 100 * math.fsum(map(abs, errors)) / actual
        result[f"{method}_signed_error_pct"] = 100 * math.fsum(errors) / actual
    result["interaction_minus_baseline_wape_pp"] = (
        result["interaction_adjusted_wape_pct"] - result["connection_adjusted_wape_pct"]
    )
    return result


def self_check():
    """단일 항 적합과 평가 실측 변경 시 계수·예측이 유지되는지 확인한다."""
    assert math.isclose(fit_interaction([(10.0, -0.2, -1.0), (20.0, 0.1, 1.0)]), 0.5)
    common = {"planned_segments": 10, "connection_ratio": 0.1, "original_minutes": 10.0}
    programs = {
        "train": [
            {**common, "program_id": "A", "v06_actual_minutes": 9.0},
            {**common, "program_id": "B", "v06_actual_minutes": 11.0},
        ],
        "test": [{**common, "program_id": "C", "v06_actual_minutes": 8.0,
                  "connection_adjusted_minutes": 10.0, "signed_error_minutes": 2.0}],
    }
    rows, fit = compare_fold(programs, "test")
    programs["test"][0].update(v06_actual_minutes=20.0, signed_error_minutes=-10.0)
    changed, changed_fit = compare_fold(programs, "test")
    assert fit == changed_fit
    assert rows[0]["interaction_adjusted_minutes"] == changed[0]["interaction_adjusted_minutes"] == 10.0


def main():
    """작업번호를 하나씩 제외한 다섯 회차의 상세 및 통합 비교표를 저장한다."""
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
    output = args.output_dir or tests / "bell_continuous_interaction_calibration_v06"
    if output.exists():
        parser.error(f"출력 폴더가 이미 있습니다. {output}")

    programs = {job: read_programs(source / job / "program_comparison.csv", job) for job in WORK_ORDERS}
    folds = {job: compare_fold(programs, job) for job in WORK_ORDERS}
    overall = summarize([row for records, _ in folds.values() for row in records])
    reports = [overall]
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        stage = Path(temp) / "result"
        stage.mkdir()
        for job, (records, fit) in folds.items():
            report = summarize(records, job, fit)
            reports.append(report)
            folder = stage / job
            folder.mkdir()
            write_rows(folder / "program_comparison.csv", records, tuple(records[0]))
            write_rows(folder / "wape_summary.csv", [report], tuple(report))
        write_rows(stage / "wape_summary.csv", reports, tuple(overall))
        stage.rename(output)
    print(output, flush=True)


if __name__ == "__main__":
    main()
