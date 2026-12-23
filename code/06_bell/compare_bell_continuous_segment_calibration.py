"""계산 구간 수에 따른 추가 보정을 기존 합계 비율 보정과 교차 검증한다.

실행: python3 -B /home/aivill/toolpath/code/06_bell/compare_bell_continuous_segment_calibration.py
입력: bell/test/bell_continuous/bell_continuous_<작업번호>_v06/program_comparison.csv
출력: bell/test/bell_continuous_segment_calibration_v06/<작업번호>/ 및 통합 요약
"""

import argparse
import math
from pathlib import Path
from tempfile import TemporaryDirectory

from compare_bell_continuous_calibration import ROOT, WORK_ORDERS, calibrate, read_programs
from compare_bell_continuous_wape_calibration import EXPECTED_COUNTS
from compare_bell_telemetry import rows as csv_rows
from estimate_bell_time import normalize_id, write_rows


METHODS = ("original", "sum_ratio", "segment_adjusted")


def read_input(path, job):
    """기존 검증 표본에 계산 구간 수를 연결한다."""
    programs = read_programs(path, job)
    if len(programs) != EXPECTED_COUNTS[job]:
        raise ValueError(f"{path}: 매칭 프로그램 {len(programs)}개, 예상 {EXPECTED_COUNTS[job]}개")
    counts = {}
    for row in csv_rows(path, "program_id", "status", "planned_segments"):
        if row["status"] == "matched":
            count = int(row["planned_segments"])
            if count <= 0:
                raise ValueError(f"{path}: 계산 구간 수가 유효하지 않습니다. {row['program_id']}")
            counts[normalize_id(row["program_id"])] = count
    return [{**row, "planned_segments": counts[normalize_id(row["program_id"])]} for row in programs]


def fit_segment_adjustment(training, sum_ratio):
    """학습 표본에서 구간 수 로그에 대한 실측/예측 비율의 가중 기울기를 구한다."""
    points = [
        (math.log(row["planned_segments"]), row["original_minutes"], row["v06_actual_minutes"])
        for row in training
    ]
    total_weight = math.fsum(predicted for _, predicted, _ in points)
    center = math.fsum(x * predicted for x, predicted, _ in points) / total_weight
    variance = math.fsum(predicted * (x - center) ** 2 for x, predicted, _ in points)
    slope = (
        math.fsum((x - center) * (actual - predicted * sum_ratio) for x, predicted, actual in points) / variance
        if variance else 0.0
    )
    return center, slope, min(x for x, _, _ in points), max(x for x, _, _ in points)


def compare_fold(programs, holdout):
    """평가 작업번호를 제외해 보정계수를 적합하고 해당 작업의 예측에 적용한다."""
    baseline_rows, training_info = calibrate(programs, holdout)
    training = [row for job, rows in programs.items() if job != holdout for row in rows]
    sum_ratio = training_info["calibration_factor"]
    center, slope, lower, upper = fit_segment_adjustment(training, sum_ratio)
    if min(sum_ratio + slope * (x - center) for x in (lower, upper)) <= 0:
        raise ValueError(f"{holdout}: 학습 구간 수 범위에 0 이하의 보정계수가 있습니다.")

    details = []
    for row in baseline_rows:
        count = row["planned_segments"]
        log_count = math.log(count)
        # shortcut: 학습 범위 밖의 구간 수에는 끝점 계수를 사용한다. 추가 학습 표본 확보 시 재평가한다.
        used = min(max(log_count, lower), upper)
        factor = sum_ratio + slope * (used - center)
        actual = row["v06_actual_minutes"]
        adjusted = row["original_minutes"] * factor
        details.append({
            "work_order": holdout,
            "program_id": row["program_id"],
            "planned_segments": count,
            "v06_actual_minutes": actual,
            "original_minutes": row["original_minutes"],
            "original_error_minutes": row["original_error_minutes"],
            "sum_ratio_factor": sum_ratio,
            "sum_ratio_minutes": row["calibrated_minutes"],
            "sum_ratio_error_minutes": row["calibrated_error_minutes"],
            "segment_adjusted_factor": factor,
            "segment_adjusted_minutes": adjusted,
            "segment_adjusted_error_minutes": adjusted - actual,
            "outside_training_range": int(used != log_count),
        })
    metadata = {
        "training_work_orders": training_info["training_work_orders"],
        "training_programs": training_info["training_programs"],
        "sum_ratio_factor": sum_ratio,
        "segment_log_center": center,
        "segment_log_slope": slope,
    }
    return details, metadata


def summarize(rows, job="", training=None):
    """같은 v06 실측을 분모로 세 방식의 WAPE와 합산 오차율을 집계한다."""
    actual = math.fsum(row["v06_actual_minutes"] for row in rows)
    summary = {
        "scope": "work_order" if job else "overall",
        "work_order": job,
        **dict.fromkeys(("training_work_orders", "training_programs", "sum_ratio_factor",
                         "segment_log_center", "segment_log_slope")),
        **(training or {}),
        "compared_programs": len(rows),
        "outside_training_range_programs": sum(row["outside_training_range"] for row in rows),
        "v06_actual_minutes": actual,
    }
    for method in METHODS:
        errors = [row[f"{method}_error_minutes"] for row in rows]
        summary[f"{method}_total_minutes"] = math.fsum(row[f"{method}_minutes"] for row in rows)
        summary[f"{method}_wape_pct"] = 100 * math.fsum(map(abs, errors)) / actual
        summary[f"{method}_signed_error_pct"] = 100 * math.fsum(errors) / actual
    summary["segment_adjusted_minus_sum_ratio_wape_pp"] = (
        summary["segment_adjusted_wape_pct"] - summary["sum_ratio_wape_pct"]
    )
    return summary


def self_check():
    """평가 실측을 바꿔도 계수나 예측값이 바뀌지 않는지 점검한다."""
    programs = {
        "train": [
            {"program_id": "A", "planned_segments": 10, "v06_actual_minutes": 10.0, "original_minutes": 10.0},
            {"program_id": "B", "planned_segments": 100, "v06_actual_minutes": 8.0, "original_minutes": 10.0},
        ],
        "test": [
            {"program_id": "C", "planned_segments": 1000, "v06_actual_minutes": 7.0, "original_minutes": 10.0},
        ],
    }
    details, training = compare_fold(programs, "test")
    assert training["segment_log_slope"] < 0
    assert details[0]["outside_training_range"] == 1
    assert math.isclose(details[0]["segment_adjusted_minutes"], 8.0)
    programs["test"][0]["v06_actual_minutes"] = 700.0
    changed, changed_training = compare_fold(programs, "test")
    assert changed_training == training
    assert changed[0]["segment_adjusted_minutes"] == details[0]["segment_adjusted_minutes"]


def main():
    """5회 교차검증 결과를 방식 폴더 아래 작업번호별로 저장한다."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=ROOT)
    parser.add_argument("--continuous-root", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--self-check", action="store_true")
    args = parser.parse_args()
    if args.self_check:
        self_check()
        return

    tests = args.project_root / "bell/test"
    inputs = args.continuous_root or tests / "bell_continuous"
    output = args.output_dir or tests / "bell_continuous_segment_calibration_v06"
    if output.exists():
        parser.error(f"출력 폴더가 이미 있습니다. {output}")

    programs = {
        job: read_input(inputs / f"bell_continuous_{job}_v06" / "program_comparison.csv", job)
        for job in WORK_ORDERS
    }
    folds = {job: compare_fold(programs, job) for job in WORK_ORDERS}
    reports = [summarize(rows, job, training) for job, (rows, training) in folds.items()]
    overall = summarize([row for rows, _ in folds.values() for row in rows])

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        stage = Path(temp) / "result"
        stage.mkdir()
        for report in reports:
            job = report["work_order"]
            rows, _ = folds[job]
            folder = stage / job
            folder.mkdir()
            write_rows(folder / "program_comparison.csv", rows, tuple(rows[0]))
            write_rows(folder / "wape_summary.csv", [report], tuple(report))
        write_rows(stage / "wape_summary.csv", [overall, *reports], tuple(overall))
        stage.rename(output)
    print(output, flush=True)


if __name__ == "__main__":
    main()
