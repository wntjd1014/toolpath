"""구간 수 단독 보정에 연속 가감속 연결 비율을 추가해 교차 검증한다.

입력: bell/test/bell_continuous/bell_continuous_<작업번호>_v06/program_comparison.csv
출력: bell/test/bell_continuous_connection_calibration_v06/<작업번호>/ 및 통합 요약
"""

import argparse
import math
from pathlib import Path
from tempfile import TemporaryDirectory

from compare_bell_continuous_segment_calibration import (
    ROOT, WORK_ORDERS, compare_fold, fit_segment_adjustment, read_input,
)
from compare_bell_telemetry import rows as csv_rows
from estimate_bell_time import normalize_id, write_rows


TRAINING_FIELDS = ("training_work_orders", "training_programs", "connection_ratio_center",
                   "connection_ratio_slope", "connection_ratio_min", "connection_ratio_max")


def read_programs(path, job):
    """기존 평가 표본에 연결 경계 수를 계산 구간 수로 나눈 비율을 연결한다."""
    programs = read_input(path, job)
    boundaries = {
        normalize_id(row["program_id"]): int(row["carried_acceleration_boundaries"])
        for row in csv_rows(path, "program_id", "status", "carried_acceleration_boundaries")
        if row["status"] == "matched"
    }
    for row in programs:
        count = boundaries[normalize_id(row["program_id"])]
        if not 0 <= count < row["planned_segments"]:
            raise ValueError(f"{path}: 연결 경계 수가 유효하지 않습니다. {row['program_id']}")
        row["connection_ratio"] = count / row["planned_segments"]
    return programs


def compare_connections(programs, holdout):
    """네 작업번호에서 구간 수 보정의 잔차를 학습해 평가 작업 예측에 반영한다."""
    baseline, training_info = compare_fold(programs, holdout)
    training = [row for job, rows in programs.items() if job != holdout for row in rows]
    ratio_factor = training_info["sum_ratio_factor"]
    segment_center, segment_slope, _, _ = fit_segment_adjustment(training, ratio_factor)

    weight = math.fsum(r["original_minutes"] for r in training)
    center = math.fsum(r["original_minutes"] * r["connection_ratio"] for r in training) / weight
    lower = min(r["connection_ratio"] for r in training)
    upper = max(r["connection_ratio"] for r in training)
    variance = math.fsum(r["original_minutes"] * (r["connection_ratio"] - center) ** 2 for r in training)
    covariance_terms = []
    for row in training:
        segment_factor = ratio_factor + segment_slope * (math.log(row["planned_segments"]) - segment_center)
        error = row["v06_actual_minutes"] - row["original_minutes"] * segment_factor
        covariance_terms.append((row["connection_ratio"] - center) * error)
    slope = math.fsum(covariance_terms) / variance if variance > 0 else 0.0

    by_id = {normalize_id(row["program_id"]): row for row in programs[holdout]}
    details = []
    for row in baseline:
        ratio = by_id[normalize_id(row["program_id"])]["connection_ratio"]
        # shortcut: 학습 범위 밖의 연결 비율에는 가장 가까운 끝점의 보정을 적용한다.
        used = min(max(ratio, lower), upper)
        factor = row["segment_adjusted_factor"] + slope * (used - center)
        predicted = row["original_minutes"] * factor
        if not math.isfinite(predicted) or predicted <= 0:
            raise ValueError(f"{holdout}/{row['program_id']}: 연결 비율 적용 후 예측시간이 유효하지 않습니다.")
        details.append({
            **row,
            "connection_ratio": ratio,
            "connection_ratio_used": used,
            "outside_connection_training_range": int(used != ratio),
            "connection_adjusted_factor": factor,
            "connection_adjusted_minutes": predicted,
            "connection_adjusted_error_minutes": predicted - row["v06_actual_minutes"],
        })
    return details, {
        "training_work_orders": training_info["training_work_orders"],
        "training_programs": training_info["training_programs"],
        "connection_ratio_center": center,
        "connection_ratio_slope": slope,
        "connection_ratio_min": lower,
        "connection_ratio_max": upper,
    }


def summarize(rows, job="", training=None):
    """같은 v06 분모로 두 방식의 WAPE와 합산 오차율을 계산한다."""
    actual = math.fsum(row["v06_actual_minutes"] for row in rows)
    result = {
        "scope": "work_order" if job else "overall", "work_order": job,
        **dict.fromkeys(TRAINING_FIELDS), **(training or {}),
        "compared_programs": len(rows), "v06_actual_minutes": actual,
        "outside_connection_training_range_programs": sum(row["outside_connection_training_range"] for row in rows),
    }
    for method in ("segment_adjusted", "connection_adjusted"):
        errors = [row[f"{method}_error_minutes"] for row in rows]
        result[f"{method}_total_minutes"] = math.fsum(row[f"{method}_minutes"] for row in rows)
        result[f"{method}_wape_pct"] = 100 * math.fsum(map(abs, errors)) / actual
        result[f"{method}_signed_error_pct"] = 100 * math.fsum(errors) / actual
    result["connection_minus_segment_wape_pp"] = (
        result["connection_adjusted_wape_pct"] - result["segment_adjusted_wape_pct"]
    )
    return result


def self_check():
    """같은 구간 수에서 연결 비율 보정 효과와 평가 실측 미사용을 확인한다."""
    programs = {
        "train": [
            {"program_id": "A", "planned_segments": 100, "connection_ratio": 0.0,
             "v06_actual_minutes": 10.0, "original_minutes": 10.0},
            {"program_id": "B", "planned_segments": 100, "connection_ratio": 0.5,
             "v06_actual_minutes": 8.0, "original_minutes": 10.0},
        ],
        "test": [{"program_id": "C", "planned_segments": 100, "connection_ratio": 0.5,
                  "v06_actual_minutes": 7.0, "original_minutes": 10.0}],
    }
    rows, fitted = compare_connections(programs, "test")
    assert math.isclose(rows[0]["segment_adjusted_minutes"], 9.0)
    assert math.isclose(rows[0]["connection_adjusted_minutes"], 8.0)
    programs["test"][0]["v06_actual_minutes"] = 700.0
    changed, changed_fit = compare_connections(programs, "test")
    assert changed_fit == fitted and changed[0]["connection_adjusted_minutes"] == rows[0]["connection_adjusted_minutes"]


def main():
    """5회 평가의 프로그램 상세와 작업번호별·전체 요약을 저장한다."""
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
    output = args.output_dir or tests / "bell_continuous_connection_calibration_v06"
    if output.exists():
        parser.error(f"출력 폴더가 이미 있습니다. {output}")

    programs = {
        job: read_programs(inputs / f"bell_continuous_{job}_v06" / "program_comparison.csv", job)
        for job in WORK_ORDERS
    }
    folds = {job: compare_connections(programs, job) for job in WORK_ORDERS}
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
