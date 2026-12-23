"""작업번호 하나씩 제외해 합계 비율 보정과 WAPE 최소화 보정을 비교한다.

GPU: python3 -B /home/aivill/toolpath/code/06_bell/compare_bell_continuous_wape_calibration.py
입력: bell/test/bell_continuous/bell_continuous_<작업번호>_v06/program_comparison.csv
출력: bell/test/bell_continuous_wape_calibration_v06/<작업번호>/ 및 상위 통합 요약
"""

import argparse
import math
from pathlib import Path
from tempfile import TemporaryDirectory

from compare_bell_continuous_calibration import ROOT, WORK_ORDERS, calibrate, read_programs
from estimate_bell_time import write_rows


EXPECTED_COUNTS = {
    "26M2270D_F03": 92,
    "26M3210D_F03": 63,
    "26M3710Z_F03": 34,
    "26M4230D_F03": 69,
    "26M4800D_F03": 63,
}
METHODS = ("original", "sum_ratio", "wape_optimized")
TRAINING_FIELDS = (
    "training_work_orders", "training_programs", "sum_ratio_factor", "wape_optimized_factor",
)


def wape_factor(training):
    """예측시간을 가중치로 한 실측 대 예측 비율의 가중 중앙값을 반환한다."""
    # |계수 × 예측 - 실측| = 예측 × |계수 - 실측 / 예측|.
    ratios = sorted(
        (row["v06_actual_minutes"] / row["original_minutes"], row["original_minutes"])
        for row in training
    )
    half_weight = math.fsum(weight for _, weight in ratios) / 2
    cumulative = 0.0
    for ratio, weight in ratios:
        cumulative += weight
        if cumulative >= half_weight:
            return ratio
    raise ValueError("보정계수를 산출할 프로그램이 없습니다.")


def compare_fold(programs, holdout):
    """나머지 네 작업번호에서 두 계수를 구해 평가 작업번호에 적용한다."""
    ratio_rows, training = calibrate(programs, holdout)
    factor = wape_factor(
        row for job, rows in programs.items() if job != holdout for row in rows
    )
    details = []
    for row in ratio_rows:
        actual = row["v06_actual_minutes"]
        optimized = row["original_minutes"] * factor
        details.append({
            "work_order": holdout,
            "program_id": row["program_id"],
            "v06_actual_minutes": actual,
            "original_minutes": row["original_minutes"],
            "original_error_minutes": row["original_error_minutes"],
            "sum_ratio_factor": row["calibration_factor"],
            "sum_ratio_minutes": row["calibrated_minutes"],
            "sum_ratio_error_minutes": row["calibrated_error_minutes"],
            "wape_optimized_factor": factor,
            "wape_optimized_minutes": optimized,
            "wape_optimized_error_minutes": optimized - actual,
        })
    return details, {
        "training_work_orders": training["training_work_orders"],
        "training_programs": training["training_programs"],
        "sum_ratio_factor": training["calibration_factor"],
        "wape_optimized_factor": factor,
    }


def summarize(rows, job="", training=None):
    """동일 실측 분모에서 세 방식의 WAPE와 합산 오차율을 집계한다."""
    actual = math.fsum(row["v06_actual_minutes"] for row in rows)
    summary = {
        "scope": "work_order" if job else "overall",
        "work_order": job,
        **(training or dict.fromkeys(TRAINING_FIELDS)),
        "compared_programs": len(rows),
        "v06_actual_minutes": actual,
    }
    for method in METHODS:
        errors = [row[f"{method}_error_minutes"] for row in rows]
        summary[f"{method}_total_minutes"] = math.fsum(row[f"{method}_minutes"] for row in rows)
        summary[f"{method}_wape_pct"] = 100 * math.fsum(map(abs, errors)) / actual
        summary[f"{method}_signed_error_pct"] = 100 * math.fsum(errors) / actual
    summary["wape_optimized_minus_sum_ratio_wape_pp"] = (
        summary["wape_optimized_wape_pct"] - summary["sum_ratio_wape_pct"]
    )
    return summary


def self_check():
    """가중 중앙값과 평가 실측 제외를 합성 데이터로 점검한다."""
    programs = {
        "train": [
            {"program_id": "A", "v06_actual_minutes": 8.0, "original_minutes": 10.0},
            {"program_id": "B", "v06_actual_minutes": 100.0, "original_minutes": 100.0},
        ],
        "test": [{"program_id": "C", "v06_actual_minutes": 6.0, "original_minutes": 10.0}],
    }
    details, factors = compare_fold(programs, "test")
    assert factors["wape_optimized_factor"] == 1.0
    assert math.isclose(factors["sum_ratio_factor"], 108 / 110)
    assert details[0]["wape_optimized_minutes"] == 10.0
    programs["test"][0]["v06_actual_minutes"] = 1000.0
    assert compare_fold(programs, "test")[1] == factors


def main():
    """다섯 평가 회차를 실행하고 방식 폴더 아래 작업번호별 결과를 저장한다."""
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
    output = args.output_dir or tests / "bell_continuous_wape_calibration_v06"
    if output.exists():
        parser.error(f"출력 폴더가 이미 있습니다. {output}")

    programs = {}
    for job in WORK_ORDERS:
        path = inputs / f"bell_continuous_{job}_v06" / "program_comparison.csv"
        rows = read_programs(path, job)
        if len(rows) != EXPECTED_COUNTS[job]:
            raise ValueError(f"{path}: v06 매칭 {len(rows)}개, 기존 평가 기준 {EXPECTED_COUNTS[job]}개")
        programs[job] = rows

    folds = {job: compare_fold(programs, job) for job in WORK_ORDERS}
    reports = [summarize(rows, job, training) for job, (rows, training) in folds.items()]
    overall = summarize([row for rows, _ in folds.values() for row in rows])

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        stage = Path(temp) / "result"
        stage.mkdir()
        for job, report in zip(WORK_ORDERS, reports, strict=True):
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
