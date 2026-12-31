"""기존 Bell 보정의 네 계수를 동시에 추정해 작업번호 단위로 비교한다.

실행: python -B code/06_bell/compare_bell_continuous_joint_calibration.py
입력: bell/test/bell_continuous_{connection,interaction}_calibration_v06
출력: bell/test/bell_continuous_joint_calibration_v06/wape_summary.csv 및 작업번호별 상세
"""

import argparse
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from compare_bell_continuous_interaction_calibration import ROOT, WORK_ORDERS, read_programs
from compare_bell_telemetry import rows as csv_rows
from estimate_bell_time import normalize_id, number, write_rows


FIT_FIELDS = (
    "training_work_orders", "training_programs", "segment_log_center", "connection_ratio_center",
    "segment_log_min", "segment_log_max", "connection_ratio_min", "connection_ratio_max",
    "base_factor", "segment_coefficient", "connection_coefficient", "interaction_coefficient",
)


def read_baseline(path, programs, job):
    """저장된 5.484% 기준 결과를 같은 프로그램과 실측에 연결한다."""
    matched = {normalize_id(row["program_id"]): row for row in programs}
    seen = set()
    for row in csv_rows(path, "work_order", "program_id", "v06_actual_minutes",
                        "interaction_adjusted_minutes", "interaction_adjusted_error_minutes"):
        key = normalize_id(row["program_id"])
        original = matched.get(key)
        actual = number(row["v06_actual_minutes"])
        predicted = number(row["interaction_adjusted_minutes"])
        error = number(row["interaction_adjusted_error_minutes"])
        if (row["work_order"] != job or original is None or key in seen
                or actual != original["v06_actual_minutes"] or predicted is None or predicted <= 0
                or error is None or not math.isclose(predicted - actual, error, rel_tol=0, abs_tol=0.000003)):
            raise ValueError(f"{path}: 비교 기준 행이 일치하지 않습니다. {row['program_id']}")
        seen.add(key)
        original.update(interaction_adjusted_minutes=predicted, interaction_adjusted_error_minutes=error)
    if seen != matched.keys():
        raise ValueError(f"{path}: 비교 기준의 프로그램이 누락됐습니다.")


def design_matrix(records, lower, upper, center):
    """학습 범위에서 제한한 입력으로 기본 배율·주효과·상호작용 열을 만든다."""
    values = np.array([(math.log(row["planned_segments"]), row["connection_ratio"]) for row in records])
    x, y = (np.clip(values, lower, upper) - center).T
    return np.column_stack((np.ones(len(records)), x, y, x * y))


def compare_fold(programs, holdout):
    """다른 네 작업번호에서 가중 최소제곱으로 계수를 구해 남은 작업번호에 적용한다."""
    training_jobs = [job for job in programs if job != holdout]
    training = [row for job in training_jobs for row in programs[job]]
    inputs = np.array([(math.log(row["planned_segments"]), row["connection_ratio"]) for row in training])
    original = np.array([row["original_minutes"] for row in training])
    actual = np.array([row["v06_actual_minutes"] for row in training])
    lower, upper = inputs.min(axis=0), inputs.max(axis=0)
    center = np.average(inputs, axis=0, weights=original)
    design = design_matrix(training, lower, upper, center)
    # 기존 기울기 추정과 같이 실제/기준 시간 비율을 기준 예측시간으로 가중한다.
    weights = np.sqrt(original)
    coefficients, _, rank, _ = np.linalg.lstsq(design * weights[:, None], actual / weights, rcond=None)
    if rank != 4 or not np.isfinite(coefficients).all():
        raise ValueError(f"{holdout}: 학습 표본으로 네 계수를 유일하게 추정할 수 없습니다.")

    results = []
    factors = design_matrix(programs[holdout], lower, upper, center) @ coefficients
    for row, factor in zip(programs[holdout], factors):
        predicted = row["original_minutes"] * float(factor)
        if not math.isfinite(predicted) or predicted <= 0:
            raise ValueError(f"{holdout}/{row['program_id']}: 공동 적합 예측시간이 유효하지 않습니다.")
        results.append({
            **row, "joint_factor": float(factor), "joint_adjusted_minutes": predicted,
            "joint_adjusted_error_minutes": predicted - row["v06_actual_minutes"],
        })
    fit = dict(zip(FIT_FIELDS, (
        ",".join(training_jobs), len(training), *map(float, center),
        float(lower[0]), float(upper[0]), float(lower[1]), float(upper[1]), *map(float, coefficients),
    )))
    return results, fit


def summarize(records, job="", fit=None):
    """저장된 상호작용 보정과 공동 적합의 WAPE 및 합산 오차율을 계산한다."""
    actual = math.fsum(row["v06_actual_minutes"] for row in records)
    result = {
        "work_order": job, "compared_programs": len(records), "v06_actual_minutes": actual,
        **dict.fromkeys(FIT_FIELDS), **(fit or {}),
    }
    for method in ("interaction_adjusted", "joint_adjusted"):
        errors = [row[f"{method}_error_minutes"] for row in records]
        result[f"{method}_wape_pct"] = 100 * math.fsum(map(abs, errors)) / actual
        result[f"{method}_signed_error_pct"] = 100 * math.fsum(errors) / actual
    result["joint_minus_baseline_wape_pp"] = result["joint_adjusted_wape_pct"] - result["interaction_adjusted_wape_pct"]
    return result


def self_check():
    """네 계수의 적합, 학습 범위 제한, 평가 실측 격리를 확인한다."""
    training = [
        {"planned_segments": count, "connection_ratio": ratio, "original_minutes": 10.0,
         "v06_actual_minutes": 10 * (0.8 + 0.1 * x + 0.2 * ratio + 0.3 * x * ratio)}
        for count in (10, 100) for ratio in (0.0, 0.5) for x in [math.log(count / 10)]
    ]
    evaluation = {"planned_segments": 1000, "connection_ratio": 0.8, "original_minutes": 10.0,
                  "v06_actual_minutes": 15.0, "program_id": "test.H"}
    programs = {"train": training, "test": [evaluation]}
    rows, fit = compare_fold(programs, "test")
    evaluation["v06_actual_minutes"] = 30.0
    changed, changed_fit = compare_fold(programs, "test")
    assert fit == changed_fit
    assert math.isclose(rows[0]["joint_adjusted_minutes"], training[-1]["v06_actual_minutes"])
    assert rows[0]["joint_adjusted_minutes"] == changed[0]["joint_adjusted_minutes"]


def main():
    """기존 CSV로 다섯 회차를 평가하고 작업번호별·전체 비교표를 저장한다."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=ROOT)
    parser.add_argument("--calibration-root", type=Path)
    parser.add_argument("--baseline-root", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--self-check", action="store_true")
    args = parser.parse_args()
    if args.self_check:
        self_check()
        return

    tests = args.project_root / "bell/test"
    source = args.calibration_root or tests / "bell_continuous_connection_calibration_v06"
    baseline = args.baseline_root or tests / "bell_continuous_interaction_calibration_v06"
    output = args.output_dir or tests / "bell_continuous_joint_calibration_v06"
    if output.exists():
        parser.error(f"출력 폴더가 이미 있습니다. {output}")

    programs = {}
    for job in WORK_ORDERS:
        programs[job] = read_programs(source / job / "program_comparison.csv", job)
        read_baseline(baseline / job / "program_comparison.csv", programs[job], job)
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
