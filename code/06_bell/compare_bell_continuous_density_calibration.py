"""저장된 v06 결과로 이동거리당 계산 구간 수 보정만 교차검증한다.

실행: python -B "D:/toolpath/code/06_bell/compare_bell_continuous_density_calibration.py"
출력: bell/test/bell_continuous_density_calibration_v06/
"""

import argparse
import math
from pathlib import Path
from tempfile import TemporaryDirectory

from compare_bell_continuous_connection_calibration import compare_connections
from compare_bell_continuous_interaction_calibration import fit_interaction, read_programs
from compare_bell_continuous_segment_calibration import WORK_ORDERS, fit_segment_adjustment
from compare_bell_telemetry import rows as csv_rows
from estimate_bell_time import normalize_id, number, write_rows


ROOT = Path(__file__).resolve().parents[2]
ACTUAL = "v06_actual_minutes"
BASELINE = "interaction_adjusted_minutes"
DENSITY = "segments_per_mm"
FIT_FIELDS = ("training_work_orders", "training_programs", "density_center", "density_min",
              "density_max", "density_coefficient")


def read_inputs(tests, feature_path):
    """기존 평가 프로그램과 NC 총 이동거리를 작업번호 및 전체 경로로 연결한다."""
    distances = {}
    for row in csv_rows(feature_path, "work_order", "program_id", "total_move_distance"):
        key = (row["work_order"], normalize_id(row["program_id"]))
        if key in distances and key[0] in WORK_ORDERS:
            raise ValueError(f"{feature_path}: NC 피처 키 중복 {key}")
        distances[key] = number(row["total_move_distance"])

    programs = {}
    for job in WORK_ORDERS:
        detail = Path(job) / "program_comparison.csv"
        path = tests / "bell_continuous_interaction_calibration_v06" / detail
        saved = {}
        for row in csv_rows(path, "work_order", "program_id", ACTUAL, BASELINE):
            key = normalize_id(row["program_id"])
            if row["work_order"] != job or not key or key in saved:
                raise ValueError(f"{path}: 평가 키 오류 ({key})")
            saved[key] = (number(row[ACTUAL]), number(row[BASELINE]))

        rows = read_programs(tests / "bell_continuous_connection_calibration_v06" / detail, job)
        if set(saved) != {normalize_id(row["program_id"]) for row in rows}:
            raise ValueError(f"{job}: 기존 상호작용 평가와 프로그램 집합이 다릅니다.")
        for row in rows:
            key = normalize_id(row["program_id"])
            actual, baseline = saved[key]
            if actual is None or not math.isclose(actual, row[ACTUAL], rel_tol=0, abs_tol=1e-6):
                raise ValueError(f"{job}/{key}: 기존 평가와 실측시간이 다릅니다.")
            if baseline is None or baseline <= 0:
                raise ValueError(f"{job}/{key}: 기존 예측시간이 유효하지 않습니다.")
            distance_key = (job, key)
            # 3710Z Bell 결과에 추가된 FORCE 경로만 NC 피처 키에 맞춘다.
            if distance_key not in distances and job == "26M3710Z_F03":
                distance_key = (job, key.removeprefix("force/"))
            distance = distances.get(distance_key)
            if distance is None or distance <= 0:
                raise ValueError(f"{job}/{key}: 유효한 NC 총 이동거리가 없습니다.")
            row.update(nc_total_move_distance_mm=distance, segments_per_mm=row["planned_segments"] / distance,
                       interaction_adjusted_minutes=baseline)
        programs[job] = rows
    if sum(map(len, programs.values())) != 321:
        raise ValueError("동일 v06 평가 표본 321개가 필요합니다.")
    return programs


def fit_density(training, baseline_residuals):
    """Bell 예측시간으로 가중 중심을 구하고 밀도 항 하나의 계수를 추정한다."""
    weight = math.fsum(row["original_minutes"] for row in training)
    center = math.fsum(row["original_minutes"] * row[DENSITY] for row in training) / weight
    points = [(row["original_minutes"], row[DENSITY] - center, residual)
              for row, residual in zip(training, baseline_residuals, strict=True)]
    return center, fit_interaction(points)


def compare_fold(programs, holdout):
    """학습용 네 작업의 기존 보정과 밀도 계수를 적합해 남은 작업을 평가한다."""
    training_jobs = [job for job in programs if job != holdout]
    training = [row for job in training_jobs for row in programs[job]]
    connection_predictions, info = compare_connections(programs, holdout)
    ratio = connection_predictions[0]["sum_ratio_factor"]
    x_center, x_slope, x_min, x_max = fit_segment_adjustment(training, ratio)
    y_center = info["connection_ratio_center"]
    y_slope = info["connection_ratio_slope"]
    points = []
    for row in training:
        x = math.log(row["planned_segments"]) - x_center
        y = row["connection_ratio"] - y_center
        original = row["original_minutes"]
        points.append((original, x * y, row[ACTUAL] - original * (ratio + x_slope * x + y_slope * y)))
    interaction_coef = fit_interaction(points)
    # 다른 회차에서 저장된 학습 행 예측에는 이번 평가 작업의 실측이 들어갈 수 있다.
    residuals = [residual - original * interaction_coef * term for original, term, residual in points]
    center, coefficient = fit_density(training, residuals)
    lower = min(row[DENSITY] for row in training)
    upper = max(row[DENSITY] for row in training)

    by_id = {normalize_id(row["program_id"]): row for row in connection_predictions}
    records = []
    for row in programs[holdout]:
        original = row["original_minutes"]
        prior = by_id[normalize_id(row["program_id"])]
        x = min(max(math.log(row["planned_segments"]), x_min), x_max) - x_center
        y = prior["connection_ratio_used"] - y_center
        reproduced = row["connection_adjusted_minutes"] + original * interaction_coef * x * y
        baseline = row[BASELINE]
        if not math.isclose(reproduced, baseline, rel_tol=0, abs_tol=0.000002):
            raise ValueError(f"{holdout}/{row['program_id']}: 저장된 상호작용 예측을 재현하지 못했습니다.")

        # shortcut: 학습 밀도 범위 밖은 끝점 보정을 적용한다. 새 작업 데이터 확보 후 재평가한다.
        used = min(max(row[DENSITY], lower), upper)
        delta = original * coefficient * (used - center)
        predicted = baseline + delta
        if not math.isfinite(predicted) or predicted <= 0:
            raise ValueError(f"{holdout}/{row['program_id']}: 밀도 보정 후 예측시간이 유효하지 않습니다.")
        records.append({
            **row, "segments_per_mm_used": used, "outside_density_training_range": int(used != row[DENSITY]),
            "density_delta_minutes": delta, "density_adjusted_minutes": predicted,
            "baseline_error_minutes": baseline - row[ACTUAL],
            "density_adjusted_error_minutes": predicted - row[ACTUAL],
        })
    return records, dict(zip(FIT_FIELDS, (",".join(training_jobs), len(training), center, lower, upper, coefficient)))


def summarize(records, job="", fit=None):
    """동일 실측 기준으로 가중 절대 백분율 오차와 합산 오차율을 비교한다."""
    actual = math.fsum(row[ACTUAL] for row in records)
    report = {
        "work_order": job or "ALL", "compared_programs": len(records), ACTUAL: actual,
        **dict.fromkeys(FIT_FIELDS), **(fit or {}),
        "outside_density_training_range_programs": sum(row["outside_density_training_range"] for row in records),
    }
    for name in ("baseline", "density_adjusted"):
        errors = [row[f"{name}_error_minutes"] for row in records]
        absolute = math.fsum(map(abs, errors))
        report.update({f"{name}_wape_pct": 100 * absolute / actual,
                       f"{name}_signed_error_pct": 100 * math.fsum(errors) / actual,
                       f"{name}_absolute_error_minutes": absolute,
                       f"{name}_underprediction_minutes": math.fsum(-error for error in errors if error < 0)})
    for metric, unit in (("wape_pct", "wape_pp"), ("signed_error_pct", "signed_error_pp"),
                         ("absolute_error_minutes", "absolute_error_minutes"),
                         ("underprediction_minutes", "underprediction_minutes")):
        report[f"delta_{unit}"] = report[f"density_adjusted_{metric}"] - report[f"baseline_{metric}"]
    before = report["baseline_signed_error_pct"]
    after = report["density_adjusted_signed_error_pct"]
    report["signed_underprediction_worsened"] = int(after < min(0, before) - 1e-9)
    return report


def main():
    """다섯 평가 작업의 상세 결과와 전체·작업번호별 요약을 저장한다."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=ROOT)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    tests = args.project_root / "bell/test"
    output = args.output_dir or tests / "bell_continuous_density_calibration_v06"
    if output.exists():
        parser.error(f"출력 폴더가 이미 있습니다. {output}")
    features = args.project_root / "predict_program/toolpath_operation/cache/nc_program_features.csv"
    programs = read_inputs(tests, features)
    folds = {job: compare_fold(programs, job) for job in WORK_ORDERS}
    all_records = [row for records, _ in folds.values() for row in records]
    reports = [summarize(all_records)]
    reports.extend(summarize(records, job, fit) for job, (records, fit) in folds.items())

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        stage = Path(temp) / "result"
        stage.mkdir()
        for job, (records, _) in folds.items():
            folder = stage / job
            folder.mkdir()
            write_rows(folder / "program_comparison.csv", records, tuple(records[0]))
        write_rows(stage / "wape_summary.csv", reports, tuple(reports[0]))
        stage.rename(output)

    for row in reports:
        if row["work_order"] in {"ALL", "26M3210D_F03", "26M4800D_F03"}:
            print(f"{row['work_order']} | WAPE {row['baseline_wape_pct']:.3f}% → "
                  f"{row['density_adjusted_wape_pct']:.3f}% | 합산 오차율 "
                  f"{row['baseline_signed_error_pct']:+.3f}% → {row['density_adjusted_signed_error_pct']:+.3f}% | "
                  f"과소예측 합계 변화 {row['delta_underprediction_minutes']:+.2f}분")
    print(output / "wape_summary.csv")


if __name__ == "__main__":
    main()
