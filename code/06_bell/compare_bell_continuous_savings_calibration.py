"""연결 경계당 시간 절감량 한 항을 기존 Bell 상호작용 보정에 추가한다.

실행: python -B "D:/toolpath/code/06_bell/compare_bell_continuous_savings_calibration.py"
출력: bell/test/bell_continuous_savings_calibration_v06/
"""

import argparse
import math
from pathlib import Path
from tempfile import TemporaryDirectory

from compare_bell_continuous_connection_calibration import compare_connections
from compare_bell_continuous_interaction_calibration import (
    compare_fold as compare_interaction,
    fit_interaction,
    read_programs,
)
from compare_bell_continuous_segment_calibration import WORK_ORDERS, fit_segment_adjustment
from compare_bell_telemetry import rows as csv_rows
from estimate_bell_time import normalize_id, number, write_rows


ROOT = Path(__file__).resolve().parents[2]
ACTUAL = "v06_actual_minutes"
BASELINE = "interaction_adjusted_minutes"
SAVINGS = "savings_ms_per_boundary"
FIT_FIELDS = ("training_work_orders", "training_programs", "training_programs_with_connections",
              "savings_center_ms", "savings_min_ms", "savings_max_ms", "savings_coefficient_per_ms")


def read_inputs(tests, job):
    """저장된 연속 가감속 결과에서 경계별 절감량을 기존 평가 표본에 연결한다."""
    detail = Path(job) / "program_comparison.csv"
    programs = read_programs(tests / "bell_continuous_connection_calibration_v06" / detail, job)
    continuous_path = tests / f"bell_continuous/bell_continuous_{job}_v06/program_comparison.csv"
    continuous = {}
    for row in csv_rows(continuous_path, "program_id", "status", ACTUAL, "bell_total_minutes",
                        "continuous_total_minutes", "carried_acceleration_boundaries", "planned_segments"):
        if row["status"] != "matched":
            continue
        key = normalize_id(row["program_id"])
        if not key or key in continuous:
            raise ValueError(f"{continuous_path}: 프로그램 키 오류 ({key})")
        continuous[key] = row

    saved_path = tests / "bell_continuous_interaction_calibration_v06" / detail
    saved = {}
    for row in csv_rows(saved_path, "work_order", "program_id", ACTUAL, BASELINE):
        key = normalize_id(row["program_id"])
        if row["work_order"] != job or not key or key in saved:
            raise ValueError(f"{saved_path}: 평가 키 오류 ({key})")
        saved[key] = row

    if set(continuous) != set(saved) or set(saved) != {normalize_id(r["program_id"]) for r in programs}:
        raise ValueError(f"{job}: 기존 상호작용 평가와 프로그램 집합이 다릅니다.")

    for row in programs:
        key = normalize_id(row["program_id"])
        raw = continuous[key]
        for source in (raw, saved[key]):
            actual = number(source[ACTUAL])
            if actual is None or not math.isclose(actual, row[ACTUAL], rel_tol=0, abs_tol=1e-6):
                raise ValueError(f"{job}/{key}: 저장 결과의 실측시간이 다릅니다.")
        bell = number(raw["bell_total_minutes"])
        connected = number(raw["continuous_total_minutes"])
        count = number(raw["carried_acceleration_boundaries"])
        baseline = number(saved[key][BASELINE])
        if (
            bell is None or bell <= 0 or connected is None or connected <= 0
            or abs(connected - row["original_minutes"]) > 1e-6
            or count is None or not count.is_integer() or not 0 <= count < row["planned_segments"]
            or number(raw["planned_segments"]) != row["planned_segments"]
            or baseline is None or baseline <= 0
        ):
            raise ValueError(f"{job}/{key}: Bell 저장 시간, 경계 수 또는 기존 예측값 오류")
        saved_minutes = bell - connected
        row.update(
            interaction_adjusted_minutes=baseline, bell_total_minutes=bell,
            continuous_total_minutes=connected, carried_acceleration_boundaries=int(count),
            bell_savings_minutes=saved_minutes,
            savings_ms_per_boundary=60_000 * saved_minutes / count if count else None,
        )
    return programs


def compare_fold(programs, holdout):
    """평가 작업을 제외해 상호작용 보정을 재현하고 절감량 계수 하나를 학습한다."""
    baseline, info = compare_interaction(programs, holdout)
    connections, connection_fit = compare_connections(programs, holdout)
    ratio = connections[0]["sum_ratio_factor"]
    training = [row for job in programs if job != holdout for row in programs[job]]
    center_x, slope_x, _, _ = fit_segment_adjustment(training, ratio)
    center_y = connection_fit["connection_ratio_center"]
    slope_y = connection_fit["connection_ratio_slope"]
    interaction = info["interaction_coefficient"]
    eligible = [row for row in training if row[SAVINGS] is not None]
    if not eligible:
        raise ValueError(f"{holdout}: 연결 경계가 있는 학습 프로그램이 없습니다.")
    lower = min(row[SAVINGS] for row in eligible)
    upper = max(row[SAVINGS] for row in eligible)
    weight = math.fsum(row["original_minutes"] for row in eligible)
    center = math.fsum(row["original_minutes"] * row[SAVINGS] for row in eligible) / weight
    points = []
    for row in eligible:
        x = math.log(row["planned_segments"]) - center_x
        y = row["connection_ratio"] - center_y
        original = row["original_minutes"]
        # 다른 평가 회차의 저장 예측은 이번 평가 작업의 실측을 사용했을 수 있다.
        fitted = original * (ratio + slope_x * x + slope_y * y + interaction * x * y)
        points.append((original, row[SAVINGS] - center, row[ACTUAL] - fitted))
    coefficient = fit_interaction(points)

    records = []
    for row, reproduced in zip(programs[holdout], baseline, strict=True):
        base = row[BASELINE]
        if not math.isclose(base, reproduced[BASELINE], rel_tol=0, abs_tol=2e-6):
            raise ValueError(f"{holdout}/{row['program_id']}: 저장된 상호작용 예측 재현 실패")
        value = row[SAVINGS]
        # shortcut: 학습 범위 밖은 끝점 보정을 적용한다. 새 작업 데이터 확보 후 재평가한다.
        used = min(max(value, lower), upper) if value is not None else None
        delta = row["original_minutes"] * coefficient * (used - center) if used is not None else 0.0
        predicted = base + delta
        if not math.isfinite(predicted) or predicted <= 0:
            raise ValueError(f"{holdout}/{row['program_id']}: 추가 보정 후 예측시간 오류")
        records.append({
            **row, "savings_ms_per_boundary_used": used,
            "outside_savings_training_range": int(value is not None and used != value),
            "savings_delta_minutes": delta, "savings_adjusted_minutes": predicted,
            "baseline_error_minutes": base - row[ACTUAL],
            "savings_adjusted_error_minutes": predicted - row[ACTUAL],
        })
    return records, {
        "training_work_orders": info["training_work_orders"], "training_programs": len(training),
        "training_programs_with_connections": len(eligible), "savings_center_ms": center,
        "savings_min_ms": lower, "savings_max_ms": upper, "savings_coefficient_per_ms": coefficient,
    }


def summarize(records, job="ALL", fit=None):
    """동일한 실측시간 분모로 가중 절대 백분율 오차와 합산 오차율을 비교한다."""
    actual = math.fsum(row[ACTUAL] for row in records)
    report = {
        "work_order": job, "compared_programs": len(records), ACTUAL: actual,
        **dict.fromkeys(FIT_FIELDS), **(fit or {}),
        "programs_without_connections": sum(row[SAVINGS] is None for row in records),
        "outside_savings_training_range_programs": sum(row["outside_savings_training_range"] for row in records),
    }
    for name in ("baseline", "savings_adjusted"):
        errors = [row[f"{name}_error_minutes"] for row in records]
        absolute = math.fsum(map(abs, errors))
        report.update({
            f"{name}_wape_pct": 100 * absolute / actual,
            f"{name}_signed_error_pct": 100 * math.fsum(errors) / actual,
            f"{name}_absolute_error_minutes": absolute,
            f"{name}_underprediction_minutes": math.fsum(-error for error in errors if error < 0),
        })
    for metric, suffix in (
        ("wape_pct", "wape_pp"), ("signed_error_pct", "signed_error_pp"),
        ("absolute_error_minutes", "absolute_error_minutes"), ("underprediction_minutes", "underprediction_minutes"),
    ):
        report[f"delta_{suffix}"] = report[f"savings_adjusted_{metric}"] - report[f"baseline_{metric}"]
    report["signed_underprediction_worsened"] = int(
        report["savings_adjusted_signed_error_pct"] < min(0, report["baseline_signed_error_pct"]) - 1e-9
    )
    return report


def main():
    """작업번호별 평가 5회와 통합 결과를 새 폴더에 저장한다."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    tests = ROOT / "bell/test"
    output = args.output_dir or tests / "bell_continuous_savings_calibration_v06"
    if output.exists():
        parser.error(f"출력 폴더가 이미 있습니다. {output}")

    programs = {job: read_inputs(tests, job) for job in WORK_ORDERS}
    folds = {job: compare_fold(programs, job) for job in WORK_ORDERS}
    all_records = [row for records, _ in folds.values() for row in records]
    overall = summarize(all_records)
    if len(all_records) != 321 or not math.isclose(overall["baseline_wape_pct"], 5.484, rel_tol=0, abs_tol=0.0005):
        raise ValueError("기존 평가 기준인 v06 표본 321개와 WAPE 5.484%를 확인하세요.")
    reports = [overall, *(summarize(records, job, fit) for job, (records, fit) in folds.items())]

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        stage = Path(temp) / "result"
        stage.mkdir()
        for job, (records, _) in folds.items():
            folder = stage / job
            folder.mkdir()
            write_rows(folder / "program_comparison.csv", records, tuple(records[0]))
        write_rows(stage / "wape_summary.csv", reports, tuple(overall))
        stage.rename(output)

    for row in reports:
        if row["work_order"] in {"ALL", "26M3210D_F03", "26M4230D_F03", "26M4800D_F03"}:
            print(f"{row['work_order']} | WAPE {row['baseline_wape_pct']:.3f}% → "
                  f"{row['savings_adjusted_wape_pct']:.3f}% | 합산 오차율 "
                  f"{row['baseline_signed_error_pct']:+.3f}% → {row['savings_adjusted_signed_error_pct']:+.3f}% | "
                  f"과소예측 합계 변화 {row['delta_underprediction_minutes']:+.2f}분")
    print(output / "wape_summary.csv")


if __name__ == "__main__":
    main()
