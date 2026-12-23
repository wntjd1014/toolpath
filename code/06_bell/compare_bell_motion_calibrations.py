"""세 Bell 계산 방식의 저장된 예측에 같은 보정 절차를 적용해 비교한다.

실행: python3 -B /home/aivill/toolpath/code/06_bell/compare_bell_motion_calibrations.py
입력: bell/test 아래 bell_continuous, bell_accel_decel_v06, bell_interior_peak_v06
출력: bell/test/bell_motion_calibrations_v06/<작업번호>/ 및 통합 요약
"""

import argparse
import math
from pathlib import Path
from tempfile import TemporaryDirectory

from compare_bell_continuous_connection_calibration import compare_connections, read_programs
from compare_bell_continuous_segment_calibration import ROOT, WORK_ORDERS
from compare_bell_telemetry import rows as csv_rows
from estimate_bell_time import normalize_id, number, write_rows


METHODS = ("continuous", "boundary", "interior")


def read_variant(path, job, reference, minutes_field, carried_field):
    """기존 표본을 검증하고 공통 구간 수에 해당 방식의 예측과 연결 비율을 붙인다."""
    programs = {}
    for row in csv_rows(path, "work_order", "program_id", "v06_actual_minutes", minutes_field, carried_field):
        key = normalize_id(row["program_id"])
        if row["work_order"] != job or key not in reference or key in programs:
            raise ValueError(f"{path}: 작업번호 또는 프로그램 ID 불일치 {row['program_id']}")
        base = reference[key]
        actual = number(row["v06_actual_minutes"])
        predicted = number(row[minutes_field])
        carried = int(row[carried_field])
        total = base["planned_segments"]
        if (actual != base["v06_actual_minutes"] or predicted is None or predicted <= 0
                or not 0 <= carried < total):
            raise ValueError(f"{path}: v06 실측, 예측시간 또는 연결 경계 수 오류 {row['program_id']}")
        programs[key] = {**base, "original_minutes": predicted, "connection_ratio": carried / total}
    if programs.keys() != reference.keys():
        missing = sorted(reference.keys() - programs.keys())
        raise ValueError(f"{path}: 기준 표본에서 누락된 프로그램 {missing}")
    return list(programs.values())


def evaluate_fold(programs, job):
    """각 방식의 네 학습 작업에서 보정계수를 추정하고 같은 평가 행에 연결한다."""
    details = {
        normalize_id(row["program_id"]): {
            "work_order": job, "program_id": row["program_id"],
            "v06_actual_minutes": row["v06_actual_minutes"], "planned_segments": row["planned_segments"],
        }
        for row in programs["continuous"][job]
    }
    for method in METHODS:
        fold, _ = compare_connections(programs[method], job)
        for row in fold:
            details[normalize_id(row["program_id"])].update({
                f"{method}_unadjusted_minutes": row["original_minutes"],
                f"{method}_connection_ratio": row["connection_ratio"],
                f"{method}_adjusted_factor": row["connection_adjusted_factor"],
                f"{method}_adjusted_minutes": row["connection_adjusted_minutes"],
                f"{method}_adjusted_error_minutes": row["connection_adjusted_error_minutes"],
            })
    return list(details.values())


def summarize(rows, job=""):
    """동일 실측 분모로 세 방식의 보정 후 작업번호별·전체 오차를 계산한다."""
    actual = math.fsum(row["v06_actual_minutes"] for row in rows)
    result = {
        "scope": "work_order" if job else "overall", "work_order": job,
        "compared_programs": len(rows), "v06_actual_minutes": actual,
    }
    for method in METHODS:
        errors = [row[f"{method}_adjusted_error_minutes"] for row in rows]
        result[f"{method}_adjusted_total_minutes"] = math.fsum(
            row[f"{method}_adjusted_minutes"] for row in rows
        )
        result[f"{method}_wape_pct"] = 100 * math.fsum(map(abs, errors)) / actual
        result[f"{method}_signed_error_pct"] = 100 * math.fsum(errors) / actual
    result["boundary_minus_continuous_wape_pp"] = result["boundary_wape_pct"] - result["continuous_wape_pct"]
    result["interior_minus_continuous_wape_pp"] = result["interior_wape_pct"] - result["continuous_wape_pct"]
    result["interior_minus_boundary_wape_pp"] = result["interior_wape_pct"] - result["boundary_wape_pct"]
    return result


def self_check():
    """방식별 계수가 독립적으로 계산되고 평가 실측을 사용하지 않는지 점검한다."""
    programs = {}
    for method, predicted in zip(METHODS, (10.0, 20.0, 40.0), strict=True):
        common = {"planned_segments": 100, "connection_ratio": 0.2, "original_minutes": predicted}
        programs[method] = {
            "train": [{**common, "program_id": "A", "v06_actual_minutes": 8.0}],
            "test": [{**common, "program_id": "B", "v06_actual_minutes": 5.0}],
        }
    result = evaluate_fold(programs, "test")[0]
    for method, factor in zip(METHODS, (0.8, 0.4, 0.2), strict=True):
        assert math.isclose(result[f"{method}_adjusted_factor"], factor)
        assert math.isclose(result[f"{method}_adjusted_minutes"], 8.0)
        programs[method]["test"][0]["v06_actual_minutes"] = 100.0
    changed = evaluate_fold(programs, "test")[0]
    assert all(changed[f"{m}_adjusted_minutes"] == result[f"{m}_adjusted_minutes"] for m in METHODS)


def main():
    """기존 결과 CSV를 읽어 다섯 회차의 평가 결과를 저장한다."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=ROOT)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--self-check", action="store_true")
    args = parser.parse_args()
    if args.self_check:
        self_check()
        return

    tests = args.project_root / "bell/test"
    output = args.output_dir or tests / "bell_motion_calibrations_v06"
    if output.exists():
        parser.error(f"출력 폴더가 이미 있습니다. {output}")

    programs = {method: {} for method in METHODS}
    for job in WORK_ORDERS:
        continuous = read_programs(
            tests / "bell_continuous" / f"bell_continuous_{job}_v06" / "program_comparison.csv", job
        )
        programs["continuous"][job] = continuous
        reference = {normalize_id(row["program_id"]): row for row in continuous}
        programs["boundary"][job] = read_variant(
            tests / "bell_accel_decel_v06" / job / "program_comparison.csv",
            job, reference, "accel_decel_total_minutes", "accel_decel_carried_boundaries",
        )
        programs["interior"][job] = read_variant(
            tests / "bell_interior_peak_v06" / job / "program_comparison.csv",
            job, reference, "interior_total_minutes", "interior_carried_boundaries",
        )

    folds = {job: evaluate_fold(programs, job) for job in WORK_ORDERS}
    reports = [summarize(rows, job) for job, rows in folds.items()]
    overall = summarize([row for rows in folds.values() for row in rows])

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        stage = Path(temp) / "result"
        stage.mkdir()
        for report in reports:
            job = report["work_order"]
            rows = folds[job]
            folder = stage / job
            folder.mkdir()
            write_rows(folder / "program_comparison.csv", rows, tuple(rows[0]))
            write_rows(folder / "wape_summary.csv", [report], tuple(report))
        write_rows(stage / "wape_summary.csv", [overall, *reports], tuple(overall))
        stage.rename(output)
    print(output, flush=True)


if __name__ == "__main__":
    main()
