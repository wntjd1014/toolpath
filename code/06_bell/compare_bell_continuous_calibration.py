"""기존 연속 가감속 결과만으로 작업번호 단위 보정을 교차 검증한다.

실행: python3 -B /home/aivill/toolpath/code/06_bell/compare_bell_continuous_calibration.py
입력: bell/test/bell_continuous/bell_continuous_<작업번호>_v06/program_comparison.csv
출력: bell/test/bell_continuous_calibration_v06/<작업번호>/ 아래 비교표
보정계수: 나머지 네 작업번호의 v06 실측 합계 / 기존 예측 합계
"""

import argparse
import csv
import math
from pathlib import Path

import estimate_bell_time as bell
from compare_bell_continuous_no_time_gate import WORK_ORDERS
from estimate_bell_continuous_job import ROOT


def read_programs(path, work_order):
    """기존 비교표에서 유효한 v06 매칭 프로그램을 읽는다."""
    programs = {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        required = {"program_id", "status", "v06_actual_minutes", "continuous_total_minutes"}
        if missing := required - set(reader.fieldnames or ()):
            raise ValueError(f"{path}: 필수 열 누락 {sorted(missing)}")
        for row in reader:
            if row["status"] != "matched":
                continue
            name = row["program_id"]
            key = bell.normalize_id(name)
            actual = bell.number(row["v06_actual_minutes"])
            predicted = bell.number(row["continuous_total_minutes"])
            if not key or key in programs or actual is None or actual <= 0 or predicted is None or predicted <= 0:
                raise ValueError(f"{path}:{reader.line_num}: 프로그램 ID, 실측 또는 예측시간 오류")
            programs[key] = {
                "work_order": work_order,
                "program_id": name,
                "v06_actual_minutes": actual,
                "original_minutes": predicted,
            }
    if not programs:
        raise ValueError(f"{path}: 비교 가능한 v06 프로그램이 없습니다.")
    return list(programs.values())


def calibrate(programs_by_job, holdout):
    """평가 작업번호를 제외한 실측과 예측의 합계 비율을 적용한다."""
    train_jobs = [job for job in programs_by_job if job != holdout]
    train = [row for job in train_jobs for row in programs_by_job[job]]
    actual = math.fsum(row["v06_actual_minutes"] for row in train)
    predicted = math.fsum(row["original_minutes"] for row in train)
    factor = actual / predicted
    rows = []
    for row in programs_by_job[holdout]:
        corrected = row["original_minutes"] * factor
        rows.append({
            **row,
            "calibration_factor": factor,
            "calibrated_minutes": corrected,
            "original_error_minutes": row["original_minutes"] - row["v06_actual_minutes"],
            "calibrated_error_minutes": corrected - row["v06_actual_minutes"],
        })
    return rows, {
        "training_work_orders": ",".join(train_jobs),
        "training_programs": len(train),
        "training_actual_minutes": actual,
        "training_original_minutes": predicted,
        "calibration_factor": factor,
    }


def summarize(rows, work_order="", training=None):
    """동일 프로그램의 보정 전후 WAPE와 합산 오차율을 집계한다."""
    actual = math.fsum(row["v06_actual_minutes"] for row in rows)
    summary = {
        "scope": "work_order" if work_order else "overall",
        "work_order": work_order,
        **dict.fromkeys(("training_work_orders", "training_programs", "training_actual_minutes",
                        "training_original_minutes", "calibration_factor")),
        **(training or {}),
        "compared_programs": len(rows),
        "v06_actual_minutes": actual,
    }
    for model in ("original", "calibrated"):
        errors = [row[f"{model}_error_minutes"] for row in rows]
        summary[f"{model}_total_minutes"] = math.fsum(row[f"{model}_minutes"] for row in rows)
        summary[f"{model}_wape_pct"] = 100 * math.fsum(map(abs, errors)) / actual
        summary[f"{model}_signed_error_pct"] = 100 * math.fsum(errors) / actual
    summary["wape_change_pp"] = summary["calibrated_wape_pct"] - summary["original_wape_pct"]
    return summary


def self_check():
    """평가용 실측을 바꿔도 해당 보정계수가 달라지지 않는지 확인한다."""
    training = {"v06_actual_minutes": 8.0, "original_minutes": 10.0}
    holdout = {"v06_actual_minutes": 5.0, "original_minutes": 10.0}
    jobs = {"train": [training], "test": [holdout]}
    rows, first = calibrate(jobs, "test")
    assert first["calibration_factor"] == 0.8 and rows[0]["calibrated_minutes"] == 8.0
    holdout["v06_actual_minutes"] = 20.0
    _, second = calibrate(jobs, "test")
    assert first == second


def main():
    """다섯 번의 평가 결과를 방식 폴더 아래 작업번호별로 저장한다."""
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
    output = args.output_dir or tests / "bell_continuous_calibration_v06"
    if output.exists():
        parser.error(f"출력 폴더가 이미 있습니다. {output}")

    programs = {
        job: read_programs(inputs / f"bell_continuous_{job}_v06" / "program_comparison.csv", job)
        for job in WORK_ORDERS
    }
    folds = {job: calibrate(programs, job) for job in WORK_ORDERS}
    reports = [summarize(rows, job, training) for job, (rows, training) in folds.items()]
    all_rows = [row for rows, _ in folds.values() for row in rows]
    overall = summarize(all_rows)

    output.mkdir(parents=True, exist_ok=False)
    for report in reports:
        job = report["work_order"]
        rows, _ = folds[job]
        folder = output / job
        folder.mkdir()
        bell.write_rows(folder / "program_comparison.csv", rows, tuple(rows[0]))
        bell.write_rows(folder / "wape_summary.csv", [report], tuple(report))
    bell.write_rows(output / "wape_summary.csv", [overall, *reports], tuple(overall))
    print(output, flush=True)


if __name__ == "__main__":
    main()
