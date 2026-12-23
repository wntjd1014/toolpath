"""과거 Bell 결과로 공통 계수를 구해 새 작업번호의 NC 이동시간을 보정한다.

GPU: python3 -B /home/aivill/toolpath/code/06_bell/predict_bell_continuous_calibrated.py --work-order 새_작업번호
과거 입력: bell/test/bell_continuous/bell_continuous_<작업번호>_v06/program_comparison.csv
새 작업 입력: analysis/<새 작업번호>/nc data 아래의 NC 블록·이벤트 파싱 CSV
출력: bell/test/bell_continuous_calibrated_prediction/<새 작업번호>/
"""

import argparse
import csv
import json
import math
from pathlib import Path
import re

import estimate_bell_continuous_job as current
import estimate_bell_time as bell
from compare_bell_continuous_calibration import WORK_ORDERS, read_programs


FIELDS = (
    "work_order", "program_id", "process_folder", "status", "dwell_status",
    "original_minutes", "calibration_factor", "calibrated_minutes", "planned_segments",
    "carried_acceleration_boundaries", "skipped_blocks", "note",
)


def fit_factor(rows):
    """과거 v06 실측시간 합계를 과거 예측시간 합계로 나눈다."""
    actual = math.fsum(row["v06_actual_minutes"] for row in rows)
    predicted = math.fsum(row["original_minutes"] for row in rows)
    return actual / predicted, actual, predicted


def predict_job(work_order, programs, factor):
    """새 작업의 파싱 결과만 읽어 보정 전후 시간을 프로그램별로 반환한다."""
    results = []
    for index, (name, blocks) in enumerate(programs.values(), 1):
        print(f"[{work_order}] {index}/{len(programs)} {name}", flush=True)
        row = dict.fromkeys(FIELDS)
        row.update(work_order=work_order, program_id=name, process_folder=name.rpartition("/")[0],
                   calibration_factor=factor)
        try:
            minutes, planned, carried, skipped, has_dwell = current.predict(blocks)
            if not math.isfinite(minutes) or minutes <= 0:
                raise ValueError("이동시간이 유효하지 않습니다.")
        except (OSError, ValueError, csv.Error) as error:
            row.update(status="calculation_failed", note=str(error))
        else:
            # shortcut: 실행된 드웰은 실측 확인이 가능해지면 합산한다.
            row.update(
                status="predicted", dwell_status="unverified_excluded" if has_dwell else "no_positive_dwell",
                original_minutes=minutes, calibrated_minutes=minutes * factor,
                planned_segments=planned, carried_acceleration_boundaries=carried,
                skipped_blocks=json.dumps(skipped, ensure_ascii=False, sort_keys=True),
            )
        results.append(row)
    return results


def main():
    """과거 다섯 작업에서 계수를 구해 새 작업의 예측과 계수 근거를 저장한다."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-order", required=True)
    parser.add_argument("--project-root", type=Path, default=current.ROOT)
    parser.add_argument("--continuous-root", type=Path)
    parser.add_argument("--output-dir", type=Path, help="작업번호별 하위 폴더를 만들 상위 경로")
    args = parser.parse_args()
    job = args.work_order
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", job):
        parser.error("작업번호는 영문 또는 숫자로 시작하고 밑줄과 하이픈을 포함할 수 있습니다.")
    if job.casefold() in {past.casefold() for past in WORK_ORDERS}:
        parser.error("공통 계수 산출에 사용한 다섯 작업번호와 다른 작업번호를 지정하세요.")

    root = args.project_root
    tests = root / "bell/test"
    inputs = args.continuous_root or tests / "bell_continuous"
    output = (args.output_dir or tests / "bell_continuous_calibrated_prediction") / job
    if output.exists():
        parser.error(f"출력 폴더가 이미 있습니다. {output}")

    training = [
        row
        for past in WORK_ORDERS
        for row in read_programs(inputs / f"bell_continuous_{past}_v06/program_comparison.csv", past)
    ]
    factor, actual, predicted = fit_factor(training)
    assert math.isclose(predicted * factor, actual, rel_tol=1e-12)
    print(f"공통 보정계수 {factor:.10f} | 과거 프로그램 {len(training)}개", flush=True)

    programs = bell.find_programs(root / "analysis" / job / "nc data")
    details = predict_job(job, programs, factor)
    successful = [row for row in details if row["status"] == "predicted"]
    summary = {
        "work_order": job,
        "training_work_orders": ",".join(WORK_ORDERS),
        "training_programs": len(training),
        "training_v06_actual_minutes": actual,
        "training_original_minutes": predicted,
        "calibration_factor": f"{factor:.10f}",
        "program_count": len(details),
        "predicted_programs": len(successful),
        "calculation_failed_programs": len(details) - len(successful),
        "unverified_dwell_programs": sum(row["dwell_status"] == "unverified_excluded" for row in successful),
        "original_minutes_sum": math.fsum(row["original_minutes"] for row in successful) if successful else None,
        "calibrated_minutes_sum": math.fsum(row["calibrated_minutes"] for row in successful) if successful else None,
    }
    output.mkdir(parents=True, exist_ok=False)
    bell.write_rows(output / "program_predictions.csv", details, FIELDS)
    bell.write_rows(output / "prediction_summary.csv", [summary], tuple(summary))
    print(output, flush=True)


if __name__ == "__main__":
    main()
