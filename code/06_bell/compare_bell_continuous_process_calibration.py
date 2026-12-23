"""기존 연속 가감속 CSV에서 공정별 보정을 작업번호 단위로 교차 검증한다.

실행: python3 -B code/06_bell/compare_bell_continuous_process_calibration.py
입력: bell/test/bell_continuous/bell_continuous_<작업번호>_v06/program_comparison.csv
출력: bell/test/bell_continuous_process_calibration_v06/
"""

import argparse
from collections import defaultdict
import math
from pathlib import Path
from tempfile import TemporaryDirectory

from compare_bell_continuous_connection_calibration import (
    ROOT, WORK_ORDERS, compare_connections, fit_segment_adjustment, normalize_id,
    read_programs, summarize, write_rows,
)


def process_key(program_id):
    """파일명을 뺀 전체 공정 경로를 정규화해 P와 FORCE/P를 구분한다."""
    folder = normalize_id(program_id).rpartition("/")[0]
    return "".join(folder.split())


def fit_process_factors(training, ratio, connection_fit):
    """학습 표본의 공정별 실측 합계와 기존 보정 예측 합계의 비율을 적합한다."""
    segment_center, segment_slope, _, _ = fit_segment_adjustment(training, ratio)
    groups = defaultdict(list)
    for row in training:
        key = process_key(row["program_id"])
        if not key:
            continue
        factor = (
            ratio + segment_slope * (math.log(row["planned_segments"]) - segment_center)
            + connection_fit["connection_ratio_slope"]
            * (row["connection_ratio"] - connection_fit["connection_ratio_center"])
        )
        predicted = row["original_minutes"] * factor
        if not math.isfinite(predicted) or predicted <= 0:
            raise ValueError(f"{row['program_id']}: 학습 표본의 보정 예측시간이 유효하지 않습니다.")
        groups[key].append((predicted, row["v06_actual_minutes"]))

    factors = {}
    for key, values in groups.items():
        count = len(values)
        raw = math.fsum(actual for _, actual in values) / math.fsum(pred for pred, _ in values)
        # shortcut: 표본 5개에 해당하는 고정 가중치로 중립값 1에 수축한다. 새 작업번호 확보 시 재평가한다.
        factors[key] = (1 + count / (count + 5) * (raw - 1), count)
    return factors


def compare_processes(programs, holdout):
    """네 작업번호의 공정 계수를 남은 작업번호의 기존 보정 예측에 적용한다."""
    baseline, training_info = compare_connections(programs, holdout)
    training = [row for job, rows in programs.items() if job != holdout for row in rows]
    factors = fit_process_factors(training, baseline[0]["sum_ratio_factor"], training_info)

    details = []
    for row in baseline:
        key = process_key(row["program_id"])
        factor, count = factors.get(key, (1.0, 0))
        predicted = row["connection_adjusted_minutes"] * factor
        details.append({
            **row,
            "process_folder": row["program_id"].replace("\\", "/").rpartition("/")[0],
            "process_key": key,
            "process_training_programs": count,
            "process_factor": factor,
            "process_adjusted_minutes": predicted,
            "process_adjusted_error_minutes": predicted - row["v06_actual_minutes"],
        })
    return details, training_info


def summarize_processes(rows, job="", training=None):
    """기존 보정과 공정 추가 보정의 오차를 같은 v06 실측 합계로 계산한다."""
    result = summarize(rows, job, training)
    actual = result["v06_actual_minutes"]
    errors = [row["process_adjusted_error_minutes"] for row in rows]
    wape = 100 * math.fsum(map(abs, errors)) / actual
    result.update(
        process_adjusted_total_minutes=math.fsum(row["process_adjusted_minutes"] for row in rows),
        process_adjusted_wape_pct=wape,
        process_adjusted_signed_error_pct=100 * math.fsum(errors) / actual,
        process_minus_connection_wape_pp=wape - result["connection_adjusted_wape_pct"],
        programs_without_process_training=sum(row["process_training_programs"] == 0 for row in rows),
    )
    return result


def self_check():
    """P와 FORCE/P의 분리, 미관측 공정과 평가 실측 격리를 확인한다."""
    common = {"planned_segments": 10, "connection_ratio": 0.0, "original_minutes": 10.0}
    programs = {
        "train": [
            {**common, "program_id": "P/A.H", "v06_actual_minutes": 8.0},
            {**common, "program_id": "FORCE/P/B.H", "v06_actual_minutes": 12.0},
        ],
        "test": [
            {**common, "program_id": f"{folder}/C.H", "v06_actual_minutes": 10.0}
            for folder in ("P", "FORCE/P", "unseen")
        ],
    }
    rows, _ = compare_processes(programs, "test")
    factors = {row["process_key"]: row["process_factor"] for row in rows}
    assert factors["p"] < 1 < factors["force/p"] and factors["unseen"] == 1
    programs["test"][0]["v06_actual_minutes"] = 80.0
    changed, _ = compare_processes(programs, "test")
    assert factors == {row["process_key"]: row["process_factor"] for row in changed}


def main():
    """기존 CSV로 5회 평가하고 프로그램별 상세 및 작업번호별·전체 요약을 저장한다."""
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
    output = args.output_dir or tests / "bell_continuous_process_calibration_v06"
    if output.exists():
        parser.error(f"출력 폴더가 이미 있습니다. {output}")

    programs = {
        job: read_programs(inputs / f"bell_continuous_{job}_v06" / "program_comparison.csv", job)
        for job in WORK_ORDERS
    }
    folds = {job: compare_processes(programs, job) for job in WORK_ORDERS}
    reports = [summarize_processes(rows, job, fit) for job, (rows, fit) in folds.items()]
    overall = summarize_processes([row for rows, _ in folds.values() for row in rows])

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        stage = Path(temp) / "result"
        stage.mkdir()
        for job, report in zip(WORK_ORDERS, reports):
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
