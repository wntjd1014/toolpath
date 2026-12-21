"""기존 Bell 구간 결과에서 일반 이송 100%와 150%를 같은 표본으로 비교한다.

--case 작업번호 기존_Bell_run_폴더 v06_Target_CSV 를 작업번호마다 지정한다.
--work-order로 작업번호를 지정하면 기존 작업번호별 폴더 구조를 사용한다.
최소 이동시간은 일반 이송 150%와 기존 축 속도 한계에서 가감속 없이 계산한다.
"""

import argparse
from collections import defaultdict
import math
from pathlib import Path
import re

import estimate_bell_time as bell
from audit_bell_minimum_time import metrics, minimum_times, write_csv
from compare_bell_a4_feed_override import estimate_times
from compare_bell_telemetry import rows


WINDOW_ID = ("cycle_no", "start_label", "end_label", "start_epoch", "end_epoch")
SCALES = (100, 150)


def comparison_key(job, program_id):
    """26M3710Z_F03에서 최상위 FORCE 폴더 차이를 허용한다."""
    key = bell.normalize_id(program_id)
    return key.removeprefix("force/") if job == "26M3710Z_F03" else key


def comparison_index(job, entries, source):
    """프로그램 식별자를 비교 키로 연결하고 접두사 충돌을 차단한다."""
    indexed = {}
    for program_id, value in entries.items():
        key = comparison_key(job, program_id)
        if key in indexed:
            raise ValueError(f"{source}: 접두사 정규화 후 중복 프로그램 {key}")
        indexed[key] = value
    return indexed


def read_windows(path, job):
    """기존 매칭 구간과 실측·100% 예측시간을 프로그램별로 읽는다."""
    groups = defaultdict(dict)
    for row in rows(path, "work_order", "program_id", "status", *WINDOW_ID, "actual_run_seconds", "bell_seconds"):
        if row["work_order"] != job or row["status"] != "matched":
            continue
        program = bell.normalize_id(row["program_id"])
        identity = tuple(int(row[field]) for field in WINDOW_ID)
        _, start, end, start_epoch, end_epoch = identity
        actual, predicted = (bell.number(row[field]) for field in ("actual_run_seconds", "bell_seconds"))
        if (identity in groups[program] or start >= end or start_epoch >= end_epoch
                or actual is None or actual <= 0 or predicted is None or predicted < 0):
            raise ValueError(f"{path}: 중복 또는 유효하지 않은 비교 구간 {program} {identity}")
        groups[program][identity] = {"actual_run_seconds": actual, "bell_seconds": predicted}
    if not groups:
        raise ValueError(f"{path}: {job} 매칭 구간이 없습니다.")
    return comparison_index(job, groups, path)


def program_details(path, run, job, program, windows):
    """최소 이동시간 미달 구간을 표시하고 유지 구간에 150% 예측시간을 채운다."""
    labels = {label for identity in windows for label in identity[1:3]}
    minimum_times_by_label = minimum_times(path, labels, 150.0, bell)
    details = []
    retained_labels = set()
    for identity, window in windows.items():
        start, end = identity[1:3]
        minimum = minimum_times_by_label[end] - minimum_times_by_label[start]
        if not math.isfinite(minimum) or minimum <= 0:
            raise ValueError(f"{path}: 최소 이동시간 경계 오류 {start}–{end}")
        actual = window["actual_run_seconds"]
        shortfall = minimum - actual
        excluded = shortfall > 1e-7
        if not excluded:
            retained_labels.update((start, end))
        details.append({
            "work_order": job, "program_id": program, **dict(zip(WINDOW_ID, identity, strict=True)),
            "actual_run_seconds": actual, "minimum_move_seconds": minimum, "shortfall_seconds": shortfall,
            "excluded": int(excluded), "bell_100_seconds": window["bell_seconds"], "bell_150_seconds": None,
            "error_100_seconds": window["bell_seconds"] - actual, "error_150_seconds": None,
        })
    if retained_labels:
        adjusted_times = estimate_times(bell, path, run, retained_labels)
        for detail in details:
            if detail["excluded"]:
                continue
            start, end = (detail[field] for field in ("start_label", "end_label"))
            predicted = adjusted_times[end] - adjusted_times[start]
            if not math.isfinite(predicted) or predicted <= 0:
                raise ValueError(f"{path}: 150% 계산의 구간 시간이 유효하지 않습니다. {start}–{end}")
            detail["bell_150_seconds"] = predicted
            detail["error_150_seconds"] = predicted - detail["actual_run_seconds"]
    return details


def summarize(scope, job, program, details, target_seconds, target_programs):
    """표본을 고정하고 시간 합계로 배율별 오차와 커버리지를 계산한다."""
    retained = [row for row in details if not row["excluded"]]
    before_actual = math.fsum(row["actual_run_seconds"] for row in details)
    for scale in SCALES:
        windows = [
            {"actual_run_seconds": row["actual_run_seconds"], "bell_seconds": row[f"bell_{scale}_seconds"]}
            for row in retained
        ]
        yield {
            "scope": scope, "work_order": job, "program_id": program, "feed_override_percent": scale,
            "v06_target_programs": target_programs, "v06_target_minutes": target_seconds / 60,
            "before_windows": len(details), "excluded_windows": len(details) - len(retained),
            "before_coverage_pct": 100 * before_actual / target_seconds if target_seconds else None,
            **metrics(windows, target_seconds),
        }


def compare_job(project_root, job, run, target_path):
    """작업번호 하나의 기존 결과와 v06 기준을 연결해 비교한다."""
    targets = comparison_index(job, bell.read_targets(target_path, job), target_path)
    parsed_root = project_root / "analysis" / job / "nc data"
    programs = comparison_index(job, bell.find_programs(parsed_root), parsed_root)
    telemetry = run / "telemetry"
    groups = read_windows(telemetry / "bell_runtime_windows.csv", job)
    recorded = {}
    summary_path = telemetry / "bell_match_summary.csv"
    for row in rows(summary_path, "work_order", "scope", "program_id", "target_seconds"):
        if row["work_order"] != job or row["scope"] != "program":
            continue
        key = bell.normalize_id(row["program_id"])
        if key in recorded:
            raise ValueError(f"{summary_path}: 중복 프로그램 {key}")
        recorded[key] = bell.number(row["target_seconds"])
    recorded = comparison_index(job, recorded, summary_path)

    details = []
    summary = []
    for key, windows in sorted(groups.items()):
        if key not in targets or key not in programs:
            raise ValueError(f"{job}/{key}: v06 Target 또는 NC 파싱 파일이 없습니다.")
        name, minutes = targets[key]
        target_seconds = minutes * 60
        recorded_seconds = recorded.get(key)
        if (target_seconds <= 0 or recorded_seconds is None
                or not math.isclose(target_seconds, recorded_seconds, abs_tol=0.004, rel_tol=0)):
            raise ValueError(f"{summary_path}: {name}의 기존 기준시간 {recorded_seconds}초와 v06 {target_seconds:g}초가 다릅니다.")
        print(f"[{job}] {name} | 기존 매칭 구간 {len(windows)}개", flush=True)
        batch = program_details(programs[key][1], run, job, name, windows)
        details.extend(batch)
        summary.extend(summarize("program", job, name, batch, target_seconds, 1))

    target_seconds = math.fsum(minutes * 60 for _, minutes in targets.values())
    summary.extend(summarize("work_order", job, "", details, target_seconds, len(targets)))
    return details, summary, target_seconds, len(targets)


def main():
    """작업번호별로 실행하고 상세·요약 CSV를 한 출력 폴더에 저장한다."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, required=True)
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("--case", action="append", nargs=3, metavar=("JOB", "BELL_RUN", "V06_TARGET"))
    selection.add_argument("--work-order", nargs="+", metavar="JOB")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    if args.case:
        cases = [(job, Path(run), Path(target)) for job, run, target in args.case]
    else:
        root = args.project_root
        cases = [
            (job, root / f"bell_corner_{job}" / "corner_1.25" / job / "run_001",
             root / "analysis" / "targets" / f"reviewed_program_target_{job}.csv")
            for job in args.work_order
        ]
    jobs = [job for job, _, _ in cases]
    if len(set(jobs)) != len(jobs) or any(not re.fullmatch(r"[A-Za-z0-9_-]+", job) for job in jobs):
        parser.error("작업번호는 중복 없이 영문, 숫자, 밑줄, 하이픈으로 지정하세요.")

    for _, run, target in cases:
        for path in (target, run / "estimate" / "bell_settings.json",
                     run / "telemetry" / "bell_runtime_windows.csv", run / "telemetry" / "bell_match_summary.csv"):
            if not path.is_file():
                raise FileNotFoundError(f"기존 입력 파일이 없습니다: {path}")

    details, summary, targets = [], [], []
    target_programs = 0
    for job, run, target in cases:
        job_details, job_summary, target_seconds, target_count = compare_job(args.project_root, job, run, target)
        details.extend(job_details)
        summary.extend(job_summary)
        targets.append(target_seconds)
        target_programs += target_count
    summary.extend(summarize("overall", "", "", details, math.fsum(targets), target_programs))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(args.output_dir / "bell_feed_override_details.csv", details)
    write_csv(args.output_dir / "bell_feed_override_summary.csv", summary)


if __name__ == "__main__":
    main()
