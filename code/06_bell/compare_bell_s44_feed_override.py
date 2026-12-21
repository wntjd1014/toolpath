"""S44.H의 최소 이동시간 점검과 일반 이송 100%·150% 비교를 실행한다.

기존 Bell 실행의 estimate/bell_settings.json과 telemetry 아래
bell_runtime_windows.csv, bell_match_summary.csv를 사용한다.
최소 이동시간은 일반 이송 150%, 기존 축 속도 한계, 가감속 0초를 적용한다.
"""

import argparse
import math
from pathlib import Path
import sys


JOB = "26M3210D_F03"
PROGRAM = "A-30 정삭/S44.H"
WINDOW_ID = ("cycle_no", "start_label", "end_label", "start_epoch", "end_epoch")
TIME_FIELDS = ("actual_run_seconds", "bell_seconds")


def read_windows(path, rows, normalize):
    """S44.H의 기존 매칭 구간과 실측·예측 시간을 읽는다."""
    program_key = normalize(PROGRAM)
    indexed = {}
    for row in rows(path, "work_order", "program_id", "status", *WINDOW_ID, *TIME_FIELDS):
        if row["work_order"] != JOB or normalize(row["program_id"]) != program_key or row["status"] != "matched":
            continue
        identity = tuple(int(row[field]) for field in WINDOW_ID)
        if identity in indexed:
            raise ValueError(f"{path}: 중복 비교 구간 {identity}")
        _, start, end, start_epoch, end_epoch = identity
        actual, predicted = (float(row[field]) for field in TIME_FIELDS)
        if (start >= end or start_epoch >= end_epoch or not math.isfinite(actual)
                or not math.isfinite(predicted) or actual <= 0 or predicted < 0):
            raise ValueError(f"{path}: 유효하지 않은 비교 구간 {identity}")
        indexed[identity] = dict(zip(TIME_FIELDS, (actual, predicted), strict=True))
    if not indexed:
        raise ValueError(f"{path}: {PROGRAM} 매칭 구간이 없습니다.")
    return indexed


def read_target_seconds(target_path, summary_path, bell, rows):
    """v06 확정 시간과 기존 Bell 비교 기준시간이 일치하는지 확인한다."""
    key = bell.normalize_id(PROGRAM)
    _, minutes = bell.read_targets(target_path, JOB)[key]
    recorded = [
        bell.number(row["target_seconds"])
        for row in rows(summary_path, "work_order", "scope", "program_id", "target_seconds")
        if row["work_order"] == JOB and row["scope"] == "program"
        and bell.normalize_id(row["program_id"]) == key
    ]
    target_seconds = minutes * 60
    if (target_seconds <= 0 or len(recorded) != 1 or recorded[0] is None
            or not math.isclose(target_seconds, recorded[0], abs_tol=0.004, rel_tol=0)):
        raise ValueError(f"{summary_path}: {PROGRAM}의 기준시간이 v06 {target_seconds:g}초와 일치하지 않습니다.")
    return target_seconds


def main():
    """최소 이동시간 기준으로 구간을 선별한 뒤 두 배율의 동일 표본 오차를 저장한다."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--bell-run", type=Path, required=True, help="기존 코너 1.25배 결과의 run 폴더")
    parser.add_argument("--v06-target", type=Path, required=True, help="v06 reviewed_program_target CSV")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    sys.path.insert(0, str(args.project_root / "code" / "06_bell"))
    import estimate_bell_time as bell
    from audit_bell_minimum_time import metrics, minimum_times, write_csv
    from compare_bell_a4_feed_override import estimate_times
    from compare_bell_telemetry import rows

    telemetry = args.bell_run / "telemetry"
    target_seconds = read_target_seconds(args.v06_target, telemetry / "bell_match_summary.csv", bell, rows)
    windows = read_windows(telemetry / "bell_runtime_windows.csv", rows, bell.normalize_id)
    parsed_root = args.project_root / "analysis" / JOB / "nc data"
    _, path = bell.find_programs(parsed_root)[bell.normalize_id(PROGRAM)]
    labels = {label for identity in windows for label in identity[1:3]}
    minimum_at_label = minimum_times(path, labels, 150.0, bell)

    retained = {}
    details = []
    for identity, window in windows.items():
        start, end = identity[1:3]
        actual = window["actual_run_seconds"]
        minimum = minimum_at_label[end] - minimum_at_label[start]
        if not math.isfinite(minimum) or minimum <= 0:
            raise ValueError(f"{path}: 이동시간 경계 오류 {start}–{end}")
        shortfall = minimum - actual
        excluded = shortfall > 1e-7
        detail = {
            "work_order": JOB, "program_id": PROGRAM, **dict(zip(WINDOW_ID, identity, strict=True)),
            "actual_run_seconds": actual, "minimum_move_seconds": minimum,
            "shortfall_seconds": shortfall, "excluded": int(excluded),
            "bell_100_seconds": window["bell_seconds"], "bell_150_seconds": None,
            "error_100_seconds": window["bell_seconds"] - actual, "error_150_seconds": None,
        }
        details.append(detail)
        if not excluded:
            retained[identity] = detail
    if not retained:
        raise ValueError("최소 이동시간 점검 후 비교할 구간이 없습니다.")

    retained_labels = {label for identity in retained for label in identity[1:3]}
    adjusted_times = estimate_times(bell, path, args.bell_run, retained_labels)
    adjusted = []
    for identity, detail in retained.items():
        start, end = identity[1:3]
        predicted = adjusted_times[end] - adjusted_times[start]
        if not math.isfinite(predicted) or predicted <= 0:
            raise ValueError(f"150% 계산의 구간 시간이 유효하지 않습니다. {start}–{end}")
        actual = detail["actual_run_seconds"]
        detail["bell_150_seconds"] = predicted
        detail["error_150_seconds"] = predicted - actual
        adjusted.append({"actual_run_seconds": actual, "bell_seconds": predicted})

    baseline = [windows[identity] for identity in retained]
    before = metrics(list(windows.values()), target_seconds)
    summary = [
        {
            "work_order": JOB, "program_id": PROGRAM, "v06_target_minutes": target_seconds / 60,
            "feed_override_percent": scale, "before_windows": len(windows),
            "excluded_windows": len(windows) - len(retained), "before_coverage_pct": before["coverage_pct"],
            **metrics(paired_windows, target_seconds),
        }
        for scale, paired_windows in ((100, baseline), (150, adjusted))
    ]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(args.output_dir / "bell_s44_feed_override_details.csv", details)
    write_csv(args.output_dir / "bell_s44_feed_override_summary.csv", summary)


if __name__ == "__main__":
    main()
