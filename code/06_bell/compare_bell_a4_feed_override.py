"""A4.H의 기존 469개 구간에서 일반 이송 배율 100%와 150%를 비교한다."""

import argparse
import csv
import io
import json
import math
from pathlib import Path
import sys


JOB = "26M3210D_F03"
PROGRAM = "A-30 정삭/A4.H"
WINDOW_ID = ("cycle_no", "start_label", "end_label", "start_epoch", "end_epoch")
TIME_FIELDS = ("actual_run_seconds", "bell_seconds")


def retained_windows(audit_path, baseline_path, rows, normalize):
    """감사 결과에서 유지된 구간을 기존 Bell 결과의 원래 시간과 연결한다."""
    program_key = normalize(PROGRAM)
    selected = {}
    for row in rows(audit_path, "work_order", "program_id", "excluded", *WINDOW_ID, *TIME_FIELDS):
        if row["work_order"] != JOB or normalize(row["program_id"]) != program_key or row["excluded"] != "0":
            continue
        identity = tuple(row[field] for field in WINDOW_ID)
        if identity in selected:
            raise ValueError(f"{audit_path}: 중복 구간 {identity}")
        selected[identity] = row
    if len(selected) != 469:
        raise ValueError(f"{audit_path}: A4.H 유지 구간 469개가 필요합니다. 확인된 건수 {len(selected)}개")

    baseline = {}
    for row in rows(baseline_path, "work_order", "program_id", "status", *WINDOW_ID, *TIME_FIELDS):
        if row["work_order"] != JOB or normalize(row["program_id"]) != program_key or row["status"] != "matched":
            continue
        identity = tuple(row[field] for field in WINDOW_ID)
        if identity not in selected:
            continue
        if identity in baseline:
            raise ValueError(f"{baseline_path}: 중복 구간 {identity}")
        for name in TIME_FIELDS:
            value = float(row[name])
            if not math.isfinite(value) or not math.isclose(
                value, float(selected[identity][name]), abs_tol=1e-7, rel_tol=0
            ):
                raise ValueError(f"{baseline_path}: 감사 결과와 {name}이 다릅니다. {identity}")
            row[name] = value
        if row["actual_run_seconds"] <= 0 or row["bell_seconds"] < 0:
            raise ValueError(f"{baseline_path}: 구간 시간이 유효하지 않습니다. {identity}")
        baseline[identity] = row
    if missing := selected.keys() - baseline.keys():
        raise ValueError(f"{baseline_path}: 유지 구간 {len(missing)}개가 누락됐습니다.")
    return [baseline[identity] for identity in selected]


def estimate_times(bell, path, baseline_run, labels):
    """전체 경로를 계산하고 비교 구간 경계의 150% 누적 이동시간을 반환한다."""
    settings_path = baseline_run / "estimate" / "bell_settings.json"
    settings = json.loads(settings_path.read_text(encoding="utf-8-sig"))
    scales = bell.ConstraintScales(1.25, 1.0, 2.0)
    for name, expected in (("corner_speed_scale", 1.25), ("acceleration_scale", 1.0), ("jerk_scale", 2.0)):
        if settings[name] != expected:
            raise ValueError(f"{settings_path}: 기존 {name}은 {expected}여야 합니다.")
    if settings.get("feed_override_percent", 100.0) != 100.0:
        raise ValueError(f"{settings_path}: 비교 기준 일반 이송 배율은 100%여야 합니다.")
    prefix = path.name.removesuffix(bell.BLOCK_SUFFIX)
    events = bell.read_events(path.with_name(prefix + "_nc_events.csv"))[0]
    _, segments, _, _ = bell.read_segments(
        path, events, float(settings["corner_tolerance_fallback_mm"]), False,
        scales=scales, match_labels=labels, feed_override_percent=150.0,
    )
    with io.StringIO(newline="") as output:
        bell.estimate(segments, output, corner_speed_scale=scales.corner_speed_scale, match_only=True)
        output.seek(0)
        times = {}
        for row in csv.DictReader(output):
            label = int(row["nc_label"])
            if label in times:
                raise ValueError(f"{path}: 중복 경계 라벨 {label}")
            times[label] = float(row["cumulative_seconds"])
    if missing := labels - times.keys():
        raise ValueError(f"{path}: 150% 계산에서 경계 라벨 {len(missing)}개가 누락됐습니다.")
    return times


def main():
    """기존 구간과 실측시간을 고정해 배율별 합산 오차와 WAPE를 저장한다."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--bell-run", type=Path, required=True, help="기존 코너 1.25배 결과의 run 폴더")
    parser.add_argument("--audit-details", type=Path, required=True, help="최소 이동시간 점검 상세 CSV")
    parser.add_argument("--v06-target", type=Path, help="확정 v06 가공시간 CSV 경로")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    sys.path.insert(0, str(args.project_root / "code" / "06_bell"))
    import estimate_bell_time as bell
    from audit_bell_minimum_time import metrics, write_csv
    from compare_bell_telemetry import rows

    analysis = args.project_root / "analysis"
    target_path = args.v06_target or (
        analysis / "target_tests" / "v06" / "targets" / f"reviewed_program_target_{JOB}.csv"
    )
    program_key = bell.normalize_id(PROGRAM)
    _, target_minutes = bell.read_targets(target_path, JOB)[program_key]
    if not math.isclose(target_minutes, 548.10, abs_tol=1e-6, rel_tol=0):
        raise ValueError(f"{target_path}: A4.H의 확정 v06 시간 548.10분과 다릅니다.")

    baseline = retained_windows(
        args.audit_details, args.bell_run / "telemetry" / "bell_runtime_windows.csv", rows, bell.normalize_id,
    )
    boundaries = [(int(row["start_label"]), int(row["end_label"])) for row in baseline]
    labels = {label for boundary in boundaries for label in boundary}
    _, path = bell.find_programs(analysis / JOB / "nc data")[program_key]
    times = estimate_times(bell, path, args.bell_run, labels)

    candidate = []
    details = []
    for row, (start, end) in zip(baseline, boundaries, strict=True):
        actual = row["actual_run_seconds"]
        original = row["bell_seconds"]
        adjusted = times[end] - times[start]
        if not math.isfinite(adjusted) or adjusted <= 0:
            raise ValueError(f"150% 계산의 구간 시간이 유효하지 않습니다. {start}–{end}")
        candidate.append({"actual_run_seconds": actual, "bell_seconds": adjusted})
        details.append({
            "work_order": JOB, "program_id": PROGRAM, **{name: row[name] for name in WINDOW_ID},
            "actual_run_seconds": actual, "bell_100_seconds": original, "bell_150_seconds": adjusted,
            "error_100_seconds": original - actual, "error_150_seconds": adjusted - actual,
        })
    summary = [
        {"work_order": JOB, "program_id": PROGRAM, "feed_override_percent": scale,
         "v06_target_minutes": target_minutes, **metrics(windows, target_minutes * 60)}
        for scale, windows in ((100, baseline), (150, candidate))
    ]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(args.output_dir / "bell_a4_feed_override_details.csv", details)
    write_csv(args.output_dir / "bell_a4_feed_override_summary.csv", summary)


if __name__ == "__main__":
    main()
