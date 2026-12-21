"""기존 Bell 비교 구간의 최소 이동시간을 점검하고 제외 전후 지표를 저장한다.

python audit_bell_minimum_time.py --project-root D:/toolpath --work-order 26M3210D_F03
  --bell-run /path/to/run_001 --program-id "A-30 정삭/A4.H"
  --feed-override-percent 150

위 실행 예시는 한 줄로 입력한다. --program-id를 생략하면 매칭 프로그램 전체를 점검한다.
서버에 v06 파일을 다른 위치에 두었다면 --v06-target으로 직접 지정한다.
"""

import argparse
from collections import defaultdict
import csv
import math
from pathlib import Path
import sys
from uuid import uuid4


def minimum_times(path, labels, override, bell):
    """비교 경계 블록에서 가감속 없는 누적 이동시간을 계산한다."""
    by_label = {}
    cumulative = 0.0
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if missing := bell.BLOCK_FIELDS - set(reader.fieldnames or ()):
            raise ValueError(f"{path}: 필수 열 누락 {sorted(missing)}")
        for row in reader:
            if (row["motion_type"] != "L" or not row["coordinate_frame_id"]
                    or row["move_distance_status"] != "computed"
                    or "1" in (row["a_commanded"], row["c_commanded"])):
                continue
            delta = tuple(bell.number(row[f"delta_{axis}"]) for axis in "xyz")
            if None in delta or (distance := math.hypot(*delta)) <= bell.EPS:
                continue
            feed = row["feed_rate_effective"].strip()
            rapid = feed.replace(" ", "").upper() == "FMAX"
            feed_value = bell.number(feed)
            if not rapid and (feed_value is None or feed_value <= 0):
                continue
            direction = tuple(component / distance for component in delta)
            axis_limits = bell.AXIS_RAPID_MM_S if rapid else bell.AXIS_FEED_MM_S
            limit = min(bell.PATH_SPEED, bell.axis_limit(direction, axis_limits))
            if not rapid:
                limit = min(limit, feed_value * override / 6000)
            cumulative += distance / limit
            try:
                label = int(row["nc_label"])
            except ValueError:
                continue
            if label in labels:
                if label in by_label:
                    raise ValueError(f"{path}: 중복 비교 경계 라벨 {label}")
                by_label[label] = cumulative
    if missing := labels - by_label.keys():
        raise ValueError(f"{path}: 비교 경계 라벨 누락 {sorted(missing)[:10]}")
    return by_label


def metrics(windows, target_seconds):
    """가동시간 커버리지와 Bell 오차를 같은 표본에서 계산한다."""
    actual = math.fsum(row["actual_run_seconds"] for row in windows)
    predicted = math.fsum(row["bell_seconds"] for row in windows)
    absolute = math.fsum(abs(row["bell_seconds"] - row["actual_run_seconds"]) for row in windows)
    return {
        "windows": len(windows),
        "actual_minutes": actual / 60,
        "bell_minutes": predicted / 60,
        "coverage_pct": actual / target_seconds * 100 if target_seconds else None,
        "error_minutes": (predicted - actual) / 60,
        "error_pct": (predicted - actual) / actual * 100 if actual else None,
        "wape_pct": absolute / actual * 100 if actual else None,
    }


def write_csv(path, records):
    """CSV를 완전히 작성한 뒤 한 번에 게시한다."""
    temporary = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        with temporary.open("x", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=records[0])
            writer.writeheader()
            for row in records:
                writer.writerow({k: round(v, 8) if isinstance(v, float) else v for k, v in row.items()})
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def main():
    """기존 Bell 결과에서 제외 구간 상세와 프로그램별 요약을 만든다."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--work-order", required=True)
    parser.add_argument("--bell-run", type=Path, required=True, help="telemetry 폴더의 상위 run 폴더")
    parser.add_argument("--program-id", action="append", help="공정/프로그램명. 여러 번 지정 가능")
    parser.add_argument("--v06-target", type=Path, help="v06 reviewed_program_target CSV")
    parser.add_argument("--feed-override-percent", type=float, required=True, help="적용할 일반 이송 배율. 예: 150")
    parser.add_argument("--tolerance-seconds", type=float, default=0.0, help="최소시간 초과 판정의 여유")
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    if not math.isfinite(args.feed_override_percent) or args.feed_override_percent <= 0:
        parser.error("--feed-override-percent는 양수여야 합니다.")
    if not math.isfinite(args.tolerance_seconds) or args.tolerance_seconds < 0:
        parser.error("--tolerance-seconds는 0 이상이어야 합니다.")

    sys.path.insert(0, str(args.project_root / "code" / "06_bell"))
    import estimate_bell_time as bell
    from compare_bell_telemetry import rows

    analysis = args.project_root / "analysis"
    target_path = args.v06_target or (
        analysis / "target_tests" / "v06" / "targets" / f"reviewed_program_target_{args.work_order}.csv"
    )
    targets = bell.read_targets(target_path, args.work_order)
    programs = bell.find_programs(analysis / args.work_order / "nc data")
    requested = {bell.normalize_id(program) for program in args.program_id or ()}
    windows_path = args.bell_run / "telemetry" / "bell_runtime_windows.csv"
    summary_path = windows_path.with_name("bell_match_summary.csv")
    recorded_targets = {}
    for row in rows(summary_path, "scope", "program_id", "target_seconds", "work_order"):
        if row["scope"] == "program" and row["work_order"] == args.work_order:
            recorded_targets[bell.normalize_id(row["program_id"])] = bell.number(row["target_seconds"])

    groups = defaultdict(list)
    identifiers = ("cycle_no", "start_label", "end_label", "start_epoch", "end_epoch")
    fields = ("work_order", "program_id", "status", *identifiers, "actual_run_seconds", "bell_seconds")
    seen = set()
    for row in rows(windows_path, *fields):
        key = bell.normalize_id(row["program_id"])
        if row["status"] != "matched" or row["work_order"] != args.work_order or requested and key not in requested:
            continue
        identity = (key, *(row[field] for field in identifiers))
        if identity in seen:
            raise ValueError(f"{windows_path}: 중복 비교 구간 {identity}")
        seen.add(identity)
        for field in ("start_label", "end_label"):
            row[field] = int(row[field])
        for field in ("actual_run_seconds", "bell_seconds"):
            row[field] = bell.number(row[field])
        actual, predicted = row["actual_run_seconds"], row["bell_seconds"]
        if row["start_label"] >= row["end_label"] or actual is None or actual <= 0 or predicted is None or predicted < 0:
            raise ValueError(f"{windows_path}: 유효하지 않은 비교 구간 {identity}")
        groups[key].append(row)
    if missing := requested - groups.keys():
        raise ValueError(f"매칭 구간이 없는 프로그램: {', '.join(sorted(missing))}")
    if not groups:
        raise ValueError(f"{windows_path}: 매칭 구간이 없습니다.")

    summary = []
    details = []
    for key, windows in sorted(groups.items()):
        if key not in targets or key not in programs:
            raise ValueError(f"{key}: v06 Target 또는 NC 파싱 파일이 없습니다.")
        target_seconds = targets[key][1] * 60
        recorded = recorded_targets.get(key)
        if target_seconds <= 0 or recorded is None or not math.isclose(
            target_seconds, recorded, abs_tol=0.004, rel_tol=0
        ):
            raise ValueError(f"{key}: Bell 비교의 기준시간 {recorded}초와 v06 {target_seconds:g}초가 다릅니다.")
        labels = {row[field] for row in windows for field in ("start_label", "end_label")}
        cumulative = minimum_times(programs[key][1], labels, args.feed_override_percent, bell)
        retained = []
        for row in windows:
            minimum = cumulative[row["end_label"]] - cumulative[row["start_label"]]
            if minimum <= 0:
                raise ValueError(f"{key}: 블록 순서 또는 이동거리 오류 {row['start_label']}–{row['end_label']}")
            shortfall = minimum - row["actual_run_seconds"]
            excluded = shortfall > args.tolerance_seconds + 1e-7
            if not excluded:
                retained.append(row)
            details.append({
                "work_order": args.work_order, "program_id": row["program_id"],
                **{field: row[field] for field in identifiers},
                "actual_run_seconds": row["actual_run_seconds"], "bell_seconds": row["bell_seconds"],
                "minimum_move_seconds": minimum, "shortfall_seconds": shortfall,
                "excluded": int(excluded),
            })
        summary.append({
            "work_order": args.work_order, "program_id": targets[key][0],
            "v06_target_minutes": targets[key][1],
            "feed_override_percent": args.feed_override_percent,
            "tolerance_seconds": args.tolerance_seconds,
            "excluded_windows": len(windows) - len(retained),
            **{f"{stage}_{name}": value for stage, data in (("before", windows), ("after", retained))
               for name, value in metrics(data, target_seconds).items()},
        })

    args.output_dir.mkdir(parents=True, exist_ok=True)
    prefix = f"bell_minimum_time_{args.work_order}"
    write_csv(args.output_dir / f"{prefix}_details.csv", details)
    write_csv(args.output_dir / f"{prefix}_summary.csv", summary)


if __name__ == "__main__":
    main()
