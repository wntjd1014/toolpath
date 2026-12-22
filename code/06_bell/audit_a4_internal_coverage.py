"""A4.H 437081–440310 구간의 실측 좌표와 가동시간 로그를 대조한다.

python3 -B /home/aivill/toolpath/code/06_bell/audit_a4_internal_coverage.py

A4.H의 이 구간에는 앞선 경계 진단과 같은 실측 XYZ 및 W2 좌표계를 사용한다.
가동시간은 기존 비교와 같이 (왼쪽 epoch, 오른쪽 epoch]의 run_seconds_inc를 합산한다.
최소 이동시간은 전체 NC 경로를 순서대로 이동하고 가감속 시간이 0이라는 가정의 하한이다.
하한을 만족해도 실제 전 블록을 실행했다고 확정할 수 없다.
"""

import argparse
from collections import defaultdict
import math
from pathlib import Path
from types import SimpleNamespace

import estimate_bell_time as bell
from audit_a4_window_boundaries import JOB, PROGRAM, load_windows, match_boundary
from audit_bell_minimum_time import write_csv
from compare_bell_telemetry import key, label, resolve_log_dir, rows


BOUNDS = (437081, 440310)
XYZ = "xyz"
FRAME = "W2"


def read_a4_log(path, machine, first, last, program_field, *fields):
    """지정된 시각 범위에서 같은 작업번호·설비·프로그램의 행만 읽는다."""
    for row in rows(path, "id", "epoch", "work_order_no", "machine_id", program_field, *fields):
        if row["machine_id"] != machine or row["work_order_no"] != JOB:
            continue
        if key(row[program_field]).rsplit("/", 1)[-1] != "a4.h":
            continue
        epoch = int(row["epoch"])
        if first <= epoch <= last:
            yield epoch, int(row["id"]), row


def read_path(path, low, high, override):
    """후보 선분과 거리·이동시간 하한의 누적값을 만들고 미지원 블록도 표시한다."""
    geometry, lengths, prefix = {}, {}, {}
    totals = [0.0, 0.0, 0.0, 0]
    previous = -1
    start_fields = tuple(f"prev_{axis}" for axis in XYZ)
    for row in rows(path, *sorted(bell.BLOCK_FIELDS | set(XYZ) | set(start_fields))):
        n = label(row["nc_label"])
        if n is None or not low <= n <= high:
            continue
        line = int(row["line_no"])
        if line <= previous or n in prefix:
            raise ValueError(f"{path}: 중복 라벨 또는 행 순서 오류 {n}")
        previous = line
        delta = tuple(bell.number(row[f"delta_{axis}"]) for axis in XYZ)
        eligible = (
            row["motion_type"] == "L" and row["coordinate_frame_id"] == FRAME
            and row["move_distance_status"] == "computed"
            and "1" not in (row["a_commanded"], row["c_commanded"])
            and None not in delta
        )
        length = math.hypot(*delta) if eligible else 0.0
        feed = row["feed_rate_effective"].strip()
        rapid = feed.replace(" ", "").upper() == "FMAX"
        numeric = bell.number(feed) or 0.0
        if eligible and length <= bell.EPS:
            prefix[n] = tuple(totals)
            continue
        if eligible and (rapid or numeric > 0):
            end = tuple(bell.number(row[axis]) for axis in XYZ)
            start = tuple(bell.number(row[field]) for field in start_fields)
            if None not in end:
                start = tuple(e - d if s is None and d == 0 else s for e, d, s in zip(end, delta, start))
                if None not in start:
                    geometry[n] = (line, FRAME, start, end)
            axis_limits = bell.AXIS_RAPID_MM_S if rapid else bell.AXIS_FEED_MM_S
            direction = tuple(value / length for value in delta)
            speed = min(bell.PATH_SPEED, bell.axis_limit(direction, axis_limits))
            assumed = speed if rapid else min(speed, numeric / 60 * override / 100)
            values = (length, length / speed, length / assumed)
            lengths[n] = values
            for i, value in enumerate(values):
                totals[i] += value
        else:
            totals[3] += 1
        prefix[n] = tuple(totals)
    return geometry, lengths, prefix


def match_samples(telemetry, geometry, radius):
    """실측점별 후보를 확인하고 같은 epoch의 위치가 여럿이면 표시한다."""
    options = SimpleNamespace(same_frame=True, label_radius=radius,
                              max_distance_mm=0.5, ambiguity_mm=0.05, endpoint_mm=0.05)
    matches = []
    xyz_fields = tuple(f"axis_pos_{axis}" for axis in XYZ)
    for epoch, sample_id, row in telemetry:
        n = label(row["program_lines"])
        point = tuple(bell.number(row[field]) for field in xyz_fields)
        result = {"epoch": epoch, "sample_id": sample_id, "nominal_label": n,
                  **dict.fromkeys(("status", "epoch_xyz_candidates", "actual_x", "actual_y", "actual_z",
                                   "nc_x", "nc_y", "nc_z", "nc_frame_id", "nominal_endpoint_distance_mm",
                                   "nearest_distance_mm", "matched_label", "fraction", "position",
                                   "projected_x", "projected_y", "projected_z"))}
        if n is None or None in point:
            result["status"] = "missing_label_or_xyz"
        else:
            match_boundary(result, [(n, point)], geometry, options, None)
        matches.append(result)
    by_epoch = defaultdict(list)
    for result in matches:
        by_epoch[result["epoch"]].append(result)
    for result in matches:
        result["telemetry_rows_at_epoch"] = len(by_epoch[result["epoch"]])
    return matches, by_epoch


def path_span(left, right, lengths, prefix):
    """두 투영점 사이의 순방향 경로 거리와 시간 하한을 반환한다."""
    start, end = left["matched_label"], right["matched_label"]
    a, b = left["fraction"], right["fraction"]
    if (end, b) < (start, a):
        return None
    values = tuple(
        max(0.0, prefix[end][i] - prefix[start][i] + (1 - a) * lengths[start][i]
            - (1 - b) * lengths[end][i])
        for i in range(3)
    )
    return (*values, prefix[end][3] - prefix[start][3])


def compare_intervals(by_epoch, runtime, lengths, prefix, tolerance):
    """좌표가 유일한 인접 시각의 경로와 원본 가동시간 증가분을 대조한다."""
    result = []
    epochs = sorted(by_epoch)
    runtime_index = 0
    for first, last in zip(epochs, epochs[1:]):
        while runtime_index < len(runtime) and runtime[runtime_index][0] <= first:
            runtime_index += 1
        next_index = runtime_index
        while next_index < len(runtime) and runtime[next_index][0] <= last:
            next_index += 1
        records = runtime[runtime_index:next_index]
        runtime_index = next_index
        increments = [bell.number(row["run_seconds_inc"]) for _, _, row in records]
        actual = math.fsum(increments) if increments and all(x is not None and x >= 0 for x in increments) else None
        left, right = by_epoch[first], by_epoch[last]
        row = {
            "start_epoch": first, "end_epoch": last, "elapsed_seconds": last - first,
            "runtime_rows": len(records), "runtime_ids": "|".join(str(i) for _, i, _ in records),
            "runtime_labels": "|".join(q["program_line"] for _, _, q in records),
            "runtime_sample_at_start": int(any(e == first for e, _, _ in runtime)),
            "runtime_sample_at_end": int(any(e == last for e, _, _ in records)),
            "logged_run_seconds": actual, "status": "unmatched_xyz",
            **dict.fromkeys(("start_matched_label", "end_matched_label", "distance_mm",
                             "axis_limit_min_seconds", "feed_limit_min_seconds", "unsupported_nc_blocks",
                             "axis_limit_shortfall_seconds", "feed_limit_shortfall_seconds")),
        }
        # 서로 다른 두 위치가 같은 초에 들어오면 초 단위 로그로 순서를 단정할 수 없다.
        positions = [{(q["matched_label"], q["fraction"]) for q in edge} for edge in (left, right)]
        if any(len(group) != 1 for group in positions):
            row["status"] = "ambiguous_xyz_at_epoch"
        elif all(q["status"] == "matched" for q in left + right):
            row["start_matched_label"], row["end_matched_label"] = (
                left[0]["matched_label"], right[0]["matched_label"]
            )
            span = path_span(left[0], right[0], lengths, prefix)
            if span is None:
                row["status"] = "path_reversal"
            else:
                distance, axis_min, feed_min, unsupported = span
                row.update(distance_mm=distance, axis_limit_min_seconds=axis_min,
                           feed_limit_min_seconds=feed_min, unsupported_nc_blocks=unsupported)
                if actual is None or not (row["runtime_sample_at_start"] and row["runtime_sample_at_end"]):
                    row["status"] = "runtime_boundary_unconfirmed"
                else:
                    row.update(axis_limit_shortfall_seconds=axis_min - actual,
                               feed_limit_shortfall_seconds=feed_min - actual)
                    if axis_min - actual > tolerance:
                        row["status"] = "below_axis_limit"
                    elif feed_min - actual > tolerance:
                        row["status"] = "below_assumed_feed_limit"
                    elif unsupported:
                        row["status"] = "unsupported_path_blocks"
                    else:
                        row["status"] = "consistent_with_time_bounds"
        result.append(row)
    return result


def main():
    """샘플·인접 구간·전체 판정 CSV를 출력한다."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--bell-run", type=Path)
    parser.add_argument("--log-dir", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--machine-id", default="Dino_Max#3")
    parser.add_argument("--label-radius", type=int, default=50)
    parser.add_argument("--feed-override-percent", type=float, default=150.0)
    parser.add_argument("--tolerance-seconds", type=float, default=0.0)
    args = parser.parse_args()
    if (args.label_radius < 0 or not math.isfinite(args.feed_override_percent)
            or args.feed_override_percent <= 0 or not math.isfinite(args.tolerance_seconds)
            or args.tolerance_seconds < 0):
        parser.error("라벨 반경·시간 여유는 0 이상, 이송 배율은 유한한 양수여야 합니다.")
    root = args.project_root
    test_root = root / "bell" / "test"
    run = args.bell_run or test_root / f"bell_corner_{JOB}" / "corner_1.25" / JOB / "run_001"
    log_dir = args.log_dir or resolve_log_dir(root / "data", JOB)
    window = load_windows(run)[BOUNDS]
    first, last = (int(window[f"{side}_epoch"]) for side in ("start", "end"))
    telemetry = sorted(read_a4_log(log_dir / "machining_telemetry.csv", args.machine_id, first, last,
                                  "program_no", "program_lines", *(f"axis_pos_{axis}" for axis in XYZ)))
    runtime = sorted(read_a4_log(log_dir / "runtime_samples.csv", args.machine_id, first, last,
                                "program_name", "program_line", "run_seconds_inc"))
    if len({epoch for epoch, _, _ in telemetry}) < 2:
        raise ValueError("실측 이송 로그에 비교 가능한 시각이 두 개 이상 필요합니다.")
    labels = [n for _, _, row in telemetry if (n := label(row["program_lines"])) is not None]
    low, high = min(*BOUNDS, *labels) - args.label_radius, max(*BOUNDS, *labels) + args.label_radius
    _, path = bell.find_programs(root / "analysis" / JOB / "nc data")[key(PROGRAM)]
    geometry, lengths, prefix = read_path(path, low, high, args.feed_override_percent)
    matches, by_epoch = match_samples(telemetry, geometry, args.label_radius)
    intervals = compare_intervals(by_epoch, runtime, lengths, prefix, args.tolerance_seconds)

    increments = [bell.number(row["run_seconds_inc"]) for epoch, _, row in runtime if first < epoch <= last]
    logged = math.fsum(increments) if increments and all(x is not None and x >= 0 for x in increments) else None
    before = float(window["actual_run_seconds"])
    reproduced = logged is not None and math.isclose(logged, before, abs_tol=1e-6, rel_tol=0)
    complete = first in by_epoch and last in by_epoch
    status = "coverage_unconfirmed"
    if reproduced and complete:
        if any(r["status"] == "below_axis_limit" for r in intervals):
            status = "inconsistent_with_axis_limits"
        elif any(r["status"] == "below_assumed_feed_limit" for r in intervals):
            status = "inconsistent_with_assumed_feed_limit"
        elif all(r["status"] == "consistent_with_time_bounds" for r in intervals):
            status = "consistent_with_bounds_execution_unconfirmed"

    summary = [{
        "work_order": JOB, "program_id": PROGRAM, "cycle_no": window["cycle_no"],
        "start_label": BOUNDS[0], "end_label": BOUNDS[1], "start_epoch": first, "end_epoch": last,
        "existing_recorded_seconds": before, "raw_logged_seconds": logged,
        "recorded_time_reproduced": int(reproduced), "xyz_spans_both_epochs": int(complete),
        "feed_override_percent_assumed": args.feed_override_percent, "tolerance_seconds": args.tolerance_seconds,
        "xyz_samples": len(matches), "matched_xyz_samples": sum(q["status"] == "matched" for q in matches),
        "intervals": len(intervals), "below_axis_limit_intervals": sum(r["status"] == "below_axis_limit" for r in intervals),
        "below_assumed_feed_limit_intervals": sum(r["status"] == "below_assumed_feed_limit" for r in intervals),
        "status": status,
    }]
    output = args.output_dir or test_root / "bell_a4_internal_coverage"
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "a4_internal_xyz.csv", matches)
    write_csv(output / "a4_internal_intervals.csv", intervals)
    write_csv(output / "a4_internal_summary.csv", summary)


if __name__ == "__main__":
    main()
