"""A4.H 두 구간의 실측 XYZ와 NC 경계를 대조한다.

python3 -B /home/aivill/toolpath/code/06_bell/audit_a4_window_boundaries.py

기존 Bell 결과는 <프로젝트>/bell/test/bell_corner_26M3210D_F03 아래에서 읽고,
진단 CSV는 <프로젝트>/bell/test/bell_a4_window_boundaries에 저장한다.
좌표계가 확인되면 --same-frame 또는 --telemetry-to-nc FILE을 지정한다.
변환 파일은 실측 XYZ(mm)를 NC XYZ(mm)로 바꾸는 3행 4열 JSON 배열이다.
보정 시간은 관측 위치 사이의 Bell 시간이며 블록 완료 시각을 추정하지 않는다.
"""

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path

import estimate_bell_time as bell
from audit_bell_minimum_time import write_csv
from compare_bell_a4_feed_override import JOB, PROGRAM
from compare_bell_telemetry import key, label, resolve_log_dir, rows


WINDOWS = ((437081, 440310), (46923, 48414))
AXES = "xyz"


def load_windows(run):
    """기존 Bell 결과에서 두 구간의 선정 회차와 시간 경계를 찾는다."""
    path = run / "telemetry" / "bell_runtime_windows.csv"
    found = {}
    for row in rows(path, "work_order", "program_id", "status", "cycle_no", "start_label",
                    "end_label", "start_epoch", "end_epoch", "actual_run_seconds", "bell_seconds"):
        if row["work_order"] != JOB or key(row["program_id"]) != key(PROGRAM) or row["status"] != "matched":
            continue
        bounds = label(row["start_label"]), label(row["end_label"])
        if bounds not in WINDOWS:
            continue
        if bounds in found:
            raise ValueError(f"{path}: 중복 비교 구간 {bounds}")
        found[bounds] = row
    if missing := set(WINDOWS) - found.keys():
        raise ValueError(f"{path}: 비교 구간 누락 {sorted(missing)}")
    return found


def read_samples(path, epochs, machine):
    """동일 작업·프로그램·설비의 경계 시각에 기록된 XYZ를 모은다."""
    positions = defaultdict(set)
    fields = tuple(f"axis_pos_{axis}" for axis in AXES)
    for row in rows(path, "work_order_no", "machine_id", "program_no", "epoch", "program_lines", *fields):
        if (row["work_order_no"] != JOB or row["machine_id"] != machine
                or key(row["program_no"]).rsplit("/", 1)[-1] != "a4.h"):
            continue
        epoch = int(row["epoch"])
        if epoch in epochs:
            point = tuple(bell.number(row[field]) for field in fields)
            if None not in point:
                positions[epoch].add((label(row["program_lines"]), point))
    return positions


def read_path(path, radius):
    """지정 블록 주변에서 Bell이 계산할 수 있는 XYZ 직선 선분을 읽는다."""
    segments = {}
    bounds = {n for pair in WINDOWS for n in pair}
    xyz_fields = tuple(f"{prefix}{axis}" for prefix in ("prev_", "", "delta_") for axis in AXES)
    for row in rows(path, *sorted(bell.BLOCK_FIELDS | set(xyz_fields))):
        n = label(row["nc_label"])
        if n is None or all(abs(n - bound) > radius for bound in bounds):
            continue
        if (row["motion_type"] != "L" or not row["coordinate_frame_id"]
                or row["move_distance_status"] != "computed"
                or "1" in (row["a_commanded"], row["c_commanded"])):
            continue
        feed = row["feed_rate_effective"].strip()
        if feed.replace(" ", "").upper() != "FMAX" and (bell.number(feed) or 0) <= 0:
            continue
        start, end, delta = (tuple(bell.number(row[f"{prefix}{axis}"]) for axis in AXES)
                             for prefix in ("prev_", "", "delta_"))
        if None in end or None in delta or math.hypot(*delta) <= bell.EPS:
            continue
        start = tuple(e - d if s is None and d == 0 else s for e, d, s in zip(end, delta, start))
        if None in start:
            continue
        if n in segments:
            raise ValueError(f"{path}: 중복 블록 라벨 {n}")
        segments[n] = (int(row["line_no"]), row["coordinate_frame_id"], start, end)
    return segments


def project(point, start, end):
    """관측점을 선분에 투영해 진행률, 잔차 거리, 선분 길이를 구한다."""
    delta = tuple(b - a for a, b in zip(start, end))
    length = math.hypot(*delta)
    if length <= bell.EPS:
        raise ValueError("XYZ 끝점으로 재구성한 선분 길이가 0입니다.")
    fraction = sum((p - a) * d for p, a, d in zip(point, start, delta)) / length**2
    fraction = min(1.0, max(0.0, fraction))
    closest = tuple(a + fraction * d for a, d in zip(start, delta))
    return math.dist(point, closest), fraction, length, closest


def match_boundary(result, samples, path, args, matrix):
    """동일 시각의 관측점과 같은 좌표계의 후보 선분을 보수적으로 매칭한다."""
    nominal = result["nominal_label"]
    exact = {p for n, p in samples if n == nominal}
    result["epoch_xyz_candidates"] = len({p for _, p in samples})
    if len(exact) != 1:
        result["status"] = "missing_nominal_xyz" if not exact else "ambiguous_nominal_xyz"
        return
    point = next(iter(exact))
    result.update(zip(("actual_x", "actual_y", "actual_z"), point))
    if matrix is None and not args.same_frame:
        result["status"] = "coordinate_frame_unverified"
        return
    if nominal not in path:
        result["status"] = "nominal_nc_segment_missing"
        return
    if matrix is not None:
        point = tuple(math.fsum(a * b for a, b in zip(row, (*point, 1.0))) for row in matrix)
        if not all(map(math.isfinite, point)):
            raise ValueError("좌표 변환 결과가 유한하지 않습니다.")
    result.update(zip(("nc_x", "nc_y", "nc_z"), point))
    frame = path[nominal][1]
    result["nc_frame_id"] = frame
    result["nominal_endpoint_distance_mm"] = math.dist(point, path[nominal][3])
    candidates = []
    for n, (line, candidate_frame, start, end) in path.items():
        if candidate_frame == frame and abs(n - nominal) <= args.label_radius:
            distance, fraction, length, closest = project(point, start, end)
            candidates.append((distance, line, n, fraction, length, closest))
    candidates.sort()
    distance, _, n, fraction, length, closest = candidates[0]
    result["nearest_distance_mm"] = distance
    if distance > args.max_distance_mm:
        result["status"] = "outside_path_tolerance"
        return
    alternatives = [c for c in candidates[1:] if c[0] <= min(args.max_distance_mm, distance + args.ambiguity_mm)]
    # 인접하는 선분의 공통 끝점은 Bell 시간상 하나의 경계다.
    def shared_vertex(candidate):
        """연속 파일 행이 공유하는 같은 끝점인지 확인한다."""
        _, line, _, other_fraction, _, other_point = candidate
        line_gap = line - path[n][0]
        return ((line_gap, fraction, other_fraction) in ((1, 1.0, 0.0), (-1, 0.0, 1.0))
                and math.dist(closest, other_point) <= bell.EPS)

    if any(not shared_vertex(candidate) for candidate in alternatives):
        result["status"] = "ambiguous_nc_segments"
        return
    if fraction * length <= args.endpoint_mm:
        position = "block_start"
    elif (1 - fraction) * length <= args.endpoint_mm:
        position = "block_end"
    else:
        position = "block_interior"
    result.update(zip(("projected_x", "projected_y", "projected_z"), closest))
    result.update(status="matched", matched_label=n, fraction=fraction, position=position)


def bell_positions(path, run, locations):
    """기존 설정과 전체 경로로 각 관측 위치의 Bell 누적시간을 구한다."""
    settings_path = run / "estimate" / "bell_settings.json"
    settings = json.loads(settings_path.read_text(encoding="utf-8-sig"))
    scales = bell.ConstraintScales(**{
        name: float(settings[name]) for name in ("corner_speed_scale", "acceleration_scale", "jerk_scale")
    })
    prefix = path.name.removesuffix(bell.BLOCK_SUFFIX)
    events = bell.read_events(path.with_name(prefix + "_nc_events.csv"))[0]
    _, segments, _, _ = bell.read_segments(
        path, events, float(settings["corner_tolerance_fallback_mm"]), False, scales=scales,
        match_labels=set(locations), feed_override_percent=float(settings.get("feed_override_percent", 100.0)),
    )
    speeds = bell.boundary_speeds(segments, corner_speed_scale=scales.corner_speed_scale)
    times = {}
    elapsed = 0.0
    for i, segment in enumerate(segments):
        v0, v1 = speeds[i:i + 2]
        model = bell.profile(segment, v0, v1)
        duration = sum(model[1:4])
        for n, start, end in segment.match_blocks or ():
            for fraction in locations[n]:
                index = (n, fraction)
                if index in times:
                    raise ValueError(f"Bell 경계 라벨 중복 {n}")
                x = start + fraction * (end - start)
                t = duration if x == segment.length else bell.time_at_position(x, model, v0, v1)[0] if x else 0.0
                times[index] = elapsed + t
        elapsed += duration
    if any((n, fraction) not in times for n, fractions in locations.items() for fraction in fractions):
        raise ValueError("기존 Bell 설정으로 계산할 수 없는 경계 라벨이 있습니다.")
    return times


def main():
    """경계별 좌표 결과 4행과 구간별 시간 결과 2행을 CSV로 저장한다."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--bell-run", type=Path, help="bell/test 기본 경로를 대신할 기존 Bell run 폴더")
    parser.add_argument("--telemetry", type=Path, help="machining_telemetry.csv 직접 지정")
    parser.add_argument("--machine-id", default="Dino_Max#3")
    parser.add_argument("--output-dir", type=Path)
    frames = parser.add_mutually_exclusive_group()
    frames.add_argument("--same-frame", action="store_true", help="실측과 NC 좌표계 일치를 확인한 경우")
    frames.add_argument("--telemetry-to-nc", type=Path, help="확인된 3행 4열 좌표 변환 JSON")
    parser.add_argument("--label-radius", type=int, default=50)
    parser.add_argument("--max-distance-mm", type=float, default=0.5)
    parser.add_argument("--ambiguity-mm", type=float, default=0.05)
    parser.add_argument("--endpoint-mm", type=float, default=0.05)
    args = parser.parse_args()
    if args.label_radius < 0 or any(not math.isfinite(v) or v <= 0 for v in (
        args.max_distance_mm, args.ambiguity_mm, args.endpoint_mm,
    )):
        parser.error("라벨 반경은 0 이상, 거리 옵션은 유한한 양수여야 합니다.")

    matrix = None
    if args.telemetry_to_nc:
        matrix = json.loads(args.telemetry_to_nc.read_text(encoding="utf-8-sig"))
        if (not isinstance(matrix, list) or len(matrix) != 3 or any(
            not isinstance(row, list) or len(row) != 4 or any(
                type(v) not in (float, int) or not math.isfinite(v) for v in row
            ) for row in matrix
        )):
            parser.error("좌표 변환 파일에는 유한한 실수로 구성된 3행 4열 배열이 필요합니다.")
    root = args.project_root
    test_root = root / "bell" / "test"
    run = args.bell_run or test_root / f"bell_corner_{JOB}" / "corner_1.25" / JOB / "run_001"
    windows_path = run / "telemetry" / "bell_runtime_windows.csv"
    if not windows_path.is_file():
        parser.error(f"기존 구간 결과가 없습니다: {windows_path}. 해당 run 폴더를 배치하거나 --bell-run으로 지정하세요.")
    telemetry = args.telemetry or resolve_log_dir(root / "data", JOB) / "machining_telemetry.csv"
    windows = load_windows(run)
    _, nc_path = bell.find_programs(root / "analysis" / JOB / "nc data")[key(PROGRAM)]
    nc = read_path(nc_path, args.label_radius) if matrix is not None or args.same_frame else {}
    epochs = {int(w[f"{side}_epoch"]) for w in windows.values() for side in ("start", "end")}
    samples = read_samples(telemetry, epochs, args.machine_id)
    summary, details, paired = [], [], {}
    locations = defaultdict(set)
    for start, end in WINDOWS:
        window = windows[start, end]
        identity = {"work_order": JOB, "program_id": PROGRAM, "cycle_no": window["cycle_no"],
                    "start_label": start, "end_label": end}
        edge_rows = []
        for side, n in (("start", start), ("end", end)):
            epoch = int(window[f"{side}_epoch"])
            edge = {**identity, "edge": side, "epoch": epoch, "machine_id": args.machine_id, "nominal_label": n,
                    "frame_mode": "affine_transform" if matrix is not None else
                    "same_frame_confirmed" if args.same_frame else "unverified",
                    **dict.fromkeys(("status", "epoch_xyz_candidates", "actual_x", "actual_y", "actual_z",
                                     "nc_x", "nc_y", "nc_z", "nc_frame_id", "nominal_endpoint_distance_mm",
                                     "nearest_distance_mm", "matched_label", "fraction", "position",
                                     "projected_x", "projected_y", "projected_z",
                                     "bell_boundary_shift_seconds"))}
            match_boundary(edge, samples.get(epoch, ()), nc, args, matrix)
            details.append(edge)
            edge_rows.append(edge)
        if all(edge["status"] == "matched" for edge in edge_rows):
            paired[start, end] = edge_rows
            for edge in edge_rows:
                locations[edge["nominal_label"]].add(1.0)
                locations[edge["matched_label"]].add(edge["fraction"])

    times = bell_positions(nc_path, run, locations) if locations else {}
    for i, (start, end) in enumerate(WINDOWS):
        window = windows[start, end]
        actual, before = (float(window[field]) for field in ("actual_run_seconds", "bell_seconds"))
        if not all(math.isfinite(v) and v > 0 for v in (actual, before)):
            raise ValueError(f"기존 비교 시간이 유효하지 않습니다. {start}–{end}")
        start_edge, end_edge = details[2*i:2*i+2]
        after = recomputed_before = None
        status = "boundary_unconfirmed"
        if (start, end) in paired:
            start_time, end_time = times[start, 1.0], times[end, 1.0]
            recomputed_before = end_time - start_time
            if not math.isclose(recomputed_before, before, abs_tol=1e-4, rel_tol=0):
                status = "baseline_not_reproduced"
            else:
                left, right = (times[edge["matched_label"], edge["fraction"]] for edge in paired[start, end])
                if right <= left:
                    status = "invalid_corrected_order"
                else:
                    start_edge["bell_boundary_shift_seconds"] = left - start_time
                    end_edge["bell_boundary_shift_seconds"] = right - end_time
                    after, status = right - left, "corrected"
        summary.append({
            **{k: start_edge[k] for k in ("work_order", "program_id", "cycle_no", "start_label", "end_label")},
            "status": status, "start_status": start_edge["status"], "end_status": end_edge["status"],
            "recorded_run_seconds": actual, "bell_before_seconds": before,
            "bell_recomputed_before_seconds": recomputed_before,
            "bell_after_seconds": after, "bell_change_seconds": after - before if after is not None else None,
            "error_before_seconds": before - actual, "error_after_seconds": after - actual if after is not None else None,
        })
    output = args.output_dir or test_root / "bell_a4_window_boundaries"
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "a4_boundary_xyz.csv", details)
    write_csv(output / "a4_boundary_comparison.csv", summary)


if __name__ == "__main__":
    main()
