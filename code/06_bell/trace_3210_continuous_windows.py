"""S6.H와 S8.H의 지정 구간에서 Bell 연속 가감속을 추적한다.

실행: python -B code/06_bell/trace_3210_continuous_windows.py
출력: bell/test/bell_3210_continuous_windows_v06/
저장된 v06 구간 실측과 Bell 기준값을 읽고, 전체 경로의 전후방 속도 제약은
두 프로그램에서 다시 계산한다. 구간을 잘라 시작·종료 속도를 새로 지정하지 않는다.
시간은 누적 XYZ 이동시간 기준이다. 연결 경계는 모델이 채택한 위치다.
"""

import argparse
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import estimate_bell_continuous_job as continuous
import estimate_bell_time as bell
from compare_bell_telemetry import rows


JOB = "26M3210D_F03"
WINDOWS = {"S6": (1, 104590, 106790), "S8": (2, 125663, 127796)}
BOUNDARY_FIELDS = (
    "program_id", "cycle_no", "left_nc_label", "right_nc_label", "left_file_line",
    "right_file_line", "calculation_boundary_index", "ramp_direction",
    "bell_elapsed_seconds", "continuous_elapsed_seconds",
)


def ramp_trace(moves, caps, v0, v1):
    """채택된 가감속의 위치별 통과시간과 램프 내부 경계를 구한다."""
    reverse = v0 > v1
    oriented = moves[::-1] if reverse else moves
    caps = caps[::-1] if reverse else caps
    low, high = sorted((v0, v1))
    duration = bell.bell_time(low, high, min(m.a for m in moves), min(m.j for m in moves))
    ramp_length = (low + high) * duration / 2
    length = math.fsum(m.length for m in moves)
    start = position = 0.0
    boundaries = []
    for move, cap in zip(oriented, caps):
        position += move.length
        boundaries.append(position)
        if min(move.limit, cap) < high:
            start = max(start, position - continuous.ramp_at_speed(low, high, min(move.limit, cap), duration))
    before = start / low if start else 0.0
    seconds = before + duration + (length - start - ramp_length) / high

    def elapsed(position_from_entry):
        """실제 진행 방향의 위치를 가감속 곡선의 시각으로 변환한다."""
        x = length - position_from_entry if reverse else position_from_entry
        if x <= start:
            t = x / low if start else 0.0
        elif x >= start + ramp_length:
            t = before + duration + (x - start - ramp_length) / high
        else:
            t = before + bell.bell_position_speed(x - start, low, high, duration)[0]
        return seconds - t if reverse else t

    carried = [
        (len(moves) - i if reverse else i, seconds - t if reverse else t)
        for i, x in enumerate(boundaries, 1)
        if start + bell.EPS < x < start + ramp_length - bell.EPS
        for t in [before + bell.bell_position_speed(x - start, low, high, duration)[0]]
    ]
    return seconds, elapsed, sorted(carried)


def trace(moves, endpoints, program, cycle, lower, upper):
    """기존 채택 절차로 경계별 시간과 지정 구간 안의 연결을 수집한다."""
    speeds = bell.boundary_speeds(moves)
    before = after = 0.0
    total_carried = 0
    times, connected = {}, []
    first = 0
    while first < len(moves):
        last = first + 1
        direction = 0
        caps = []
        while last < min(len(moves), first + continuous.MAX_SPAN) and speeds[last] > 0:
            change = speeds[last] - speeds[last - 1]
            next_change = speeds[last + 1] - speeds[last]
            direction = direction or change or next_change
            if direction * next_change < 0:
                break
            cap = bell.corner_cap(moves[last - 1], moves[last])
            if cap <= 0:
                break
            caps.append(cap)
            last += 1

        candidate = continuous.spanning_ramp(moves[first:last], caps, speeds[first], speeds[last]) if caps else None
        if candidate is None:
            last = first + 1
        models = [bell.profile(moves[i], speeds[i], speeds[i + 1]) for i in range(first, last)]
        durations = [sum(model[1:4]) for model in models]
        reference = math.fsum(durations)
        accepted = candidate is not None and candidate[0] < reference - bell.EPS
        local_endpoints = [i for i in range(first, last) if i in endpoints]

        if accepted:
            seconds, carried = candidate
            total_carried += carried
            leftmost = bell.telemetry_label(moves[first].blocks[0][1])
            rightmost = bell.telemetry_label(moves[last - 1].blocks[-1][1])
            overlaps = leftmost is not None and rightmost is not None and leftmost <= upper and rightmost > lower
            if overlaps or local_endpoints:
                ramp_seconds, elapsed, ramp_boundaries = ramp_trace(moves[first:last], caps, speeds[first], speeds[last])
                if len(ramp_boundaries) != carried or not math.isclose(ramp_seconds, seconds, abs_tol=1e-8):
                    raise ValueError(f"{program}: 연결 경계 추적이 기존 Bell 결과와 다릅니다.")
                for offset, t in ramp_boundaries:
                    left = moves[first + offset - 1].blocks[-1]
                    right = moves[first + offset].blocks[0]
                    label = bell.telemetry_label(left[1])
                    if label is not None and lower < label < upper:
                        connected.append(dict(zip(BOUNDARY_FIELDS, (
                            program, cycle, label, right[1], left[0], right[0], first + offset,
                            "acceleration" if speeds[first] < speeds[last] else "deceleration",
                            before + math.fsum(durations[:offset]), after + t,
                        ))))
        else:
            seconds = reference

        for i in local_endpoints:
            prior = i - first
            for label, position in endpoints[i]:
                local = (durations[prior] if position == moves[i].length else
                         bell.time_at_position(position, models[prior], speeds[i], speeds[i + 1])[0])
                base_local = math.fsum(durations[:prior]) + local
                new_local = elapsed(math.fsum(m.length for m in moves[first:i]) + position) if accepted else base_local
                times[label] = (before + base_local, after + new_local)
        before += reference
        after += seconds
        first = last
    return times, connected, after, total_carried


def compare_program(project, run, saved, name, spec):
    """기존 실측 구간과 저장된 예측을 기준으로 두 방식의 이동시간을 대조한다."""
    cycle, lower, upper = spec
    program = f"3축 정삭/{name}.H"
    fields = ("program_id", "cycle_no", "start_label", "end_label", "status", "actual_run_seconds")
    matched = [r for r in rows(run / "telemetry/bell_runtime_windows.csv", *fields)
               if r["status"] == "matched" and bell.normalize_id(r["program_id"]) == bell.normalize_id(program)
               and (r["cycle_no"], r["start_label"], r["end_label"]) == tuple(map(str, spec))]
    if len(matched) != 1:
        raise ValueError(f"{program}: 지정한 회차와 NC 범위의 실측 구간이 유일하지 않습니다.")
    actual = float(matched[0]["actual_run_seconds"])
    if not math.isfinite(actual) or actual <= 0:
        raise ValueError(f"{program}: 실측 가동시간이 유효하지 않습니다.")
    base = {int(r["nc_label"]): float(r["cumulative_seconds"])
            for r in rows(run / "estimate" / "match_blocks" / f"{program}_bell_blocks.csv",
                          "nc_label", "cumulative_seconds") if r["nc_label"] in {str(lower), str(upper)}}
    root = project / "analysis" / JOB / "nc data" / "3축 정삭" / name
    events, _, _ = bell.read_events(root / f"{name}.H_nc_events.csv")
    parsed, moves, _, _ = bell.read_segments(root / f"{name}.H_nc_blocks.csv", events, 0.0, keep_blocks=True)
    if parsed.casefold() != f"{name}.H".casefold():
        raise ValueError(f"{program}: 파싱 프로그램명이 일치하지 않습니다.")
    endpoints = {}
    found = set()
    for i, move in enumerate(moves):
        position = 0.0
        for _, label, distance in move.blocks:
            position += distance
            key = bell.telemetry_label(label)
            if key in (lower, upper):
                if key in found:
                    raise ValueError(f"{program}: NC 경계 {key}가 중복됩니다.")
                endpoints.setdefault(i, []).append((key, position))
                found.add(key)
    if found != {lower, upper} or set(base) != found:
        raise ValueError(f"{program}: 시작·종료 NC 경계를 확인할 수 없습니다.")
    times, boundaries, total, carried = trace(moves, endpoints, program, cycle, lower, upper)
    reference = saved[bell.normalize_id(program)]
    if (reference["status"] != "matched" or len(moves) != int(reference["planned_segments"])
            or carried != int(reference["carried_acceleration_boundaries"])
            or not math.isclose(total, 60 * float(reference["continuous_xyz_minutes"]), rel_tol=0, abs_tol=0.0001)
            or any(not math.isclose(times[k][0], base[k], rel_tol=0, abs_tol=0.0001) for k in found)):
        raise ValueError(f"{program}: 추적 결과가 저장된 기준 실행과 일치하지 않습니다.")
    start, end = times[lower][1], times[upper][1]
    old, new = base[upper] - base[lower], end - start
    return {
        "program_id": program, "cycle_no": cycle, "start_nc_label": lower, "end_nc_label": upper,
        "actual_run_seconds": actual, "bell_start_elapsed_seconds": base[lower],
        "bell_end_elapsed_seconds": base[upper], "continuous_start_elapsed_seconds": start,
        "continuous_end_elapsed_seconds": end, "bell_window_seconds": old, "continuous_window_seconds": new,
        "bell_error_seconds": old - actual, "continuous_error_seconds": new - actual,
        "bell_error_pct": 100 * (old - actual) / actual, "continuous_error_pct": 100 * (new - actual) / actual,
        "predicted_time_reduction_seconds": old - new, "carried_boundaries_inside_window": len(boundaries),
    }, boundaries


def self_check():
    """정방향·역방향 램프의 연결 위치와 누적시간이 대칭인지 확인한다."""
    ramp_distance = 15 * bell.bell_time(10, 20, 1200, 15000)
    move = bell.Segment((1, 0, 0), 20, 1200, 15000, False, "W2", 0.01, False, ramp_distance * 0.6)
    for v0, v1 in ((10, 20), (20, 10)):
        expected, count = continuous.spanning_ramp([move, move], [20], v0, v1)
        seconds, elapsed, boundaries = ramp_trace([move, move], [20], v0, v1)
        assert len(boundaries) == count == 1 and boundaries[0][0] == 1
        assert math.isclose(seconds, expected) and math.isclose(elapsed(move.length), boundaries[0][1])


def main():
    """두 프로그램의 구간 비교표와 모델 연결 경계 CSV를 저장한다."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=continuous.ROOT)
    parser.add_argument("--bell-run", type=Path)
    parser.add_argument("--continuous-results", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--self-check", action="store_true")
    args = parser.parse_args()
    if args.self_check:
        self_check()
        return
    tests = args.project_root / "bell/test"
    run = args.bell_run or tests / "bell_corner_supplier_v06/corner_1.0" / JOB / "run_001"
    existing = args.continuous_results or tests / "bell_continuous" / f"bell_continuous_{JOB}_v06"
    output = args.output_dir or tests / "bell_3210_continuous_windows_v06"
    if output.exists():
        parser.error(f"출력 폴더가 이미 있습니다. {output}")
    continuous.read_baseline(run / "estimate")
    saved = {bell.normalize_id(r["program_id"]): r for r in rows(existing / "program_comparison.csv",
             "program_id", "status", "planned_segments", "continuous_xyz_minutes", "carried_acceleration_boundaries")}
    comparisons, boundaries = [], []
    for name, spec in WINDOWS.items():
        print(f"[{JOB}] {name}.H 추적", flush=True)
        comparison, connected = compare_program(args.project_root, run, saved, name, spec)
        comparisons.append(comparison)
        boundaries.extend(connected)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        stage = Path(temp) / "result"
        stage.mkdir()
        bell.write_rows(stage / "window_comparison.csv", comparisons, tuple(comparisons[0]))
        bell.write_rows(stage / "connected_boundaries.csv", boundaries, BOUNDARY_FIELDS)
        stage.rename(output)
    print(output)


if __name__ == "__main__":
    main()
