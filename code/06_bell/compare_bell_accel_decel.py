"""Bell의 인접 가속·감속 구간을 함께 계획하고 동일 v06 실측에서 비교한다.

GPU 단일: python3 -B /home/aivill/toolpath/code/06_bell/compare_bell_accel_decel.py --work-order 26M4230D_F03
GPU 전체: python3 -B /home/aivill/toolpath/code/06_bell/compare_bell_accel_decel.py
결과: bell/test/bell_accel_decel_v06/<작업번호>/{program_comparison,wape_summary}.csv
"""

import argparse
from collections import defaultdict
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import estimate_bell_continuous_job as current
import estimate_bell_time as bell
from compare_bell_continuous_no_time_gate import WORK_ORDERS, reference_pairs


def current_groups(moves, speeds):
    """기존 연속 가감속과 같은 범위, 이동시간, 연결 경계 수를 차례로 반환한다."""
    first = 0
    while first < len(moves):
        direction = 0
        last = first + 1
        caps = []
        # shortcut: 기존 파일과 실험을 분리한 사본이다. 기존 후보 순회가 바뀌면 함께 갱신한다.
        while last < min(len(moves), first + current.MAX_SPAN) and speeds[last] > 0:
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

        candidate = current.spanning_ramp(moves[first:last], caps, speeds[first], speeds[last]) if caps else None
        if candidate is None:
            last = first + 1
        reference = current.segment_seconds(moves, speeds, first, last)
        if candidate is not None and candidate[0] < reference - bell.EPS:
            yield first, last, *candidate
        else:
            yield first, last, reference, 0
        first = last


def ramp_side(moves, low, *, reverse=False):
    """저속 끝에서 최고속도 지점까지의 거리, 상한, 가속도와 저크를 정리한다."""
    distances = []
    distance = 0.0
    for move in moves:
        distance += move.length
        distances.append(distance)
    limits = [min(move.limit, bell.corner_cap(following, move) if reverse else bell.corner_cap(move, following))
              for move, following in zip(moves, moves[1:])]
    return low, distance, tuple(zip(distances, limits)), min(m.a for m in moves), min(m.j for m in moves)


def side_placement(side, peak):
    """Bell 전환의 시작 위치, 최고속도 이동 여유와 연결 경계 수를 구한다."""
    low, length, boundaries, accel, jerk = side
    duration = bell.bell_time(low, peak, accel, jerk)
    ramp_length = (low + peak) * duration / 2
    if ramp_length > length:
        return None
    start = 0.0
    for distance, cap in boundaries:
        if cap < low:
            return None
        if cap < peak:
            start = max(start, distance - current.ramp_at_speed(low, peak, cap, duration))
    tail = length - start - ramp_length
    if tail < 0 or (start > 0 and low == 0):
        return None
    carried = sum(start + bell.EPS < x < start + ramp_length - bell.EPS for x, _ in boundaries)
    return duration, start, tail, carried


def side_profile(side, peak):
    """Bell 전환 배치에서 이동시간과 내부 연결 경계 수를 구한다."""
    placement = side_placement(side, peak)
    if placement is None:
        return None
    duration, start, tail, carried = placement
    low = side[0]
    seconds = duration + (start / low if start else 0.0) + (tail / peak if peak > 0 else math.inf)
    return seconds, carried


def peak_candidate(moves, speeds, first, pivot, last):
    """두 Bell 곡선이 만나는 경계에서 가능한 최고속도와 전체 이동시간을 계산한다."""
    entry, exit_speed = speeds[first], speeds[last]
    upper = bell.corner_cap(moves[pivot - 1], moves[pivot])
    if upper < max(entry, exit_speed) or upper <= 0:
        return None
    rising = ramp_side(moves[first:pivot], entry)
    falling = ramp_side(moves[pivot:last][::-1], exit_speed, reverse=True)
    # 역순에서도 정지 관계는 원래 경계에서만 판정한다.
    if any(move.stop_before for move in moves[first + 1:last]):
        return None

    def evaluate(peak):
        """같은 최고속도로 양쪽 Bell 전환을 배치한다."""
        up, down = side_profile(rising, peak), side_profile(falling, peak)
        if up is None or down is None:
            return None
        return up[0] + down[0], up[1] + down[1]

    # shortcut: 최고속도 위치는 기존 가속·감속 묶음이 만나는 경계로 한정한다.
    # NC 선분 내부의 최고속도 위치까지 탐색하는 방식은 별도로 검증한다.
    low = max(entry, exit_speed)
    if evaluate(low) is None:
        return None
    feasible = evaluate(upper)
    if feasible is None:
        for _ in range(18):
            peak = (low + upper) / 2
            if upper - low <= bell.SPEED_ABS_TOL_MM_S:
                break
            if evaluate(peak) is None:
                upper = peak
            else:
                low = peak
        feasible = evaluate(low)
    original_peak = evaluate(speeds[pivot])
    candidates = [value for value in (feasible, original_peak)
                  if value is not None and value[1] > 0 and math.isfinite(value[0])]
    return min(candidates, default=None)


def motion_time(moves, *, refine_peak=None):
    """기존 예측보다 짧은 가속·감속 연결만 적용하고 시간과 경계 수를 합산한다."""
    speeds = bell.boundary_speeds(moves)
    groups = iter(current_groups(moves, speeds))
    left = next(groups, None)
    right = next(groups, None)
    elapsed = 0.0
    carried_total = 0
    while left is not None:
        first, pivot, seconds, carried = left
        if right is not None:
            _, last, next_seconds, next_carried = right
            if (last - first <= current.MAX_SPAN
                    and speeds[pivot] > max(speeds[first], speeds[last])):
                candidate = peak_candidate(moves, speeds, first, pivot, last)
                if candidate is not None and candidate[0] < seconds + next_seconds - bell.EPS:
                    if refine_peak is not None:
                        candidate = refine_peak(moves, speeds, first, pivot, last, candidate)
                    elapsed += candidate[0]
                    carried_total += candidate[1]
                    left = next(groups, None)
                    right = next(groups, None)
                    continue
        elapsed += seconds
        carried_total += carried
        left = right
        right = next(groups, None)
    return elapsed, carried_total


def compare_job(root, work_order, reference_root, *, predict_motion=motion_time):
    """기존 Bell 기준의 동일 프로그램과 v06 실측으로 두 결과를 비교한다."""
    run = root / f"bell/test/bell_corner_supplier_v06/corner_1.0/{work_order}/run_001/estimate"
    analysis = root / "analysis"
    baseline = current.read_baseline(run)
    programs = bell.find_programs(analysis / work_order / "nc data")
    targets = bell.read_targets(analysis / "targets" / f"reviewed_program_target_{work_order}.csv", work_order)
    expected = {key for key, row in baseline.items() if row["status"] == "matched"}
    if not expected or expected - (programs.keys() & targets.keys()):
        raise ValueError(f"{work_order}: 기존 Bell 기준 프로그램의 NC 또는 v06 실측이 없습니다.")

    path = reference_root / f"bell_continuous_{work_order}_v06/program_comparison.csv"
    references = reference_pairs(path, work_order, programs, targets, baseline, expected)
    results = []
    for index, key in enumerate(sorted(expected), 1):
        name, blocks = programs[key]
        actual = targets[key][1]
        reference = references[key]
        previous = bell.number(reference["continuous_total_minutes"])
        dwell = bell.number(baseline[key]["event_minutes"])
        baseline_total = bell.number(baseline[key]["estimated_total_minutes"])
        comparisons = (
            (reference["v06_actual_minutes"], actual),
            (baseline[key]["actual_run_minutes"], actual),
            (reference["shared_dwell_minutes"], dwell),
            (reference["bell_total_minutes"], baseline_total),
        )
        if (actual <= 0 or previous is None or previous < 0 or dwell is None or dwell < 0
                or baseline_total is None or baseline_total < 0
                or any((saved := bell.number(raw)) is None or value is None
                       or not math.isclose(saved, value, rel_tol=0, abs_tol=1e-6)
                       for raw, value in comparisons)):
            raise ValueError(f"{work_order}: v06 실측, 드웰 또는 Bell 1.0 기준이 다릅니다. {name}")

        print(f"[{work_order}] 가속·감속 연결 {index}/{len(expected)} {name}", flush=True)
        stem = blocks.name.removesuffix(bell.BLOCK_SUFFIX)
        events, _, _ = bell.read_events(blocks.with_name(stem + "_nc_events.csv"))
        parsed_name, moves, _, _ = bell.read_segments(blocks, events, 0.0, keep_blocks=False)
        if parsed_name.casefold() != stem.casefold():
            raise ValueError(f"파싱 파일명과 내부 프로그램명이 다릅니다. {blocks}")
        seconds, carried = predict_motion(moves)
        if not math.isfinite(seconds) or seconds <= 0:
            raise ValueError(f"{work_order}: 이동시간이 유효하지 않습니다. {name}")
        predicted = seconds / 60 + dwell
        results.append({
            "work_order": work_order, "program_id": name, "process_folder": name.rpartition("/")[0],
            "v06_actual_minutes": actual, "shared_dwell_minutes": dwell,
            "current_total_minutes": previous, "accel_decel_total_minutes": predicted,
            "current_error_minutes": previous - actual, "accel_decel_error_minutes": predicted - actual,
            "current_carried_boundaries": int(reference["carried_acceleration_boundaries"]),
            "accel_decel_carried_boundaries": carried,
        })
    return results


def summarize(scope, work_order, process, rows):
    """같은 표본의 WAPE, 합산 오차율, 연결 경계 수를 집계한다."""
    actual = math.fsum(row["v06_actual_minutes"] for row in rows)
    summary = {
        "scope": scope, "work_order": work_order, "process_folder": process,
        "compared_programs": len(rows), "v06_actual_minutes": actual,
    }
    for model in ("current", "accel_decel"):
        errors = [r[f"{model}_error_minutes"] for r in rows]
        summary[f"{model}_total_minutes"] = math.fsum(r[f"{model}_total_minutes"] for r in rows)
        summary[f"{model}_signed_error_pct"] = 100 * math.fsum(errors) / actual
        summary[f"{model}_wape_pct"] = 100 * math.fsum(map(abs, errors)) / actual
        summary[f"{model}_carried_boundaries"] = sum(r[f"{model}_carried_boundaries"] for r in rows)
    summary["accel_decel_minus_current_wape_pp"] = summary["accel_decel_wape_pct"] - summary["current_wape_pct"]
    return summary


def self_check():
    """합성 직선에서 양쪽 가감속 연결과 정지 경계 차단을 확인한다."""
    moves = [bell.Segment((1, 0, 0), 50, 1200, 15000, False, "W", 0.01, False, 0.4)
             for _ in range(4)]
    speeds = [0.0, 8.0, 10.0, 8.0, 0.0]
    candidate = peak_candidate(moves, speeds, 0, 2, 4)
    assert candidate is not None and candidate[1] == 2
    moves[2].stop_before = True
    assert peak_candidate(moves, speeds, 0, 2, 4) is None


def main():
    """작업번호별 결과를 방식 폴더 아래에 저장한다."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=current.ROOT)
    parser.add_argument("--work-order", nargs="+", choices=WORK_ORDERS, default=WORK_ORDERS)
    parser.add_argument("--continuous-root", type=Path)
    parser.add_argument("--output-dir", type=Path, help="작업번호별 하위 폴더를 만들 상위 경로")
    parser.add_argument("--self-check", action="store_true")
    args = parser.parse_args()
    if args.self_check:
        self_check()
        return
    if len(set(args.work_order)) != len(args.work_order):
        parser.error("같은 작업번호를 중복 지정할 수 없습니다.")

    test_root = args.project_root / "bell/test"
    output_root = args.output_dir or test_root / "bell_accel_decel_v06"
    reference_root = args.continuous_root or test_root
    for work_order in args.work_order:
        if (output_root / work_order).exists():
            parser.error(f"작업번호 결과 폴더가 이미 있습니다. {output_root / work_order}")

    for work_order in args.work_order:
        rows = compare_job(args.project_root, work_order, reference_root)
        summaries = [summarize("work_order", work_order, "", rows)]
        groups = defaultdict(list)
        for row in rows:
            groups[row["process_folder"]].append(row)
        summaries.extend(summarize("process", work_order, process, group)
                         for process, group in sorted(groups.items()))
        output_root.mkdir(parents=True, exist_ok=True)
        output = output_root / work_order
        with TemporaryDirectory(dir=output_root) as temp:
            stage = Path(temp) / "result"
            stage.mkdir()
            bell.write_rows(stage / "program_comparison.csv", rows, tuple(rows[0]))
            bell.write_rows(stage / "wape_summary.csv", summaries, tuple(summaries[0]))
            output.mkdir()
            try:
                (stage / "program_comparison.csv").replace(output / "program_comparison.csv")
                (stage / "wape_summary.csv").replace(output / "wape_summary.csv")
            except OSError:
                (output / "program_comparison.csv").unlink(missing_ok=True)
                output.rmdir()
                raise
        print(output, flush=True)


if __name__ == "__main__":
    main()
