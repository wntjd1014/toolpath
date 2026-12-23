"""같은 방향의 직선 경계로 Bell 연속 가감속을 제한해 v06 실측과 비교한다.

단일 작업번호: python3 -B code/06_bell/compare_bell_continuous_same_direction.py --work-order 26M4230D_F03
전체 5개 작업번호: python3 -B code/06_bell/compare_bell_continuous_same_direction.py
저장된 기존 연속 가감속 결과는 재사용하고, 없는 작업번호의 기준 결과는 기존 방식으로 계산한다.
"""

import argparse
from collections import defaultdict
import math
from pathlib import Path

import estimate_bell_continuous_job as current
import estimate_bell_time as bell
from compare_bell_continuous_no_time_gate import WORK_ORDERS, reference_pairs


def same_direction(left, right):
    """기존 NC 구간 병합과 같은 허용오차로 진행 방향을 비교한다."""
    return math.dist(left.direction, right.direction) <= 1e-8


def motion_time(moves):
    """같은 방향 경계만 연결 후보에 넣고 기존 시간 단축 조건을 적용한다."""
    speeds = bell.boundary_speeds(moves)
    first = carried_total = 0
    elapsed = 0.0
    while first < len(moves):
        direction = 0
        last = first + 1
        caps = []
        # shortcut: 기존 파일과 실험을 분리하기 위해 후보 순회를 유지한다. 원본 규칙이 바뀌면 함께 갱신한다.
        while last < min(len(moves), first + current.MAX_SPAN) and speeds[last] > 0:
            left, right = moves[last - 1], moves[last]
            if not same_direction(left, right):
                break
            change = speeds[last] - speeds[last - 1]
            next_change = speeds[last + 1] - speeds[last]
            direction = direction or change or next_change
            if direction * next_change < 0:
                break
            cap = bell.corner_cap(left, right)
            if cap <= 0:
                break
            caps.append(cap)
            last += 1
        if caps:
            candidate = current.spanning_ramp(moves[first:last], caps, speeds[first], speeds[last])
            if candidate is not None:
                seconds, carried = candidate
                reference = current.segment_seconds(moves, speeds, first, last)
                if seconds < reference - bell.EPS:
                    elapsed += seconds
                    carried_total += carried
                else:
                    elapsed += reference
                first = last
                continue
        elapsed += current.segment_seconds(moves, speeds, first, first + 1)
        first += 1
    return elapsed, carried_total


def compare_job(root, work_order, reference_root):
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

        print(f"[{work_order}] 같은 방향 연결 {index}/{len(expected)} {name}", flush=True)
        stem = blocks.name.removesuffix(bell.BLOCK_SUFFIX)
        events, _, _ = bell.read_events(blocks.with_name(stem + "_nc_events.csv"))
        parsed_name, moves, _, _ = bell.read_segments(blocks, events, 0.0, keep_blocks=False)
        if parsed_name.casefold() != stem.casefold():
            raise ValueError(f"파싱 파일명과 내부 프로그램명이 다릅니다. {blocks}")
        seconds, carried = motion_time(moves)
        if not math.isfinite(seconds) or seconds <= 0:
            raise ValueError(f"{work_order}: 이동시간이 유효하지 않습니다. {name}")
        predicted = seconds / 60 + dwell
        results.append({
            "work_order": work_order, "program_id": name, "process_folder": name.rpartition("/")[0],
            "v06_actual_minutes": actual, "shared_dwell_minutes": dwell,
            "current_total_minutes": previous, "same_direction_total_minutes": predicted,
            "current_error_minutes": previous - actual, "same_direction_error_minutes": predicted - actual,
            "current_carried_boundaries": int(reference["carried_acceleration_boundaries"]),
            "same_direction_carried_boundaries": carried,
        })
    return results


def summarize(scope, work_order, process, rows):
    """같은 표본의 WAPE, 합산 오차율, 연결 경계 수를 집계한다."""
    actual = math.fsum(row["v06_actual_minutes"] for row in rows)
    summary = {
        "scope": scope, "work_order": work_order, "process_folder": process,
        "compared_programs": len(rows), "v06_actual_minutes": actual,
    }
    for model in ("current", "same_direction"):
        errors = [r[f"{model}_error_minutes"] for r in rows]
        summary[f"{model}_total_minutes"] = math.fsum(r[f"{model}_total_minutes"] for r in rows)
        summary[f"{model}_signed_error_pct"] = 100 * math.fsum(errors) / actual
        summary[f"{model}_wape_pct"] = 100 * math.fsum(map(abs, errors)) / actual
        summary[f"{model}_carried_boundaries"] = sum(r[f"{model}_carried_boundaries"] for r in rows)
    summary["same_direction_minus_current_wape_pp"] = summary["same_direction_wape_pct"] - summary["current_wape_pct"]
    return summary


def self_check():
    """같은 방향에서 기존 결과를 보존하고 방향이 다른 경계는 연결하지 않는지 확인한다."""
    moves = [bell.Segment((1, 0, 0), speed, 1200, 15000, False, "W", 0.01, False, 0.24)
             for speed in (8, 10, 12)]
    assert motion_time(moves) == current.continuous_time(moves)
    corner = [moves[0], bell.Segment((0, 1, 0), 10, 1200, 15000, False, "W", 0.01, False, 0.24)]
    assert bell.corner_cap(*corner) > 0 and not same_direction(*corner)
    assert motion_time(corner)[1] == 0


def main():
    """단일 또는 여러 작업번호의 프로그램 상세와 통합 요약을 저장한다."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=current.ROOT)
    parser.add_argument("--work-order", nargs="+", choices=WORK_ORDERS, default=WORK_ORDERS)
    parser.add_argument("--continuous-root", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--self-check", action="store_true")
    args = parser.parse_args()
    if args.self_check:
        self_check()
        return
    if len(set(args.work_order)) != len(args.work_order):
        parser.error("같은 작업번호를 중복 지정할 수 없습니다.")

    root = args.project_root
    tests = root / "bell/test"
    reference_root = args.continuous_root or tests
    suffix = f"_{args.work_order[0]}" if len(args.work_order) == 1 else ""
    output = args.output_dir or tests / f"bell_continuous_same_direction{suffix}_v06"
    if output.exists():
        parser.error(f"출력 폴더가 이미 있습니다. {output}")

    details, summaries = [], []
    for work_order in args.work_order:
        rows = compare_job(root, work_order, reference_root)
        details.extend(rows)
        summaries.append(summarize("work_order", work_order, "", rows))
        groups = defaultdict(list)
        for row in rows:
            groups[row["process_folder"]].append(row)
        summaries.extend(summarize("process", work_order, process, group)
                         for process, group in sorted(groups.items()))
    summaries.insert(0, summarize("overall", "", "", details))
    output.mkdir(parents=True, exist_ok=False)
    bell.write_rows(output / "program_comparison.csv", details, tuple(details[0]))
    bell.write_rows(output / "wape_summary.csv", summaries, tuple(summaries[0]))
    print(output, flush=True)


if __name__ == "__main__":
    main()
