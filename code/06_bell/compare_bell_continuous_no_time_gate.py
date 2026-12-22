"""연속 가감속의 예상 이동시간 단축 조건만 제거하고 같은 v06 표본에서 비교한다.

GPU 서버에서 전체 5개 작업번호 실행:
    python3 -B /home/aivill/toolpath/code/06_bell/compare_bell_continuous_no_time_gate.py

현재 연속 가감속 CSV가 있으면 읽고, 없으면 기존 코드로 기준 예측을 계산한다.
결과는 bell/test/bell_continuous_no_time_gate_v06 아래에 통합 CSV 두 개로 저장한다.
"""

import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path

import estimate_bell_continuous_job as current
import estimate_bell_time as bell


WORK_ORDERS = ("26M2270D_F03", "26M3210D_F03", "26M3710Z_F03", "26M4230D_F03", "26M4800D_F03")


def motion_time(moves):
    """기존 후보 탐색을 유지하고 제약을 만족해 경계를 넘는 곡선을 적용한다."""
    speeds = bell.boundary_speeds(moves)
    first = carried_total = 0
    elapsed = 0.0
    while first < len(moves):
        direction = 0
        last = first + 1
        caps = []
        # shortcut: 원본을 수정하지 않도록 후보 순회를 복제했다. 원본 기준이 바뀌면 함께 갱신한다.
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
        if caps:
            candidate = current.spanning_ramp(moves[first:last], caps, speeds[first], speeds[last])
            if candidate is not None:
                seconds, carried = candidate
                elapsed += seconds
                carried_total += carried
                first = last
                continue
        elapsed += current.segment_seconds(moves, speeds, first, first + 1)
        first += 1
    return elapsed, carried_total


def reference_pairs(path, work_order, programs, targets, baseline, expected):
    """저장된 현재 방식 결과를 읽거나 원래 코드로 기준 예측을 계산한다."""
    if path.exists():
        print(f"[{work_order}] 현재 연속 가감속 결과 사용 | {path}", flush=True)
        with path.open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            required = {"program_id", "status", "v06_actual_minutes", "continuous_total_minutes",
                        "bell_total_minutes", "shared_dwell_minutes", "carried_acceleration_boundaries"}
            if missing := required - set(reader.fieldnames or ()):
                raise ValueError(f"{path}: 기준 결과 필수 열 누락 {sorted(missing)}")
            rows = list(reader)
    else:
        print(f"[{work_order}] 저장된 기준 결과가 없어 현재 연속 가감속 계산", flush=True)
        rows, _ = current.compare(
            work_order, {key: programs[key] for key in expected},
            {key: targets[key] for key in expected}, baseline,
        )

    pairs = {}
    for row in rows:
        if row["status"] != "matched":
            continue
        key = bell.normalize_id(row["program_id"])
        if key in pairs:
            raise ValueError(f"{work_order}: 현재 연속 가감속 기준에서 중복 프로그램 {key}")
        pairs[key] = row
    if pairs.keys() != expected:
        missing = sorted(expected - pairs.keys())
        extra = sorted(pairs.keys() - expected)
        raise ValueError(f"{work_order}: 기준 표본 불일치 | 누락 {missing} | 추가 {extra}")
    return pairs


def compare_job(root, work_order, reference_root):
    """동일한 NC·드웰과 v06 실측을 사용해 두 방식을 프로그램별로 비교한다."""
    run = root / f"bell/test/bell_corner_supplier_v06/corner_1.0/{work_order}/run_001/estimate"
    baseline = current.read_baseline(run)
    programs = bell.find_programs(root / f"analysis/{work_order}/nc data")
    targets = bell.read_targets(root / f"analysis/targets/reviewed_program_target_{work_order}.csv", work_order)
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
        expected_values = (
            (reference["v06_actual_minutes"], actual),
            (baseline[key]["actual_run_minutes"], actual),
            (reference["shared_dwell_minutes"], dwell),
            (reference["bell_total_minutes"], bell.number(baseline[key]["estimated_total_minutes"])),
        )
        if (actual <= 0 or previous is None or previous < 0 or dwell is None or dwell < 0
                or any(value is None or (saved := bell.number(raw)) is None
                       or not math.isclose(saved, value, rel_tol=0, abs_tol=1e-6)
                       for raw, value in expected_values)):
            raise ValueError(f"{work_order}: v06 실측, 드웰 또는 Bell 1.0 기준이 다릅니다. {name}")

        print(f"[{work_order}] 조건 제거 {index}/{len(expected)} {name}", flush=True)
        stem = blocks.name.removesuffix(bell.BLOCK_SUFFIX)
        events, _, _ = bell.read_events(blocks.with_name(stem + "_nc_events.csv"))
        parsed_name, moves, _, _ = bell.read_segments(blocks, events, 0.0, keep_blocks=False)
        if parsed_name.casefold() != stem.casefold():
            raise ValueError(f"파싱 파일명과 내부 프로그램명이 다릅니다. {blocks}")
        seconds, carried = motion_time(moves)
        if not math.isfinite(seconds) or seconds <= 0:
            raise ValueError(f"{work_order}: 유효하지 않은 이동시간 {name}")
        predicted = seconds / 60 + dwell
        results.append({
            "work_order": work_order, "program_id": name, "process_folder": name.rpartition("/")[0],
            "v06_actual_minutes": actual, "shared_dwell_minutes": dwell,
            "current_total_minutes": previous, "no_time_gate_total_minutes": predicted,
            "current_error_minutes": previous - actual, "no_time_gate_error_minutes": predicted - actual,
            "current_carried_boundaries": int(reference["carried_acceleration_boundaries"]),
            "no_time_gate_carried_boundaries": carried,
        })
    return results


def summarize(scope, work_order, process, rows):
    """같은 프로그램 표본으로 가중 절대 백분율 오차와 합산 오차율을 계산한다."""
    actual = math.fsum(row["v06_actual_minutes"] for row in rows)
    summary = {"scope": scope, "work_order": work_order, "process_folder": process,
               "compared_programs": len(rows), "v06_actual_minutes": actual}
    for model in ("current", "no_time_gate"):
        errors = [r[f"{model}_error_minutes"] for r in rows]
        summary[f"{model}_total_minutes"] = math.fsum(r[f"{model}_total_minutes"] for r in rows)
        summary[f"{model}_signed_error_pct"] = 100 * math.fsum(errors) / actual
        summary[f"{model}_wape_pct"] = 100 * math.fsum(map(abs, errors)) / actual
        summary[f"{model}_carried_boundaries"] = sum(r[f"{model}_carried_boundaries"] for r in rows)
    summary["no_time_gate_minus_current_wape_pp"] = summary["no_time_gate_wape_pct"] - summary["current_wape_pct"]
    return summary


def self_check():
    """합성 이동에서 조건 제거의 효과와 정지 경계 보존을 확인한다."""
    moves = [bell.Segment((1, 0, 0), 10, 1200, 15000, False, "W", 0.01, False, 0.24)
             for _ in range(3)]
    moves[-1].stop_before = True
    assert motion_time(moves) == current.continuous_time(moves)


def main():
    """선택 작업번호를 비교하고 프로그램 상세와 통합 요약을 저장한다."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=current.ROOT)
    parser.add_argument("--work-order", nargs="+", choices=WORK_ORDERS, default=WORK_ORDERS)
    parser.add_argument("--continuous-root", type=Path, help="기존 bell_continuous_<작업번호>_v06 폴더들의 상위 경로")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--self-check", action="store_true")
    args = parser.parse_args()
    if args.self_check:
        self_check()
        return
    if len(set(args.work_order)) != len(args.work_order):
        parser.error("같은 작업번호를 중복 지정할 수 없습니다.")
    root = args.project_root
    reference_root = args.continuous_root or root / "bell/test"
    output = args.output_dir or root / "bell/test/bell_continuous_no_time_gate_v06"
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
