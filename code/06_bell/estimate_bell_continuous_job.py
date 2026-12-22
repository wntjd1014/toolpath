"""Bell 가감속 곡선을 인접 계산 구간에 이어 적용하고 지정한 작업번호 전체를 비교한다.

GPU: python3 -B /home/aivill/toolpath/code/06_bell/estimate_bell_continuous_job.py --work-order 26M3210D_F03
기본 경로는 프로젝트의 analysis와 bell/test를 사용한다.
공급사 가속도·저크, 기존 코너 상한, NC 공차와 정지 경계를 그대로 적용한다.
여러 구간에 걸치는 단일 이송 가감속을 허용하며, 검토된 드웰은 기존 표에서 읽는다.
가속도·저크 제약은 기존 Bell과 같은 경로 접선 방향 모델로 평가한다.
"""

import argparse
import csv
import json
import math
import re
from collections import defaultdict
from pathlib import Path

import estimate_bell_time as bell


DEFAULT_WORK_ORDER = "26M4230D_F03"
ROOT = Path(__file__).resolve().parents[2]
MAX_SPAN = 8
DETAIL_FIELDS = (
    "program_id", "process_folder", "status", "v06_actual_minutes", "bell_total_minutes",
    "continuous_xyz_minutes", "shared_dwell_minutes", "continuous_total_minutes",
    "bell_error_minutes", "continuous_error_minutes", "planned_segments",
    "carried_acceleration_boundaries", "skipped_blocks", "note",
)


def ramp_at_speed(low, high, cap, duration):
    """단조 Bell 곡선이 지정 속도에 닿을 때까지의 이동거리를 구한다."""
    if cap <= low:
        return 0.0
    if cap >= high:
        return (low + high) * duration / 2
    u = bell.largest_feasible(
        0.0, 1.0, (cap - low) / (high - low),
        lambda t: t**3 * (10 - 15 * t + 6 * t * t),
    )
    return duration * (low * u + (high - low) * u**4 * (2.5 - 3 * u + u * u))


def spanning_ramp(moves, caps, start_speed, end_speed):
    """구간별 이송·코너 상한을 지키는 공통 Bell 램프의 시간과 연결 경계 수를 구한다."""
    if start_speed == end_speed:
        return None
    if start_speed > end_speed:
        moves, caps = moves[::-1], caps[::-1]
    low, high = sorted((start_speed, end_speed))
    duration = bell.bell_time(low, high, min(m.a for m in moves), min(m.j for m in moves))
    transition_length = (low + high) * duration / 2
    length = math.fsum(m.length for m in moves)
    if transition_length > length:
        return None

    # 느린 쪽 정속 거리를 최소화하면서 모든 상한을 만족하도록 램프를 배치한다.
    position = start = 0.0
    boundaries = []
    for i, move in enumerate(moves):
        position += move.length
        if i + 1 == len(moves):
            if high > move.limit:
                return None
            break
        boundaries.append(position)
        cap = min(move.limit, caps[i])
        if cap < low:
            return None
        if cap < high:
            start = max(start, position - ramp_at_speed(low, high, cap, duration))
    tail = length - start - transition_length
    if tail < 0 or (start > 0 and low == 0):
        return None
    carried = sum(start + bell.EPS < x < start + transition_length - bell.EPS for x in boundaries)
    if not carried:
        return None
    return duration + (start / low if start else 0.0) + tail / high, carried


def segment_seconds(moves, speeds, first, last):
    """지정 구간의 기존 Bell 가감속 및 정속 시간을 합산한다."""
    return math.fsum(
        sum(bell.profile(moves[i], speeds[i], speeds[i + 1])[1:4])
        for i in range(first, last)
    )


def continuous_time(moves):
    """이어갈 수 있는 가감속은 함께 계산하고 나머지는 기존 Bell로 합산한다."""
    speeds = bell.boundary_speeds(moves)
    first = carried_total = 0
    elapsed = 0.0
    while first < len(moves):
        direction = 0
        last = first + 1
        caps = []
        # shortcut: 국소 단조 Bell 램프만 연결한다. 다중 변곡점 최적화는 제어기 규칙 확보 후 검토한다.
        while last < min(len(moves), first + MAX_SPAN) and speeds[last] > 0:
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
            candidate = spanning_ramp(moves[first:last], caps, speeds[first], speeds[last])
            if candidate is not None:
                seconds, carried = candidate
                reference = segment_seconds(moves, speeds, first, last)
                if seconds < reference - bell.EPS:
                    elapsed += seconds
                    carried_total += carried
                else:
                    elapsed += reference
                first = last
                continue
        elapsed += segment_seconds(moves, speeds, first, first + 1)
        first += 1
    return elapsed, carried_total


def read_baseline(folder):
    """가속도·저크·코너 1.0배 기준 Bell 결과를 프로그램별로 읽는다."""
    settings = json.loads((folder / "bell_settings.json").read_text(encoding="utf-8-sig"))
    if (any(settings[key] != 1.0 for key in ("acceleration_scale", "jerk_scale", "corner_speed_scale"))
            or settings["corner_tolerance_fallback_mm"] != 0
            or settings.get("feed_override_percent", 100) != 100):
        raise ValueError("Bell 기준은 가속도·저크·코너 1.0배, 이송 100%, 공차 대체값 0이어야 합니다.")
    baseline = {}
    with (folder / "program_comparison.csv").open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        required = {"program_id", "status", "actual_run_minutes", "estimated_total_minutes", "event_minutes"}
        if missing := required - set(reader.fieldnames or ()):
            raise ValueError(f"Bell 기준 비교표 필수 열 누락 {sorted(missing)}")
        for row in reader:
            identity = bell.normalize_id(row["program_id"])
            if not identity or identity in baseline:
                raise ValueError(f"Bell 기준 비교표의 프로그램 ID 오류 {row['program_id']}")
            baseline[identity] = row
    return baseline


def predict(blocks):
    """파싱된 NC에서 기존 Bell의 동일 이동 범위를 읽어 가공시간을 예측한다."""
    stem = blocks.name.removesuffix(bell.BLOCK_SUFFIX)
    events, _, dwells = bell.read_events(blocks.with_name(stem + "_nc_events.csv"))
    name, moves, _, skipped = bell.read_segments(blocks, events, 0.0, keep_blocks=False)
    if name.casefold() != stem.casefold():
        raise ValueError(f"파싱 파일명과 내부 프로그램명이 다릅니다. {blocks}")
    seconds, carried = continuous_time(moves)
    return seconds / 60, len(moves), carried, skipped, bool(dwells)


def compare(work_order, programs, targets, baseline):
    """예측할 프로그램 전체와 기존 Bell의 v06 비교 대상 집합을 연결한다."""
    expected = {key for key, row in baseline.items() if row["status"] == "matched"}
    if not expected:
        raise ValueError("v06 양의 실측과 매칭된 Bell 기준 프로그램이 없습니다.")
    for key in expected:
        saved = bell.number(baseline[key]["actual_run_minutes"])
        if (key not in targets or saved is None or saved <= 0
                or not math.isclose(saved, targets[key][1], rel_tol=0, abs_tol=1e-6)
                or any(bell.number(baseline[key][field]) is None
                       or bell.number(baseline[key][field]) < 0
                       for field in ("estimated_total_minutes", "event_minutes"))):
            raise ValueError(f"기존 Bell 기준과 입력 v06의 실측 또는 예측시간을 확인하세요. {key}")

    keys = sorted(programs.keys() | targets.keys())
    results = []
    for i, key in enumerate(keys, 1):
        program, target = programs.get(key), targets.get(key)
        name = (program or target)[0]
        print(f"[{work_order}] {i}/{len(keys)} {name}", flush=True)
        reference = baseline.get(key, {})
        actual = target[1] if target is not None else None
        previous = bell.number(reference.get("estimated_total_minutes"))
        dwell = bell.number(reference.get("event_minutes"))
        row = dict.fromkeys(DETAIL_FIELDS)
        row.update(program_id=name, process_folder=name.rpartition("/")[0],
                   v06_actual_minutes=actual, bell_total_minutes=previous, shared_dwell_minutes=dwell)
        results.append(row)
        if program is None:
            row["status"] = "missing_parsed"
            continue
        try:
            minutes, planned, carried, skipped, has_dwell = predict(program[1])
        except (OSError, ValueError, csv.Error) as error:
            row.update(status="calculation_failed", note=str(error))
            continue
        row.update(continuous_xyz_minutes=minutes, planned_segments=planned,
                   carried_acceleration_boundaries=carried, skipped_blocks=json.dumps(skipped, ensure_ascii=False))
        if dwell is None and has_dwell:
            row["status"] = "missing_dwell_evidence"
            continue
        dwell = dwell if dwell is not None else 0.0
        total = minutes + dwell
        row.update(status="predicted_only", shared_dwell_minutes=dwell, continuous_total_minutes=total)
        if key in expected:
            row.update(status="matched", bell_error_minutes=previous - actual,
                       continuous_error_minutes=total - actual)
        elif actual is not None:
            row.update(status="missing_bell_pair", continuous_error_minutes=total - actual)
    return results, expected


def summarize(work_order, rows, expected, scope, process=""):
    """기존과 새 Bell이 공통으로 예측한 v06 표본에서 WAPE와 합산 오차를 구한다."""
    paired = [r for r in rows if r["status"] == "matched"]
    actual = math.fsum(r["v06_actual_minutes"] for r in paired)
    summary = {
        "work_order": work_order, "scope": scope, "process_folder": process, "program_rows": len(rows),
        "baseline_matched_programs": expected, "compared_programs": len(paired),
        "comparison_complete": int(len(paired) == expected and expected > 0),
        "compared_actual_minutes": actual,
        "programs_with_carried_acceleration": sum(bool(r["carried_acceleration_boundaries"]) for r in paired),
        "carried_acceleration_boundaries": sum(r["carried_acceleration_boundaries"] for r in paired),
    }
    for model in ("bell", "continuous"):
        errors = [r[f"{model}_error_minutes"] for r in paired]
        summary[f"{model}_total_minutes"] = math.fsum(r[f"{model}_total_minutes"] for r in paired)
        summary[f"{model}_signed_error_pct"] = 100 * math.fsum(errors) / actual if actual else None
        summary[f"{model}_wape_pct"] = 100 * math.fsum(map(abs, errors)) / actual if actual else None
    summary["continuous_minus_bell_wape_pp"] = (
        summary["continuous_wape_pct"] - summary["bell_wape_pct"] if actual else None
    )
    return summary


def self_check():
    """합성 경로에서 가속 연결, 같은 방식의 감속과 코너 상한 적용을 점검한다."""
    moves = [bell.Segment((1, 0, 0), 10, 1200, 15000, False, "W", 0.01, False, 0.24)
             for _ in range(2)]
    full = spanning_ramp(moves, [10.0], 0.0, 10.0)
    assert full is not None and full[1] == 1
    assert full == spanning_ramp(moves, [10.0], 10.0, 0.0)
    assert spanning_ramp(moves, [1.0], 0.0, 10.0) is None
    moves[1].stop_before = True
    assert continuous_time(moves)[1] == 0


def main():
    """작업번호 전체를 예측하고 프로그램 상세와 공정별 요약 CSV를 저장한다."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-order", default=DEFAULT_WORK_ORDER, help="예측할 작업번호")
    parser.add_argument("--project-root", type=Path, default=ROOT)
    parser.add_argument("--bell-run", type=Path)
    parser.add_argument("--v06-target", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--self-check", action="store_true")
    args = parser.parse_args()
    if args.self_check:
        self_check()
        return
    work_order = args.work_order
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", work_order):
        parser.error("작업번호는 영문 또는 숫자로 시작하고 밑줄과 하이픈을 포함할 수 있습니다.")
    root = args.project_root
    tests = root / "bell/test"
    run = args.bell_run or tests / f"bell_corner_supplier_v06/corner_1.0/{work_order}/run_001"
    target_path = args.v06_target or root / f"analysis/targets/reviewed_program_target_{work_order}.csv"
    output = args.output_dir or tests / f"bell_continuous_{work_order}_v06"
    if output.exists():
        parser.error(f"출력 폴더가 이미 있습니다. {output}")

    programs = bell.find_programs(root / f"analysis/{work_order}/nc data")
    targets = bell.read_targets(target_path, work_order)
    details, expected = compare(work_order, programs, targets, read_baseline(run / "estimate"))
    groups = defaultdict(list)
    expected_by_process = defaultdict(int)
    for row in details:
        groups[bell.normalize_id(row["process_folder"])].append(row)
    for key in expected:
        expected_by_process[key.rpartition("/")[0]] += 1
    summary = [summarize(work_order, details, len(expected), "work_order")]
    for key, group in sorted(groups.items()):
        summary.append(summarize(work_order, group, expected_by_process[key], "process", group[0]["process_folder"]))

    output.mkdir(parents=True, exist_ok=False)
    bell.write_rows(output / "program_comparison.csv", details, DETAIL_FIELDS)
    bell.write_rows(output / "wape_summary.csv", summary, tuple(summary[0]))
    if not summary[0]["comparison_complete"]:
        print("[주의] 일부 기준 프로그램의 새 예측이 없어 WAPE는 공통 표본 기준입니다.", flush=True)
    print(output, flush=True)


if __name__ == "__main__":
    main()
