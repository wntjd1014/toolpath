"""Ward의 3단 유한 임펄스 응답(FIR) 보간을 참고해 작업번호 전체를 예측한다.

GPU 서버 실행
    python3 -B /home/aivill/toolpath/code/06_bell/estimate_ward_job.py

3축 직선 코너에만 중심 정렬한 3단 박스 필터의 속도 계단 응답을 적용한다.
짧은 블록에도 적용할 수 있도록 코너 지원 길이를 국소적으로 제한하고,
코너 사이 직선은 별도의 앞뒤 속도 계획으로 연결한다. 논문 전체 재현은 아니다.
선정 회차에서 확인한 드웰은 저장된 Bell 이벤트 시간을 양쪽에 동일하게 사용한다.
출력 폴더가 이미 있으면 --output-dir로 새 경로를 지정한다.
참고: https://doi.org/10.1007/s00170-021-07211-2
"""

import argparse
import csv
from collections import defaultdict
import json
import math
from pathlib import Path

import estimate_bell_time as bell


JOB = "26M4230D_F03"
ROOT = Path(__file__).resolve().parents[2]
FIELDS = (
    "work_order", "program_id", "process_folder", "status", "v06_actual_minutes",
    "bell_total_minutes", "ward_motion_minutes", "shared_dwell_minutes", "ward_total_minutes",
    "bell_error_minutes", "ward_error_minutes", "blended_corners", "calculated_xyz_blocks",
    "skipped_blocks", "note",
)


def blend(left, right):
    """인접 직선에서 코너 필터의 속도 상한과 양쪽 예약 길이를 구한다."""
    cap = min(left.limit, right.limit)
    if right.stop_before:
        return 0.0, 0.0
    change = tuple(b - a for a, b in zip(left.direction, right.direction))
    turn = math.hypot(*change)
    if turn == 0:
        return cap, 0.0
    tolerance = min(left.tolerance, right.tolerance)
    if tolerance <= 0 or math.hypot(*(a + b for a, b in zip(left.direction, right.direction))) <= bell.EPS:
        return 0.0, 0.0

    # h는 박스 필터 한 단의 폭이다. 속도 변화량 v*change에 대해
    # 최대 가속도는 0.75*v*change/h, 최대 저크는 v*change/h²다.
    accel_width = 0.75 * max(abs(d) / a for d, a in zip(change, bell.AXIS_A))
    jerk_width_sq = max(turn / bell.PATH_J, *(abs(d) / j for d, j in zip(change, bell.AXIS_J)))
    # 원래 꺾인 경로와 필터 위치의 최대 차이는 (13/64)*v*h*turn이다.
    # shortcut: 각 블록의 양끝에 최대 1/3씩 예약한다. 겹치는 코너를 함께 계획할 때 교체한다.
    trim_limit = min(left.length / 3, right.length / 3, 96 * tolerance / (13 * turn))
    vh_limit = trim_limit / 1.5
    cap = min(cap, math.sqrt(vh_limit / accel_width), (vh_limit / math.sqrt(jerk_width_sq)) ** (2 / 3))
    width = max(accel_width * cap, math.sqrt(jerk_width_sq * cap))
    return cap, 1.5 * cap * width


def transition(v0, v1, segment):
    """세 박스 필터의 직선 속도 전환 시간과 거리를 구한다."""
    delta = abs(v1 - v0)
    seconds = max(2.25 * delta / segment.a, 3 * math.sqrt(delta / segment.j))
    return seconds, (v0 + v1) * seconds / 2


def reachable(speed, cap, segment, distance):
    """남은 직선 거리에서 도달 가능한 경계 속도를 구한다."""
    if cap <= speed:
        return cap
    return bell.largest_feasible(
        speed, cap, distance, lambda peak: transition(speed, peak, segment)[1],
        speed_tolerance=bell.SPEED_ABS_TOL_MM_S,
    )


def motion_time(segments):
    """코너와 남은 직선을 각각 계산해 XYZ 이동시간을 합산한다."""
    speeds, trims = [0.0], [0.0]
    for i in range(1, len(segments)):
        speed, trim = blend(segments[i - 1], segments[i])
        speeds.append(speed)
        trims.append(trim)
    speeds.append(0.0)
    trims.append(0.0)
    lengths = [segment.length - trims[i] - trims[i + 1] for i, segment in enumerate(segments)]
    for i in range(len(segments) - 1, -1, -1):
        speeds[i] = reachable(speeds[i + 1], speeds[i], segments[i], lengths[i])
    for i, segment in enumerate(segments):
        speeds[i + 1] = reachable(speeds[i], speeds[i + 1], segment, lengths[i])

    blended_corners = 0
    elapsed = 0.0
    for i, segment in enumerate(segments):
        v0, v1, length = speeds[i], speeds[i + 1], lengths[i]
        if v0 == v1 == 0:
            peak = min(segment.limit, math.sqrt(length * segment.a / 2.25),
                       (length * math.sqrt(segment.j) / 3) ** (2 / 3))
        else:
            peak = bell.largest_feasible(
                max(v0, v1), segment.limit, length,
                lambda v: transition(v0, v, segment)[1] + transition(v, v1, segment)[1],
                speed_tolerance=bell.SPEED_ABS_TOL_MM_S,
            )
        up_time, up_distance = transition(v0, peak, segment)
        down_time, down_distance = transition(peak, v1, segment)
        remaining = length - up_distance - down_distance
        if peak <= 0 or remaining < -1e-8 * max(1.0, length):
            raise ValueError("직선 속도 계획이 이동거리 제약을 만족하지 않습니다.")
        elapsed += up_time + down_time + max(0.0, remaining) / peak

        if trim := trims[i + 1]:
            if v1 <= 0:
                raise ValueError("양의 예약 길이가 있는 코너의 통과 속도가 0입니다.")
            # 예약 길이를 유지하므로 속도를 낮추면 필터 폭이 넓어지고 제약 여유가 커진다.
            elapsed += 2 * trim / v1
            blended_corners += 1
    return elapsed, blended_corners


def baseline_rows(folder):
    """일반 이송 100%와 제약 1.0배인 기존 Bell 프로그램 결과를 읽는다."""
    config = json.loads((folder / "bell_settings.json").read_text(encoding="utf-8-sig"))
    if any(config[k] != 1.0 for k in ("acceleration_scale", "jerk_scale", "corner_speed_scale")):
        raise ValueError("기존 Bell의 가속도·저크·코너가 모두 1.0배여야 합니다.")
    if config.get("feed_override_percent", 100) != 100:
        raise ValueError("기존 Bell의 일반 이송 배율이 100%여야 합니다.")
    if config["corner_tolerance_fallback_mm"] != 0:
        raise ValueError("NC 공차 미지정 시 임의 공차를 넣지 않은 Bell 결과가 필요합니다.")

    baseline = {}
    path = folder / "program_comparison.csv"
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            key = bell.normalize_id(row["program_id"])
            if not key or key in baseline:
                raise ValueError(f"{path}: 비어 있거나 중복된 프로그램 ID {key}")
            baseline[key] = row
    return baseline


def predict(blocks):
    """기존 NC 파싱 기준을 재사용하고 별도의 보간으로 이동시간을 예측한다."""
    prefix = blocks.name.removesuffix(bell.BLOCK_SUFFIX)
    events, _, dwells = bell.read_events(blocks.with_name(prefix + "_nc_events.csv"))
    program, segments, count, skipped = bell.read_segments(blocks, events, 0.0, keep_blocks=False)
    if program.casefold() != prefix.casefold():
        raise ValueError(f"파싱 파일명과 내부 프로그램명이 다릅니다. {blocks}")
    seconds, corners = motion_time(segments)
    return seconds / 60, corners, count, skipped, bool(dwells)


def compare(programs, targets, baseline):
    """모든 NC와 v06 프로그램의 예측·실측 및 제외 이유를 반환한다."""
    for key, reference in baseline.items():
        if reference["status"] != "matched":
            continue
        actual = bell.number(reference["actual_run_minutes"])
        total = bell.number(reference["estimated_total_minutes"])
        if (key not in targets or actual is None or total is None or total < 0
                or not math.isclose(actual, targets[key][1], abs_tol=1e-6, rel_tol=0)):
            raise ValueError(f"기존 Bell의 비교 기준과 입력 v06 실측이 다릅니다. {reference['program_id']}")

    keys = sorted(programs.keys() | targets.keys())
    result = []
    for i, key in enumerate(keys, 1):
        program, target = programs.get(key), targets.get(key)
        name = (program or target)[0]
        print(f"[{JOB}] {i}/{len(keys)} {name}", flush=True)
        actual = target[1] if target else None
        reference = baseline.get(key, {})
        bell_total = bell.number(reference.get("estimated_total_minutes"))
        dwell = bell.number(reference.get("event_minutes"))
        row = dict.fromkeys(FIELDS)
        row.update(work_order=JOB, program_id=name, process_folder=name.rpartition("/")[0],
                   v06_actual_minutes=actual, bell_total_minutes=bell_total, shared_dwell_minutes=dwell)
        result.append(row)
        if program is None:
            row["status"] = "missing_parsed"
            continue
        try:
            motion, corners, count, skipped, has_dwell = predict(program[1])
        except (OSError, ValueError, csv.Error) as error:
            row.update(status="calculation_failed", note=str(error))
            continue
        row.update(ward_motion_minutes=motion, blended_corners=corners, calculated_xyz_blocks=count,
                   skipped_blocks=json.dumps(skipped, ensure_ascii=False, sort_keys=True))
        if dwell is None and has_dwell:
            row["status"] = "missing_dwell_evidence"
            continue
        dwell = 0.0 if dwell is None else dwell
        total = motion + dwell
        row.update(shared_dwell_minutes=dwell, ward_total_minutes=total, status="predicted_only")
        if actual is not None:
            row.update(ward_error_minutes=total - actual, status="missing_bell_pair")
        if reference.get("status") == "matched":
            row.update(bell_error_minutes=bell_total - actual, status="matched")
    return result


def summarize(scope, process, results, references):
    """동일한 프로그램 표본에서 WAPE와 합산 오차율을 계산한다."""
    pairs = [row for row in results if row["status"] == "matched"]
    actual = math.fsum(row["v06_actual_minutes"] for row in pairs)
    row = {
        "work_order": JOB, "scope": scope, "process_folder": process, "program_rows": len(results),
        "predicted_programs": sum(r["ward_total_minutes"] is not None for r in results),
        "baseline_matched_programs": references, "compared_programs": len(pairs),
        "comparison_complete": int(len(pairs) == references and references > 0),
        "compared_actual_minutes": actual,
    }
    for model in ("bell", "ward"):
        errors = [r[f"{model}_error_minutes"] for r in pairs]
        row[f"{model}_total_minutes"] = math.fsum(r[f"{model}_total_minutes"] for r in pairs)
        row[f"{model}_wape_pct"] = 100 * math.fsum(map(abs, errors)) / actual if actual else None
        row[f"{model}_signed_error_pct"] = 100 * math.fsum(errors) / actual if actual else None
    row["ward_minus_bell_wape_pp"] = row["ward_wape_pct"] - row["bell_wape_pct"] if actual else None
    return row


def self_check():
    """합성 직선과 직각 코너에서 필터 시간과 공차 식을 점검한다."""
    left = bell.Segment((1, 0, 0), 10, 1200, 15000, False, "W", 0.01, True, 50)
    right = bell.Segment((0, 1, 0), 10, 1200, 15000, False, "W", 0.01, False, 50)
    seconds, corners = motion_time([left])
    assert corners == 0 and math.isclose(seconds, 5 + 3 * math.sqrt(10 / 15000))
    speed, trim = blend(left, right)
    assert speed > 0 and 0 < trim <= 50 / 3
    assert 13 / 96 * trim * math.sqrt(2) <= left.tolerance + 1e-12
    assert motion_time([left, right])[1] == 1


def main():
    """작업번호 전체를 예측하고 프로그램 상세와 공정별 요약 CSV를 저장한다."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=ROOT)
    parser.add_argument("--bell-run", type=Path)
    parser.add_argument("--v06-target", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--self-check", action="store_true", help="합성 직선·코너 검사만 실행")
    args = parser.parse_args()
    if args.self_check:
        self_check()
        return
    root = args.project_root
    tests = root / "bell/test"
    run = args.bell_run or tests / f"bell_corner_supplier_v06/corner_1.0/{JOB}/run_001"
    target = args.v06_target or root / f"analysis/targets/reviewed_program_target_{JOB}.csv"
    output = args.output_dir or tests / f"ward_{JOB}_v06"
    if output.exists():
        parser.error(f"출력 폴더가 이미 있습니다. {output}")

    programs = bell.find_programs(root / f"analysis/{JOB}/nc data")
    targets = bell.read_targets(target, JOB)
    baseline = baseline_rows(run / "estimate")
    references = defaultdict(int)
    for key, row in baseline.items():
        if row["status"] == "matched":
            references[key.rpartition("/")[0]] += 1
    reference_count = sum(references.values())
    if not reference_count:
        raise ValueError("양의 v06 실측과 매칭된 기존 Bell 프로그램이 없습니다.")
    details = compare(programs, targets, baseline)
    groups = defaultdict(list)
    for row in details:
        groups[bell.normalize_id(row["process_folder"])].append(row)
    summary = [summarize("work_order", "", details, reference_count)]
    summary.extend(summarize("process", rows[0]["process_folder"], rows, references[process])
                   for process, rows in sorted(groups.items()))
    output.mkdir(parents=True, exist_ok=False)
    bell.write_rows(output / "program_comparison.csv", details, FIELDS)
    bell.write_rows(output / "wape_summary.csv", summary, tuple(summary[0]))
    if not summary[0]["comparison_complete"]:
        print("[주의] 일부 Bell 기준 프로그램의 새 예측이 없어 WAPE는 공통 표본 기준입니다.", flush=True)
    print(output, flush=True)


if __name__ == "__main__":
    main()
