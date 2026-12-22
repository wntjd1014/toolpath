"""NC 파싱 블록에서 회전축 이동과 Bell 제외 사유를 집계한다.

GPU 서버 실행 예시
python3 -B /home/aivill/toolpath/code/06_bell/audit_bell_rotary.py

기본 입력은 <프로젝트>/analysis/<작업번호>/nc data이고,
기본 출력은 <프로젝트>/bell_rotary_audit의 요약·제외 사유 CSV 두 개다.
"""

import argparse
from collections import Counter
import math
from pathlib import Path
import re

import estimate_bell_time as bell
from audit_bell_minimum_time import write_csv
from compare_bell_telemetry import rows


JOBS = ("26M2270D_F03", "26M3210D_F03", "26M3710Z_F03", "26M4230D_F03", "26M4800D_F03")
XYZ_FIELDS = ("delta_x", "delta_y", "delta_z")
ROTARY_AXES = ("a", "c")
GROUPS = ("ac_only", "xyz_and_ac", "xyz_only", "no_axis_change", "undetermined")
STAY = re.compile(r"\bPLANE\b.*\bSTAY\b", re.IGNORECASE)


def bell_skip_reason(row, delta):
    """Bell의 이동 블록 필터가 처음 적용한 제외 사유를 반환한다."""
    # estimate_bell_time.read_segments의 검사 순서와 같은 순서로 판정한다.
    status = row["move_distance_status"]
    if row["motion_type"] != "L" or not row["coordinate_frame_id"] or status != "computed":
        return (status or "empty_move_distance_status") if status != "computed" else "unsupported_motion_or_frame"
    if any(row[f"{axis}_commanded"] == "1" for axis in ROTARY_AXES):
        return "simultaneous_rotary"
    if None in delta:
        return "invalid_delta"
    if math.hypot(*delta) <= bell.EPS:
        return "zero_xyz_distance"
    feed = row["feed_rate_effective"].strip()
    numeric_feed = bell.number(feed)
    if feed.replace(" ", "").upper() != "FMAX" and (numeric_feed is None or numeric_feed <= 0):
        return "unresolved_feed"
    return ""


def rotation_resets(path):
    """회전축 위치를 다시 확인해야 하는 이벤트의 파일 행 번호를 반환한다."""
    reset = set()
    for row in rows(path, "line_no", "event_type", "raw_text", "m_code", "cycle_call"):
        kind = row["event_type"]
        command = row["raw_text"].split(";", 1)[0]
        if (kind in {"PROGRAM_CALL", "CALL_LABEL", "CYCLE_CALL"}
                or row["cycle_call"] == "1"
                or (kind == "PLANE" and not STAY.search(command))
                or bell.number(row["m_code"]) in (128, 129)):
            reset.add(int(row["line_no"]))
    return reset


def movement_group(row, delta, previous):
    """명령 좌표 변화로 축 이동을 분류하고 다음 블록의 A/C 위치를 갱신한다."""
    rotary_deltas = []
    for axis in ROTARY_AXES:
        if row[f"{axis}_commanded"] == "1":
            current, old = bell.number(row[axis]), previous[axis]
            rotary_deltas.append(None if current is None or old is None else current - old)
            previous[axis] = current
    # 같은 숫자의 A/C 좌표는 NC 좌표 변화가 0인 것으로 집계한다.
    rotary = any(value is not None and abs(value) > bell.EPS for value in rotary_deltas)
    xyz = any(value is not None and abs(value) > bell.EPS for value in delta)
    if (not rotary and None in rotary_deltas) or (not xyz and None in delta):
        return "undetermined"
    if rotary:
        return "xyz_and_ac" if xyz else "ac_only"
    return "xyz_only" if xyz else "no_axis_change"


def audit_program(path):
    """한 프로그램의 이동 유형과 제외 사유를 한 번의 블록 파일 읽기로 집계한다."""
    events_path = path.with_name(path.name.removesuffix(bell.BLOCK_SUFFIX) + "_nc_events.csv")
    resets = sorted(rotation_resets(events_path))
    reset_index = 0
    previous = dict.fromkeys(ROTARY_AXES)
    counts = Counter()
    reasons = Counter()
    previous_line = 0
    program = None
    fields = (bell.BLOCK_FIELDS | set(ROTARY_AXES))
    for row in rows(path, *sorted(fields)):
        line = int(row["line_no"])
        program = program or row["file_name"]
        if line <= previous_line or row["file_name"] != program:
            raise ValueError(f"{path}: {line}행 블록 순서 또는 파일명이 일치하지 않습니다.")
        previous_line = line
        if reset_index < len(resets) and resets[reset_index] < line:
            previous = dict.fromkeys(ROTARY_AXES)
            while reset_index < len(resets) and resets[reset_index] < line:
                reset_index += 1
        delta = tuple(bell.number(row[field]) for field in XYZ_FIELDS)
        movement_delta = (0.0, 0.0, 0.0) if row["move_distance_status"] == "rotary_only" else delta
        group = movement_group(row, movement_delta, previous)
        reason = bell_skip_reason(row, delta)
        counts[(group, bool(reason))] += 1
        if reason:
            reasons[group, reason] += 1
    assert sum(reasons.values()) == sum(counts[group, True] for group in GROUPS)
    return counts, reasons


def append_results(summary, reasons_output, identifiers, counts, reasons):
    """프로그램·작업번호·전체 집계에 같은 CSV 열 구성을 사용한다."""
    total = sum(counts.values())
    excluded = sum(reasons.values())
    result = {**identifiers, "motion_blocks": total, "bell_excluded_blocks": excluded,
              "bell_included_blocks": total - excluded}
    for group in GROUPS:
        result[f"{group}_blocks"] = counts[group, False] + counts[group, True]
        result[f"{group}_bell_excluded_blocks"] = counts[group, True]
    summary.append(result)
    for (group, reason), count in sorted(reasons.items()):
        reasons_output.append({**identifiers, "movement_group": group,
                               "bell_skip_reason": reason, "blocks": count})


def main():
    """선택한 작업번호의 요약과 Bell 제외 사유 CSV를 저장한다."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--work-order", nargs="+", default=JOBS)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    if len(set(args.work_order)) != len(args.work_order) or any(
        not re.fullmatch(r"[A-Za-z0-9_-]+", job) for job in args.work_order
    ):
        parser.error("작업번호는 중복 없이 영문, 숫자, 밑줄, 하이픈으로 지정하세요.")

    summary, reasons_output = [], []
    total_counts, total_reasons = Counter(), Counter()
    for job in args.work_order:
        programs = bell.find_programs(args.project_root / "analysis" / job / "nc data")
        job_counts, job_reasons = Counter(), Counter()
        for index, (program, path) in enumerate(sorted(programs.values()), start=1):
            print(f"[{job}] {index}/{len(programs)} {program}", flush=True)
            counts, reasons = audit_program(path)
            append_results(summary, reasons_output,
                           {"scope": "program", "work_order": job, "program_id": program}, counts, reasons)
            job_counts.update(counts)
            job_reasons.update(reasons)
        append_results(summary, reasons_output,
                       {"scope": "work_order", "work_order": job, "program_id": ""}, job_counts, job_reasons)
        total_counts.update(job_counts)
        total_reasons.update(job_reasons)
    append_results(summary, reasons_output,
                   {"scope": "overall", "work_order": "", "program_id": ""}, total_counts, total_reasons)

    destination = args.output_dir or args.project_root / "bell_rotary_audit"
    destination.mkdir(parents=True, exist_ok=True)
    write_csv(destination / "bell_rotary_summary.csv", summary)
    if not reasons_output:
        reasons_output.append({"scope": "overall", "work_order": "", "program_id": "",
                               "movement_group": "", "bell_skip_reason": "", "blocks": 0})
    write_csv(destination / "bell_rotary_exclusion_reasons.csv", reasons_output)


if __name__ == "__main__":
    main()
