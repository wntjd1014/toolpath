"""3210D의 네 프로그램에서 203·207 공칭 사이클 시간을 저장된 Bell 이동에 더한다.

입력: 기존 Bell 1.0배 비교표, v06 회차 검토표, NC 블록·이벤트 파싱 CSV.
출력: bell/test/bell_cycle_time_v06/26M3210D_F03/.
이동 명령은 기존 Bell 값으로 사용하고 M99 발동 뒤의 내부 Z축 이동만 추가한다.
203은 Q213=0, Q212=0인 분할 드릴링을 지원한다. 207 인출은 절입과 같은 공칭 이송을 가정한다.
이동은 거리/속도로 추정한다. 가감속, 주축 반전·동기화 시간과 미계산 외부 이동은 제외한다.
"""

import argparse
import math
from pathlib import Path
import re
from tempfile import TemporaryDirectory

import estimate_bell_time as bell
from compare_bell_telemetry import rows
from estimate_bell_continuous_job import ROOT, read_baseline


JOB = "26M3210D_F03"
PROGRAMS = {"S59.H": 203, "S60.H": 207, "S61.H": 203, "S62.H": 207}
RAPID = min(bell.AXIS_RAPID_MM_S[2], bell.PATH_SPEED) * 60
Q_VALUE = re.compile(r"Q(\d+)\s*=\s*([+-]?(?:\d+(?:\.\d*)?|\.\d+))", re.I)
DEFINITION = re.compile(r"^\s*(?:\d+\s+)?CYCL DEF\s+(203|207)\b", re.I)


def cycle_parameters(path, cycle_no):
    """이벤트의 정의와 Q값을 M99 호출 행 번호에 연결한다."""
    active, parameters, calls = None, {}, {}
    for row in rows(path, "line_no", "raw_text", "q_parameters", "cycle_call", "cycle_call_no"):
        if match := DEFINITION.match(row["raw_text"]):
            active, parameters = int(match[1]), {}
        elif row["q_parameters"] and active is not None:
            if match := Q_VALUE.fullmatch(row["q_parameters"].strip()):
                parameters[int(match[1])] = float(match[2])
        if row["cycle_call"] == "1":
            line = int(row["line_no"])
            if active != cycle_no or bell.number(row["cycle_call_no"]) != active or line in calls:
                raise ValueError(f"{path}:{line}: 사이클 정의와 호출이 일치하지 않습니다.")
            calls[line] = parameters.copy()
    return calls


def cycle_time(cycle_no, q, start_z, feed):
    """사이클 내부 접근·절입·복귀·대기 시간을 공칭 이송으로 추정한다."""
    required = (200, 201, 203, 204, 202, 206, 208, 210, 211, 212, 213) if cycle_no == 203 else (
        200, 201, 203, 204, 239
    )
    if any(k not in q or not math.isfinite(q[k]) for k in required):
        raise ValueError("필수 Q 파라미터가 누락됐거나 수치가 아닙니다.")
    depth = -q[201]
    clearance = q[203] + q[200]
    exit_z = q[203] + max(q[200], q[204])
    if depth <= 0 or feed <= 0 or q[200] < 0 or q[204] < 0 or start_z < clearance - 1e-6:
        raise ValueError("사이클 깊이, 이송 또는 접근 높이가 지원 범위를 벗어납니다.")

    approach = 60 * abs(start_z - clearance) / RAPID
    retract = 60 * (exit_z - clearance) / RAPID
    cutting, dwell = 0.0, 0.0
    if cycle_no == 207:
        synchronized = 60 * (depth + q[200]) / min(feed, RAPID)
        cutting = synchronized
        retract += synchronized
        plunges = 1
    else:
        if q[212] != 0 or q[213] != 0 or q.get(395, 0) != 0 or q.get(359, 0) != 0:
            raise ValueError("감소 절입, 칩 브레이크 또는 깊이 보정이 있는 203은 지원하지 않습니다.")
        if (q[202] <= 0 or min(q[208], q[210], q[211]) < 0
                or not math.isclose(feed, q[206], rel_tol=1e-9)):
            raise ValueError("203 분할 깊이, 이송 또는 대기 값이 유효하지 않습니다.")
        plunges = math.ceil(depth / q[202])
        retract_feed = min(q[208] or feed, RAPID)
        cutting_feed = min(feed, RAPID)
        from_level = q[200]
        for index in range(1, plunges + 1):
            bottom = -min(depth, index * q[202])
            cutting += 60 * (from_level - bottom) / cutting_feed
            retract += 60 * (q[200] - bottom) / retract_feed
            if index < plunges:
                # shortcut: 재접근은 직전 바닥에서 Q200만큼 위까지로 가정한다.
                from_level = bottom + q[200]
                approach += 60 * (q[200] - from_level) / RAPID
        dwell = (plunges - 1) * q[210] + q[211]

    return {
        "plunges": plunges, "start_z_mm": start_z, "clearance_z_mm": clearance, "exit_z_mm": exit_z,
        "depth_mm": depth, "nominal_feed_mm_min": feed, "approach_seconds": approach,
        "cutting_seconds": cutting, "retract_seconds": retract, "dwell_seconds": dwell,
        "cycle_seconds": math.fsum((approach, cutting, retract, dwell)),
    }


def estimate_calls(blocks, program, cycle_no):
    """호출 직후의 내부 이동만 추정하고 인접 수평 호출에는 직전 복귀 높이를 사용한다."""
    stem = blocks.name.removesuffix(bell.BLOCK_SUFFIX)
    parameters = cycle_parameters(blocks.with_name(stem + "_nc_events.csv"), cycle_no)
    if len(parameters) != 2:
        raise ValueError(f"{program}: 기대한 사이클 호출 2건과 일치하지 않습니다.")
    calls, previous = [], None
    for row in rows(blocks, "line_no", "nc_label", "z", "delta_z", "coordinate_frame_id",
                    "cycle_call", "cycle_call_no", "cycle_depth", "cycle_feed_rate",
                    "cycle_thread_pitch", "spindle_speed_effective"):
        if row["cycle_call"] != "1":
            previous = None
            continue
        line = int(row["line_no"])
        q = parameters.pop(line)
        feed = bell.number(row["cycle_feed_rate"])
        if (bell.number(row["cycle_call_no"]) != cycle_no or feed is None or feed <= 0
                or bell.number(row["cycle_depth"]) != q.get(201)):
            raise ValueError(f"{program}:{line}: 사이클 호출 파싱값 불일치")
        frame = row["coordinate_frame_id"]
        start = bell.number(row["z"])
        source = "nc_block_end_z"
        if (start is None and previous is not None and frame and frame == previous[0]
                and bell.number(row["delta_z"]) == 0):
            start, source = previous[1], "previous_cycle_exit_after_horizontal_move"
        if start is None or not frame:
            raise ValueError(f"{program}:{line}: 호출 직전 Z 위치를 확인할 수 없습니다.")
        if cycle_no == 207:
            rpm = bell.number(row["spindle_speed_effective"])
            pitch = bell.number(row["cycle_thread_pitch"])
            if (rpm is None or rpm <= 0 or pitch is None or pitch != q.get(239)
                    or not math.isclose(feed, rpm * abs(pitch), rel_tol=1e-9)):
                raise ValueError(f"{program}:{line}: 207 주축 지령·피치·동기 이송 불일치")
        result = cycle_time(cycle_no, q, start, feed)
        calls.append({"work_order": JOB, "program_id": program, "line_no": line,
                      "nc_label": row["nc_label"], "cycle_no": cycle_no, "start_z_source": source,
                      **result})
        previous = frame, result["exit_z_mm"]
    if parameters or len(calls) != 2:
        raise ValueError(f"{program}: 이벤트와 이동 블록의 호출 목록이 일치하지 않습니다.")
    return calls


def self_check():
    """203 분할 동작 및 207 절입·인출 시간 계산을 확인한다."""
    q = {200: 2, 201: -6, 203: 0, 204: 2, 202: 3, 206: 60, 208: 120,
         210: 0, 211: 0, 212: 0, 213: 0}
    drill = cycle_time(203, q, 2, 60)
    assert drill["plunges"] == 2 and math.isclose(drill["cutting_seconds"], 10)
    assert math.isclose(drill["retract_seconds"], 6.5)
    tap = cycle_time(207, {200: 5, 201: -20, 203: 0, 204: 200, 239: 1.75}, 200, 175)
    assert math.isclose(tap["cycle_seconds"], 2 * 60 * (195 / RAPID + 25 / 175))


def main():
    """호출별 추정표와 프로그램별 v06 오차 비교표를 저장한다."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=ROOT)
    parser.add_argument("--output-dir", type=Path, help="작업번호 상위 출력 폴더")
    parser.add_argument("--self-check", action="store_true")
    args = parser.parse_args()
    if args.self_check:
        self_check()
        return

    root = args.project_root
    tests = root / "bell/test"
    output = (args.output_dir or tests / "bell_cycle_time_v06") / JOB
    if output.exists():
        parser.error(f"출력 폴더가 이미 있습니다. {output}")

    baseline = read_baseline(tests / "bell_corner_supplier_v06/corner_1.0" / JOB / "run_001/estimate")
    review = root / "analysis/target_tests/v06/review" / f"target_review_{JOB}.csv"
    actual = {
        bell.normalize_id(row["program_id"]): float(row["target_run_seconds"])
        for row in rows(review, "work_order", "program_id", "status", "selected_cycles", "target_run_seconds")
        if row["work_order"] == JOB and row["status"] == "selected" and row["selected_cycles"] == "1"
    }
    paths = bell.find_programs(root / "analysis" / JOB / "nc data")
    details, summaries = [], []
    for name, cycle_no in PROGRAMS.items():
        key = bell.normalize_id(f"보정/{name}")
        program, blocks = paths[key]
        row = baseline[key]
        measured = actual[key]
        xyz = float(row["bell_xyz_minutes"]) * 60
        if (row["status"] != "matched" or not math.isfinite(measured) or measured <= 0
                or not math.isfinite(xyz) or xyz <= 0
                or not math.isclose(float(row["actual_run_minutes"]) * 60, measured, abs_tol=0.0031, rel_tol=0)
                or float(row["event_minutes"]) != 0):
            raise ValueError(f"{program}: Bell 기준 시간, 드웰 또는 v06 실측이 일치하지 않습니다.")
        calls = estimate_calls(blocks, program, cycle_no)
        details.extend(calls)
        added = math.fsum(call["cycle_seconds"] for call in calls)
        predicted = xyz + added
        summaries.append({
            "work_order": JOB, "program_id": program, "cycle_no": cycle_no, "call_count": len(calls),
            "bell_xyz_seconds": xyz, "added_cycle_seconds": added, "bell_plus_cycle_seconds": predicted,
            "v06_actual_seconds": measured, "bell_error_seconds": xyz - measured,
            "bell_plus_cycle_error_seconds": predicted - measured,
            "bell_signed_error_pct": 100 * (xyz - measured) / measured,
            "bell_plus_cycle_signed_error_pct": 100 * (predicted - measured) / measured,
        })

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        stage = Path(temp) / "result"
        stage.mkdir()
        bell.write_rows(stage / "cycle_call_estimates.csv", details, tuple(details[0]))
        bell.write_rows(stage / "program_comparison.csv", summaries, tuple(summaries[0]))
        stage.rename(output)
    print(output, flush=True)


if __name__ == "__main__":
    main()
