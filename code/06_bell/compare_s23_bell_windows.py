"""S23.H의 두 60초 구간에서 저장된 Bell 속도와 NC 경로 조건을 대조한다.

python3 -B /home/aivill/toolpath/code/06_bell/compare_s23_bell_windows.py

기존 1.0배 Bell 결과를 읽어 비교한다. 개별 블록의 실측시간은 알 수 없다.
방향 변화는 원본 XYZ 이동 벡터 기준이며 Bell 내부 구간의 방향 변화와 다를 수 있다.
"""

import argparse
import json
import math
from pathlib import Path
from statistics import median

import compare_bell_telemetry as cmp
import estimate_bell_time as bell
from audit_bell_minimum_time import write_csv


JOB = "26M4230D_F03"
PROGRAM = "3축정삭/S23.H"
HIGH_ERROR = (569582, 572834)
WINDOW_FIELDS = (
    "cycle_no", "start_label", "end_label", "start_epoch", "end_epoch",
    "actual_run_seconds", "bell_seconds", "error_seconds",
)


def select_windows(run):
    """지정 구간과 같은 회차에서 절대 시간오차가 가장 작은 60초 구간을 선택한다."""
    path = run / "telemetry" / "bell_runtime_windows.csv"
    windows = []
    for row in cmp.rows(path, "work_order", "program_id", "status", *WINDOW_FIELDS):
        if row["work_order"] != JOB or cmp.key(row["program_id"]) != cmp.key(PROGRAM) or row["status"] != "matched":
            continue
        window = {k: row[k] for k in WINDOW_FIELDS}
        for k in WINDOW_FIELDS[1:5]:
            window[k] = int(row[k])
        for k in WINDOW_FIELDS[5:]:
            window[k] = float(row[k])
        if (window["end_label"] <= window["start_label"] or window["end_epoch"] <= window["start_epoch"]
                or not all(math.isfinite(window[k]) for k in WINDOW_FIELDS[5:])
                or window["actual_run_seconds"] <= 0 or window["bell_seconds"] < 0
                or not math.isclose(window["bell_seconds"] - window["actual_run_seconds"],
                                    window["error_seconds"], abs_tol=1e-6, rel_tol=0)):
            raise ValueError(f"{path}: 유효하지 않은 구간 {window}")
        windows.append(window)
    high = [w for w in windows if (w["start_label"], w["end_label"]) == HIGH_ERROR]
    if len(high) != 1:
        raise ValueError(f"{path}: 지정 구간이 정확히 하나 필요합니다. 확인된 건수 {len(high)}")
    high = high[0]
    choices = [
        w for w in windows
        if w["cycle_no"] == high["cycle_no"] and w["actual_run_seconds"] == 60
        and (w["end_epoch"] <= high["start_epoch"] or high["end_epoch"] <= w["start_epoch"])
    ]
    if not choices:
        raise ValueError(f"{path}: 같은 회차에서 겹치지 않는 실측 60초 구간이 없습니다.")
    low = min(choices, key=lambda w: (abs(w["error_seconds"]), w["start_epoch"], w["start_label"]))
    return {"high_error": high, "lowest_absolute_error_60s": low}


def xyz_direction(row):
    """유효한 XYZ 직선 이동의 단위 방향 벡터를 반환한다."""
    if (row["motion_type"] != "L" or row["move_distance_status"] != "computed"
            or not row["coordinate_frame_id"] or "1" in (row["a_commanded"], row["c_commanded"])):
        return None
    delta = tuple(bell.number(row[f"delta_{axis}"]) for axis in "xyz")
    if None in delta or (length := math.hypot(*delta)) <= bell.EPS:
        return None
    return tuple(d / length for d in delta)


def read_nc_context(path, windows, default_tolerance):
    """NC 파일 순서대로 이동 방향과 유효 윤곽 공차 및 단절 이벤트를 읽는다."""
    events_path = path.with_name(path.name.removesuffix(bell.BLOCK_SUFFIX) + "_nc_events.csv")
    events = iter(bell.read_events(events_path)[0])
    event = next(events, None)
    tolerance = default_tolerance
    tolerance_line = None
    previous = None
    prior_line = 0
    picks = {name: {} for name in windows}
    fields = bell.BLOCK_FIELDS | {"raw_text"}
    for row in cmp.rows(path, *sorted(fields)):
        line = int(row["line_no"])
        if line <= prior_line:
            raise ValueError(f"{path}: 블록 파일 행 순서 오류 {line}")
        prior_line = line
        breaks = []
        while event is not None and event[0] <= line:
            event_line, kind, value = event
            if kind == "break":
                breaks.append(str(event_line))
            else:
                tolerance = default_tolerance if value is None else value
                tolerance_line = event_line
            event = next(events, None)

        label = cmp.label(row["nc_label"])
        frame = row["coordinate_frame_id"]
        direction = xyz_direction(row)
        angle = None
        if direction is not None and previous is not None and previous["frame"] == frame and not breaks:
            before = previous["direction"]
            if before is not None and not previous["cycle_call"]:
                angle = math.degrees(2 * math.asin(min(1.0, math.dist(before, direction) / 2)))
        current = {
            "nc_line_no": line, "nc_label": label, "nc_command": row["raw_text"],
            "nc_effective_feed": row["feed_rate_effective"], "nc_frame_id": frame,
            "nc_distance_status": row["move_distance_status"],
            "nc_cycle_call": row["cycle_call"], "previous_nc_command": previous["command"] if previous else None,
            "previous_nc_label": previous["label"] if previous else None,
            "turn_into_block_deg": angle, "contour_tolerance_mm": tolerance,
            "tolerance_event_line_no": tolerance_line, "break_event_line_nos": "|".join(breaks),
        }
        if label is not None:
            for name, window in windows.items():
                if window["start_label"] <= label <= window["end_label"]:
                    if label in picks[name]:
                        raise ValueError(f"{path}: 비교 구간 내 중복 NC 라벨 {label}")
                    picks[name][label] = current
        previous = {"command": row["raw_text"], "label": label, "direction": direction,
                    "frame": frame, "cycle_call": row["cycle_call"] == "1"}
        if all(w["end_label"] in picks[name] for name, w in windows.items()):
            break
    return picks


def compare_context(windows, nc, blocks, duplicates):
    """두 구간의 요약과 NC 블록별 저장 속도를 보존한 상세 행을 만든다."""
    summary, details = [], []
    for name, window in windows.items():
        lo, hi = window["start_label"], window["end_label"]
        if lo not in nc[name] or hi not in nc[name] or lo not in blocks or hi not in blocks:
            raise ValueError(f"{name}: 구간 시작·종료의 NC 또는 Bell 저장 라벨이 없습니다.")
        delta = blocks[hi][0] - blocks[lo][0]
        if not math.isclose(delta, window["bell_seconds"], abs_tol=1e-6, rel_tol=0):
            raise ValueError(f"{name}: 저장 Bell 누적시간에서 기존 구간 시간을 재현하지 못했습니다.")
        if missing := {label for label in blocks if lo <= label <= hi} - nc[name].keys():
            raise ValueError(f"{name}: NC 파싱 결과에 저장 Bell 라벨이 누락됐습니다. {sorted(missing)[:5]}")
        identity = {"work_order": JOB, "program_id": PROGRAM, "window": name, **window}
        rows = []
        for label, context in nc[name].items():
            values = blocks.get(label)
            status = "saved" if values is not None else "duplicate_bell_label" if label in duplicates else "not_saved"
            rows.append({
                **identity, **context, "bell_speed_status": status,
                **dict(zip(("bell_cumulative_seconds", "bell_entry_mm_min", "bell_exit_mm_min", "bell_peak_mm_min"),
                           values if values is not None else (None,) * 4, strict=True)),
            })
        in_span = [r for r in rows if r["nc_label"] > lo]
        speeds = [r for r in in_span if r["bell_speed_status"] == "saved"]
        angles = [r["turn_into_block_deg"] for r in in_span if r["turn_into_block_deg"] is not None]
        summary.append({
            **identity, "bell_reproduced_seconds": delta, "nc_blocks_in_span": len(in_span),
            "saved_speed_blocks": len(speeds), "direction_change_measured_blocks": len(angles),
            "median_turn_deg": median(angles) if angles else None,
            "median_saved_bell_entry_mm_min": median(r["bell_entry_mm_min"] for r in speeds) if speeds else None,
            "median_saved_bell_exit_mm_min": median(r["bell_exit_mm_min"] for r in speeds) if speeds else None,
            "zero_saved_exit_speed_blocks": sum(r["bell_exit_mm_min"] == 0 for r in speeds),
            "configured_tolerances_mm": "|".join(map(str, sorted({r["contour_tolerance_mm"] for r in in_span}))),
            "blocks_with_break_event": sum(bool(r["break_event_line_nos"]) for r in in_span),
        })
        details.extend(rows)
    return summary, details


def main():
    """기존 결과의 두 구간에서 NC와 Bell 속도를 대조한 CSV 두 개를 저장한다."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--bell-run", type=Path, help="기존 코너 1.0배 결과의 run 폴더")
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    root = args.project_root
    test_root = root / "bell" / "test"
    run = args.bell_run or test_root / "bell_corner_supplier_v06" / "corner_1.0" / JOB / "run_001"
    settings = json.loads((run / "estimate" / "bell_settings.json").read_text(encoding="utf-8-sig"))
    if any(settings[k] != 1.0 for k in ("acceleration_scale", "jerk_scale", "corner_speed_scale")):
        parser.error("가속도·저크·코너가 모두 1.0배인 기존 결과가 필요합니다.")
    default_tolerance = float(settings["corner_tolerance_fallback_mm"])
    if not math.isfinite(default_tolerance) or default_tolerance < 0:
        parser.error("기존 Bell 결과의 기본 윤곽 공차가 유효하지 않습니다.")

    windows = select_windows(run)
    program = cmp.key(PROGRAM)
    blocks, duplicates = cmp.read_blocks(cmp.read_bell_paths(run)[program][1])
    nc_path = bell.find_programs(root / "analysis" / JOB / "nc data")[program][1]
    context = read_nc_context(nc_path, windows, default_tolerance)
    summary, details = compare_context(windows, context, blocks, duplicates)
    output = args.output_dir or test_root / "bell_s23_window_comparison"
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "s23_window_summary.csv", summary)
    write_csv(output / "s23_nc_bell_comparison.csv", details)


if __name__ == "__main__":
    main()
