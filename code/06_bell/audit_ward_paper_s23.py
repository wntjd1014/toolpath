"""Ward 3-FIR 단일 코너를 대조하고 S23.H의 식 (17) 적용 범위를 집계한다.

python3 -B /home/aivill/toolpath/code/06_bell/audit_ward_paper_s23.py
필요 패키지: NumPy. 기존 Bell 및 이전 Ward 후보 모듈을 사용하지 않는다.
출처: Ward, Sencer, Jones, Ozturk (2021), 식 (8), (10)–(17), (42).
https://doi.org/10.1007/s00170-021-07211-2
식 (42)의 편차를 직접 비교한다. 정속 시간이 부족한 블록은 수정 없이 집계한다.
"""

import argparse
import csv
import math
from pathlib import Path
import re

import numpy as np


JOB = "26M4230D_F03"
WINDOWS = ((569582, 572834), (413393, 414267))
AXIS_SPEED = np.array([50000, 35000, 35000]) / 60
AXIS_ACCELERATION = 1200.0
AXIS_JERK = 15000.0
PATH_SPEED = 1666.65
PATH_JERK = 15000.0
TOLERANCE = 0.01
EPS = 1e-10


def rows(path):
    """CSV 파일을 열어 행을 순서대로 읽는다."""
    with path.open(encoding="utf-8-sig", newline="") as stream:
        yield from csv.DictReader(stream)


def write_csv(path, data):
    """결과 행을 CSV로 저장한다."""
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=data[0].keys())
        writer.writeheader()
        writer.writerows(data)


def contour_error(alpha, feed, width, direction_change):
    """식 (42)를 적용하며 방향 벡터 차로 논문의 코너 각도 항을 표현한다."""
    polynomial = -16 * alpha**5 - 16 * alpha**4 + 8 * alpha**3 + 16 * alpha**2 + 85 * alpha + 1
    return feed * width * direction_change * polynomial / 384


def corner_alpha(feed, width, direction_change):
    """식 (42)의 편차가 고정 공차 이하인 가장 큰 이송 비율을 구한다."""
    low, high = np.zeros_like(feed), np.ones_like(feed)
    feasible = contour_error(low, feed, width, direction_change) <= TOLERANCE
    for _ in range(38):
        mid = (low + high) / 2
        permitted = contour_error(mid, feed, width, direction_change) <= TOLERANCE
        low, high = np.where(permitted, mid, low), np.where(permitted, high, mid)
    unrestricted = contour_error(1.0, feed, width, direction_change) <= TOLERANCE
    return np.where(feasible, np.where(unrestricted, 1.0, low), np.nan)


def fir_profile(time, pulse_edges, velocity, width):
    """동일 폭 박스 필터 3단의 계단 응답을 합성해 XYZ 운동을 계산한다."""
    u = np.maximum(np.clip((time[:, None] - pulse_edges) / width, 0, 3)[..., None] - np.arange(4), 0)
    coefficients = np.array([1, -3, 3, -1])
    jumps = np.diff(velocity, axis=0, prepend=np.zeros((1, 3)), append=np.zeros((1, 3)))
    response = (
        width * (u**4 @ coefficients) / 24 + np.maximum(time[:, None] - pulse_edges - 3 * width, 0),
        (u**3 @ coefficients) / 6,
        (u**2 @ coefficients) / (2 * width),
        (u @ coefficients) / width**2,
    )
    return tuple(value @ jumps for value in response)


def single_corner():
    """고정 조건의 90도 코너에서 논문 편차식과 필터 합성 결과를 대조한다."""
    feed, length = 20.0, 20.0
    width = math.sqrt(feed / PATH_JERK)
    change = math.sqrt(2)
    alpha = float(corner_alpha(np.array([feed]), np.array([width]), np.array([change]))[0])
    if not math.isfinite(alpha):
        raise ValueError("고정 코너 예제에서 식 (42)의 해가 없습니다.")
    tb = 1.5 * width * (1 - alpha)
    tv = length / feed - alpha * tb
    if tv <= 0:
        raise ValueError("고정 코너 예제의 주 이송 시간이 양수가 아닙니다.")
    pulses = np.array([[feed, 0, 0], [alpha * feed, 0, 0], [0, alpha * feed, 0], [0, feed, 0]])
    edges = np.r_[0, np.cumsum([tv, tb, tb, tv])]
    total = edges[-1] + 3 * width
    center = edges[2] + 1.5 * width
    knots = (edges[:, None] + width * np.arange(4)).ravel()
    time = np.unique(np.r_[np.linspace(0, total, 20001), knots, center])
    position, speed, accel, jerk = fir_profile(time, edges, pulses, width)
    index = int(np.searchsorted(time, center))
    vertex = np.array([length, 0, 0])
    # 식 (42)의 코너 편차는 중앙 시각에서 원래 코너 꼭짓점까지의 거리다.
    measured = float(np.linalg.norm(position[index] - vertex))
    analytical = float(contour_error(alpha, feed, width, change))
    endpoint_error = float(np.linalg.norm(position[-1] - np.array([length, length, 0])))
    assert endpoint_error < 1e-8, "필터 합성 후 XYZ 이동거리 불일치"
    axis_accel = float(np.abs(accel).max())
    axis_jerk = float(np.abs(jerk).max())
    path_jerk = float(np.linalg.norm(jerk, axis=1).max())
    return [{
        "feed_mm_min": feed * 60, "each_line_mm": length, "corner_angle_deg": 90,
        "tolerance_mm": TOLERANCE, "filter_t1_seconds": width, "corner_alpha": alpha,
        "corner_pulse_feed_mm_min": alpha * feed * 60, "corner_blend_seconds_per_side": tb,
        "main_pulse_seconds_per_line": tv, "total_seconds_including_filter_delay": float(total),
        "eq42_center_error_mm": analytical, "fir_center_error_mm": measured,
        "center_error_difference_mm": measured - analytical,
        "eq42_matches_fir_center": int(math.isclose(analytical, measured, abs_tol=1e-8, rel_tol=0)),
        "fir_center_within_tolerance": int(measured <= TOLERANCE + EPS),
        "endpoint_error_mm": endpoint_error, "sampled_axis_accel_peak_mm_s2": axis_accel,
        "sampled_axis_jerk_peak_mm_s3": axis_jerk, "sampled_path_jerk_peak_mm_s3": path_jerk,
        "sampled_kinematic_limits_ok": int(
            bool((np.abs(speed) <= AXIS_SPEED + EPS).all())
            and float(np.linalg.norm(speed, axis=1).max()) <= PATH_SPEED + EPS
            and axis_accel <= AXIS_ACCELERATION + EPS and axis_jerk <= AXIS_JERK + EPS
            and path_jerk <= PATH_JERK + EPS
        ),
    }]


def read_blocks(path):
    """정지 경계, 유효 공차, 블록별 이송값과 XYZ 변위를 읽는다."""
    events = []
    for row in rows(path.with_name("S23.H_nc_events.csv")):
        line = int(row["line_no"])
        command = row["raw_text"].split(";", 1)[0]
        if match := re.search(r"\bCYCL\s+DEF\s+32\.1(?=\s|$)(.*)", command, re.I):
            value = re.search(r"\bT\s*\+?(\d+(?:\.\d*)?|\.\d+)", match[1], re.I)
            events.append((line, "tolerance", float(value[1]) if value else None))
        if (row["event_type"] in {"PROGRAM_CALL", "CALL_LABEL", "TOOL_CALL", "PLANE", "CYCLE_CALL"}
                or row["cycle_call"] == "1" or row["m_code"] in {"0", "1", "2", "5", "6", "17", "30"}):
            events.append((line, "break", None))
    events.sort(key=lambda entry: entry[0])
    index, section, frame, tolerance = 0, 0, None, None
    data = []
    for row in rows(path):
        line = int(row["line_no"])
        while index < len(events) and events[index][0] <= line:
            _, kind, value = events[index]
            if kind == "break":
                section += 1
            else:
                tolerance = value
            index += 1
        current_frame = row["coordinate_frame_id"]
        section += int(current_frame != frame)
        frame = current_frame
        label = row["nc_label"].strip()
        text = row["feed_rate_effective"].strip()
        try:
            speed = float(text) / 60
            delta = tuple(float(row[f"delta_{axis}"]) for axis in "xyz")
        except ValueError:
            speed, delta = math.nan, (math.nan,) * 3
        eligible = (label.isdecimal() and bool(frame) and row["motion_type"] == "L"
                    and row["move_distance_status"] == "computed" and "1" not in
                    (row["a_commanded"], row["c_commanded"]) and math.isfinite(speed) and speed > 0
                    and all(map(math.isfinite, delta)) and math.hypot(*delta) > EPS)
        data.append((int(label) if label.isdecimal() else -1, section, speed, delta,
                     eligible, tolerance if tolerance is not None else math.nan))
        if not eligible or row["cycle_call"] == "1":
            section += 1
    if len(data) < 3:
        raise ValueError(f"{path}: 비교에 필요한 NC 블록이 부족합니다.")
    return data


def audit_tv(blocks):
    """양쪽 코너가 같은 이송·공차 조건일 때 식 (17)의 주 이송 시간을 집계한다."""
    labels = np.array([b[0] for b in blocks])
    sections = np.array([b[1] for b in blocks])
    feed = np.array([b[2] for b in blocks])
    delta = np.array([b[3] for b in blocks])
    eligible = np.array([b[4] for b in blocks])
    tolerance = np.array([b[5] for b in blocks])
    distance = np.linalg.norm(delta, axis=1)
    direction = np.divide(delta, distance[:, None], out=np.zeros_like(delta), where=eligible[:, None])
    comparable = (eligible[:-1] & eligible[1:] & (sections[:-1] == sections[1:])
                  & (labels[:-1] < labels[1:]) & np.isclose(feed[:-1], feed[1:], atol=EPS, rtol=0)
                  & np.isclose(tolerance[:-1], TOLERANCE, atol=EPS, rtol=0)
                  & np.isclose(tolerance[1:], TOLERANCE, atol=EPS, rtol=0))
    edges = np.flatnonzero(comparable)
    corner_feed = feed[edges]
    width = np.sqrt(corner_feed / PATH_JERK)
    turn = np.linalg.norm(direction[edges + 1] - direction[edges], axis=1)
    alpha = corner_alpha(corner_feed, width, turn)
    blend = np.full(len(blocks) - 1, np.nan)
    blend[edges] = alpha * (1.5 * width * (1 - alpha))
    computable = np.r_[False, np.isfinite(blend[:-1]) & np.isfinite(blend[1:]), False]
    ids = np.flatnonzero(computable)
    tv = np.full(len(blocks), np.nan)
    tv[ids] = distance[ids] / feed[ids] - blend[ids - 1] - blend[ids]
    axis_feed_exceeded = (
        (np.abs(direction) * np.where(eligible, feed, 0)[:, None] > AXIS_SPEED + EPS).any(axis=1)
        | (eligible & (feed > PATH_SPEED + EPS))
    )
    summary = []
    scopes = [("program", "", "", np.ones(len(labels), dtype=bool))]
    scopes.extend(("window", lo, hi, (labels > lo) & (labels <= hi)) for lo, hi in WINDOWS)
    for scope, lo, hi, mask in scopes:
        subset = mask & computable
        negative = subset & (tv < -EPS)
        unresolved_corner = np.r_[False, comparable[:-1] & comparable[1:], False] & ~computable
        summary.append({
            "scope": scope, "start_label": lo, "end_label": hi, "tolerance_mm": TOLERANCE,
            "nc_rows": int(mask.sum()), "tv_computed": int(subset.sum()),
            "tv_negative": int(negative.sum()), "tv_nonnegative": int((subset & ~negative).sum()),
            "tv_unavailable": int((mask & ~computable).sum()),
            "no_eq42_solution_for_a_corner": int((mask & unresolved_corner).sum()),
            "other_blocks_out_of_scope": int((mask & ~computable & ~unresolved_corner).sum()),
            "tv_computed_with_commanded_axis_or_path_speed_exceeded": int((subset & axis_feed_exceeded).sum()),
            "tv_min_seconds": float(tv[subset].min()) if subset.any() else None,
        })
    detail = [
        {"nc_label": int(labels[i]), "feed_mm_min": float(feed[i] * 60),
         "block_distance_mm": float(distance[i]), "left_alpha_tb_seconds": float(blend[i - 1]),
         "right_alpha_tb_seconds": float(blend[i]), "tv_seconds": float(tv[i]),
         "commanded_axis_or_path_speed_exceeded": int(axis_feed_exceeded[i])}
        for i in np.flatnonzero(tv < -EPS)
    ]
    return summary, detail


def main():
    """단일 코너 대조와 S23.H의 식 (17) 집계 결과를 저장한다."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    root = args.project_root
    path = root / "analysis" / JOB / "nc data/3축정삭/S23/S23.H_nc_blocks.csv"
    corner = single_corner()
    summary, detail = audit_tv(read_blocks(path))
    output = args.output_dir or root / "bell/test/bell_ward_paper_s23"
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "ward_single_corner.csv", corner)
    write_csv(output / "s23_tv_summary.csv", summary)
    with (output / "s23_negative_tv.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=(
            "nc_label", "feed_mm_min", "block_distance_mm", "left_alpha_tb_seconds",
            "right_alpha_tb_seconds", "tv_seconds", "commanded_axis_or_path_speed_exceeded",
        ))
        writer.writeheader()
        writer.writerows(detail)


if __name__ == "__main__":
    main()
