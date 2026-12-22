"""S23.H 두 구간에서 Ward 방식의 3단 FIR 연속 보간 후보를 비교한다.

python3 -B /home/aivill/toolpath/code/06_bell/compare_s23_ward.py
필요 패키지: numpy. 기존 Bell CSV는 읽기만 한다.
참조: https://doi.org/10.1007/s00170-021-07211-2, §3.1–3.3.
구간 시간은 중심 정렬된 펄스열의 원래 NC 블록 경계를 기준으로 비교한다.
"""

import argparse
import csv
import json
import math
import re
from pathlib import Path

import numpy as np


JOB = "26M4230D_F03"
PROGRAM = "3축정삭/S23.H"
WINDOWS = ((569582, 572834), (413393, 414267))
AXIS_SPEED = np.array([50000, 35000, 35000]) / 60
AXIS_ACCEL = 1200.0
AXIS_JERK = 15000.0
PATH_SPEED = 1666.65
PATH_ACCEL = AXIS_ACCEL * math.sqrt(3)
PATH_JERK = 15000.0
BINOMIAL = (1, -3, 3, -1)


def records(path):
    """UTF-8 CSV 행을 순서대로 반환한다."""
    with path.open(encoding="utf-8-sig", newline="") as stream:
        yield from csv.DictReader(stream)


def load_baseline(run):
    """기존 1.0배 Bell 결과의 두 구간과 기본 공차를 읽는다."""
    config = json.loads((run / "estimate/bell_settings.json").read_text(encoding="utf-8-sig"))
    if any(config[k] != 1.0 for k in ("acceleration_scale", "jerk_scale", "corner_speed_scale")):
        raise ValueError("가속도·저크·코너가 모두 1.0배인 Bell 기준 결과가 필요합니다.")
    if config.get("feed_override_percent", 100) != 100:
        raise ValueError("기존 Bell 결과는 일반 이송 100%여야 합니다.")
    found = {}
    for r in records(run / "telemetry/bell_runtime_windows.csv"):
        if r["work_order"] != JOB or r["program_id"].casefold() != PROGRAM.casefold() or r["status"] != "matched":
            continue
        labels = int(r["start_label"]), int(r["end_label"])
        if labels in WINDOWS:
            if labels in found:
                raise ValueError(f"기준 비교 구간이 중복됩니다. {labels}")
            found[labels] = r
    if found.keys() != set(WINDOWS) or len({int(r["cycle_no"]) for r in found.values()}) != 1:
        raise ValueError("같은 회차의 S23.H 비교 구간 두 개가 필요합니다.")
    return found, float(config["corner_tolerance_fallback_mm"])


def read_sections(path, fallback, padding):
    """공차와 정지 이벤트를 반영해 두 구간 및 앞뒤 NC 직선을 읽는다."""
    events = []
    for r in records(path.with_name("S23.H_nc_events.csv")):
        command = r["raw_text"].split(";", 1)[0]
        line = int(r["line_no"])
        if match := re.search(r"\bCYCL\s+DEF\s+32\.1(?=\s|$)(.*)", command, re.I):
            value = re.search(r"\bT\s*\+?(\d*\.\d+|\d+)", match[1], re.I)
            events.append((line, float(value[1]) if value else fallback))
        if (r["event_type"] in {"PROGRAM_CALL", "CALL_LABEL", "TOOL_CALL", "PLANE", "CYCLE_CALL"}
                or r["cycle_call"] == "1" or r["m_code"] in {"0", "1", "2", "5", "6", "17", "30"}):
            events.append((line, None))
    events.sort(key=lambda entry: entry[0])
    event_index, tolerance, section = 0, fallback, 0
    previous_frame = ""
    sections = {pair: [] for pair in WINDOWS}
    for r in records(path):
        line = int(r["line_no"])
        while event_index < len(events) and events[event_index][0] <= line:
            _, value = events[event_index]
            if value is None:
                section += 1
            else:
                tolerance = value
            event_index += 1
        if not r["nc_label"].isdigit():
            section += 1
            continue
        label = int(r["nc_label"])
        if label > max(hi for _, hi in WINDOWS) + padding:
            break
        frame = r["coordinate_frame_id"]
        if frame != previous_frame:
            section += 1
        previous_frame = frame
        eligible = (r["motion_type"] == "L" and bool(frame) and r["move_distance_status"] == "computed"
                    and "1" not in (r["a_commanded"], r["c_commanded"]))
        if not eligible:
            section += 1
            continue
        for lo, hi in WINDOWS:
            if not lo - padding <= label <= hi + padding:
                continue
            delta = np.array([float(r[f"delta_{a}"]) for a in "xyz"])
            end = np.array([float(r[a]) for a in "xyz"])
            length = np.linalg.norm(delta)
            if not np.isfinite(np.r_[delta, end]).all():
                raise ValueError(f"유효하지 않은 NC 좌표 {label}")
            if length <= 1e-9:
                break
            feed = r["feed_rate_effective"].strip()
            speed = PATH_SPEED if feed.replace(" ", "").upper() == "FMAX" else float(feed) / 60
            if not math.isfinite(speed) or speed <= 0 or not math.isfinite(tolerance) or tolerance <= 0:
                raise ValueError(f"이송 또는 양의 윤곽 공차를 확인할 수 없습니다. NC 블록 {label}")
            vector = delta / length
            axis = np.divide(AXIS_SPEED, np.abs(vector), out=np.full(3, np.inf), where=vector != 0)
            sections[lo, hi].append((section, label, end - delta, end,
                                      min(speed, PATH_SPEED, axis.min()), tolerance))
        if r["cycle_call"] == "1":
            section += 1
    return sections


def kernel(t, width):
    """중심 정렬한 동일 폭 박스 필터 3단의 계단 응답과 적분 보정량을 구한다."""
    x = np.clip(t / width + 1.5, 0, 3)
    u = np.maximum(x[:, None] - np.arange(4), 0)
    weight = np.array(BINOMIAL)
    return (
        (u**3 @ weight) / 6,
        (u**2 @ weight) / (2 * width),
        (u @ weight) / width**2,
        width * (u**4 @ weight) / 24 - np.maximum(t, 0),
    )


def make_pulses(direction, distance, speed, tolerance, width):
    """공차에 맞춘 코너 속도 펄스와 거리 보존 정속 펄스를 구성한다."""
    jump = np.linalg.norm(speed[1:, None] * direction[1:] - speed[:-1, None] * direction[:-1], axis=1)
    lower, upper = np.zeros(len(jump)), np.ones(len(jump))
    for _ in range(28):
        alpha = (lower + upper) / 2
        half = 1.5 * width * (1 - alpha)
        h0 = width * (1.5**4 - 3 * 0.5**4) / 24
        deviation = jump * ((1 - alpha) * kernel(half, width)[3] + alpha * h0)
        ok = deviation <= np.minimum(tolerance[:-1], tolerance[1:])
        lower = np.where(ok, alpha, lower)
        upper = np.where(ok, upper, alpha)
    alpha = lower
    half = 1.5 * width * (1 - alpha)
    left, right = np.r_[0, half], np.r_[half, 0]
    fl, fr = np.r_[0, alpha], np.r_[alpha, 0]
    # 짧은 블록에서는 양쪽 코너 펄스가 차지하는 거리를 줄여 음의 정속 시간을 방지한다.
    occupied = left * fl + right * fr
    shrink = np.minimum(1.0, np.divide(distance / speed, occupied,
                                      out=np.ones_like(distance), where=occupied > 0))
    left, right = left * shrink, right * shrink
    main = np.maximum(0, distance / speed - left * fl - right * fr)
    durations = np.column_stack((left, main, right)).ravel()
    levels = (speed[:, None] * np.column_stack((fl, np.ones(len(speed)), fr))).ravel()
    velocities = np.repeat(direction, 3, axis=0) * levels[:, None]
    boundaries = np.r_[0, np.cumsum(durations.reshape(-1, 3).sum(axis=1))]
    active = durations > 0
    return durations[active], velocities[active], boundaries, int(np.count_nonzero(shrink < 1))


def trajectory(t, edges, velocities, positions, width):
    """펄스열의 연속 FIR 위치·속도·가속도·저크를 해석적으로 평가한다."""
    i = np.searchsorted(edges, t, side="right") - 1
    i = np.clip(i, 0, len(edges) - 1)
    v = velocities[i].copy()
    x = positions[i] + (t - edges[i])[:, None] * v
    a, j = np.zeros_like(v), np.zeros_like(v)
    v[t < 0] = 0
    x[t < 0] = 0
    jumps = np.diff(velocities, axis=0, prepend=np.zeros((1, 3)))
    for edge, step in zip(edges, jumps):
        lo, hi = np.searchsorted(t, [edge - 1.5 * width, edge + 1.5 * width])
        sl = slice(lo, hi)
        dt = t[sl] - edge
        h, dh, ddh, integral = kernel(dt, width)
        v[sl] += (h - (dt >= 0))[:, None] * step
        a[sl] += dh[:, None] * step
        j[sl] += ddh[:, None] * step
        x[sl] += integral[:, None] * step
    return x, v, a, j


def constraint_bounds(edges, velocities, positions, times, width, starts, ends, tolerance, feeds):
    """분할 구간의 베지어 제어점으로 경로 편차와 운동 제약의 보수적 상한을 구한다."""
    knots = np.unique(np.r_[times, (edges[:, None] + width * np.array([-1.5, -.5, .5, 1.5])).ravel()])
    step = np.diff(knots)
    mid = knots[:-1] + step / 2
    x, v, a, j = trajectory(knots, edges, velocities, positions, width)
    xm, _, am, _ = trajectory(mid, edges, velocities, positions, width)
    h = step[:, None]
    p1, p3 = x[:-1] + h * v[:-1] / 4, x[1:] - h * v[1:] / 4
    p2 = (16 * xm - x[:-1] - 4 * p1 - 4 * p3 - x[1:]) / 6
    pc = np.stack((x[:-1], p1, p2, p3, x[1:]), axis=1)
    vc = np.stack((v[:-1], v[:-1] + h * a[:-1] / 3, v[1:] - h * a[1:] / 3, v[1:]), axis=1)
    ac = np.stack((a[:-1], 2 * am - (a[:-1] + a[1:]) / 2, a[1:]), axis=1)
    index = np.clip(np.searchsorted(times, mid, side="right") - 1, 0, len(starts) - 1)
    origin = starts[index, None, :]
    segment = (ends - starts)[index, None, :]
    progress = np.clip(np.sum((pc - origin) * segment, axis=2) / np.sum(segment**2, axis=2), 0, 1)
    deviation = np.linalg.norm(pc - origin - progress[..., None] * segment, axis=2)
    values = {
        "contour_bound_mm": float(deviation.max()),
        "contour_ratio_bound": float((deviation / tolerance[index, None]).max()),
        "axis_speed_ratio_bound": float((np.abs(vc) / AXIS_SPEED).max()),
        "feed_ratio_bound": float((np.linalg.norm(vc, axis=2) / feeds[index, None]).max()),
        "axis_accel_ratio_bound": float(np.abs(ac).max() / AXIS_ACCEL),
        "path_accel_ratio_bound": float(np.linalg.norm(ac, axis=2).max() / PATH_ACCEL),
        "axis_jerk_ratio_bound": float(np.abs(j).max() / AXIS_JERK),
        "path_jerk_ratio_bound": float(np.linalg.norm(j, axis=1).max() / PATH_JERK),
    }
    return values


def estimate_window(blocks, bounds):
    """실측 오차와 독립적으로 공차·운동 제약을 만족하는 궤적 시간 후보를 찾는다."""
    by_label = {block[1]: block for block in blocks}
    if any(n not in by_label for n in bounds) or by_label[bounds[0]][0] != by_label[bounds[1]][0]:
        raise ValueError(f"같은 연속 직선 구간의 시작·종료 블록을 찾지 못했습니다. {bounds}")
    connected = [b for b in blocks if b[0] == by_label[bounds[0]][0]]
    labels = [b[1] for b in connected]
    if any(b <= a for a, b in zip(labels, labels[1:])):
        raise ValueError(f"NC 라벨 순서 또는 중복 오류 {bounds}")
    lo, hi = (labels.index(n) + 1 for n in bounds)
    starts, ends = (np.array([b[i] for b in connected]) for i in (2, 3))
    if not np.allclose(starts[1:], ends[:-1], atol=1e-6, rtol=0):
        raise ValueError(f"NC 직선 경로가 연속적이지 않습니다. {bounds}")
    delta = ends - starts
    distance = np.linalg.norm(delta, axis=1)
    speed, tolerance = (np.array([b[i] for b in connected]) for i in (4, 5))
    direction = delta / distance[:, None]
    starts, ends = starts - starts[0].copy(), ends - starts[0].copy()
    width = max(speed.max() / AXIS_ACCEL, math.sqrt(2 * speed.max() / AXIS_JERK))
    initial_dt, v, raw_boundaries, shortened = make_pulses(direction, distance, speed, tolerance, width)
    scale = 1.0
    measurements = {}
    for _ in range(18):
        dt = initial_dt * scale
        velocities = np.vstack((v / scale, np.zeros((1, 3))))
        edges = np.r_[0, np.cumsum(dt)]
        positions = np.vstack((np.zeros((1, 3)), np.cumsum(velocities[:-1] * dt[:, None], axis=0)))
        times = raw_boundaries * scale
        if not np.allclose(positions[-1], ends[-1], rtol=0, atol=1e-6):
            raise ValueError(f"펄스의 XYZ 이동거리 보존 검사 실패 {bounds}")
        measurements = constraint_bounds(edges, velocities, positions, times, width,
                                         starts, ends, tolerance, speed)
        ratio = max(v for k, v in measurements.items() if k.endswith("_ratio_bound"))
        checked_scale = scale
        if ratio <= 1 + 1e-8:
            if times[lo] < 1.5 * width or times[-1] - times[hi] < 1.5 * width:
                raise ValueError(f"비교 경계까지 필터에 필요한 앞뒤 NC 경로가 부족합니다. {bounds}")
            return {
                "status": "constraints_checked", "ward_candidate_seconds": float(times[hi] - times[lo]),
                "context_nc_blocks": len(labels), "filter_width_seconds": float(width),
                "shortened_corner_pulse_blocks": shortened, "constraint_time_stretch": float(scale),
                **measurements,
            }
        # shortcut: 위반 시 전체 펄스열을 시간 방향으로 늘린다. 제약별 국소 최적화는 별도 단계다.
        scale *= min(2.0, max(1.08, math.sqrt(ratio)))
    return {"status": "constraints_not_satisfied", "ward_candidate_seconds": None,
            "context_nc_blocks": len(labels), "filter_width_seconds": float(width),
            "shortened_corner_pulse_blocks": shortened, "constraint_time_stretch": float(checked_scale),
            **measurements}


def main():
    """독립 FIR 후보와 기존 Bell의 구간별 시간·오차를 CSV로 저장한다."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--bell-run", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--context-blocks", type=int, default=200)
    args = parser.parse_args()
    if args.context_blocks < 1:
        parser.error("--context-blocks는 1 이상이어야 합니다.")
    root = args.project_root
    test = root / "bell/test"
    run = args.bell_run or test / "bell_corner_supplier_v06/corner_1.0" / JOB / "run_001"
    baseline, fallback = load_baseline(run)
    source = root / "analysis" / JOB / "nc data/3축정삭/S23/S23.H_nc_blocks.csv"
    sections = read_sections(source, fallback, args.context_blocks)
    results = []
    for bounds, original in baseline.items():
        print(f"S23.H {bounds[0]}–{bounds[1]} 연속 보간 계산", flush=True)
        context = estimate_window(sections[bounds], bounds)
        actual, bell = (float(original[k]) for k in ("actual_run_seconds", "bell_seconds"))
        candidate = context["ward_candidate_seconds"]
        results.append({
            "work_order": JOB, "program_id": PROGRAM, "cycle_no": original["cycle_no"],
            "start_label": bounds[0], "end_label": bounds[1],
            "actual_seconds": actual, "bell_seconds": bell, "bell_error_seconds": bell - actual,
            "ward_error_seconds": candidate - actual if candidate is not None else None,
            "ward_minus_bell_seconds": candidate - bell if candidate is not None else None,
            **context,
        })
    output = args.output_dir or test / "bell_s23_ward"
    output.mkdir(parents=True, exist_ok=True)
    with (output / "s23_ward_comparison.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)


if __name__ == "__main__":
    main()
