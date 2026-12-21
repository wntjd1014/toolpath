r"""기존 NC 파싱 결과에서 작업번호별 XYZ 이동시간을 추정하고 실측과 비교한다.

작업번호 전체: python code/06_bell/estimate_bell_time.py --work-order 26M2270D_F03
선정 실측 회차에서 관측된 Cycle 9 드웰은 지정 시간으로 합산한다.
여러 작업번호: --work-order 뒤에 작업번호를 공백으로 구분해 입력
명령별 예측시간도 저장: --work-order에 --write-block-details 추가
동일 구간 비교용 블록만 저장: --work-order에 --write-match-blocks --data-root /path/to/data 추가
일부 프로그램만 검증: --program-id "3축정삭/SS44.H" 추가
공정 폴더만 실행: --work-order 26M2270D_F03 --process-folder "B+15 정삭"
저크를 고정한 코너 민감도 실험: --jerk-scale 2.0 --corner-speed-scale 1.1
저크·코너를 고정한 가속도 민감도 실험: --jerk-scale 2.0 --corner-speed-scale 1.25 --acceleration-scale 1.25
출력: 프로젝트의 analysis/bell_test/<작업번호>/run_###/estimate 아래에 비교·통계 CSV 저장
단일 파일 실행: --blocks에 *_nc_blocks.csv 지정. 실측 회차가 없어 드웰은 미확인 처리한다.
--blocks-out으로 이동 전용 상세 출력 가능.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from time import perf_counter

from compare_bell_telemetry import (
    MATCH_BLOCK_DIR, MATCH_BLOCK_FIELDS, collect_match_labels, key as telemetry_key,
    label as telemetry_label, read_selection, resolve_log_dir, rows as csv_rows,
)


ANALYSIS_ROOT = Path(__file__).resolve().parents[2] / "analysis"
BLOCK_SUFFIX = "_nc_blocks.csv"
AXIS_FEED_MM_S = tuple(value / 60 for value in (50000, 35000, 35000))
AXIS_RAPID_MM_S = tuple(value / 60 for value in (50000, 35000, 35000))
AXIS_A = (1200.0,) * 3
AXIS_J = (15000.0,) * 3
PATH_SPEED, PATH_A, PATH_J = 1666.65, 1200.0 * math.sqrt(3), 15000.0
JERK_FACTOR = 10 / math.sqrt(3)
EPS = 1e-9
SPEED_ABS_TOL_MM_S = 1e-4
SPEED_REL_TOL = 1e-5
BLOCK_FIELDS = {
    "file_name", "line_no", "nc_label", "motion_type", "coordinate_frame_id",
    "move_distance_status", "delta_x", "delta_y", "delta_z", "feed_rate_effective",
    "a_commanded", "c_commanded", "cycle_call",
}
STOP_EVENTS = {"PROGRAM_CALL", "CALL_LABEL", "TOOL_CALL", "PLANE", "CYCLE_CALL"}
COMPARISON_FIELDS = (
    "program_id", "actual_run_minutes", "bell_xyz_minutes", "error_minutes",
    "absolute_error_pct", "status", "process_folder", "bell_feed_minutes", "bell_rapid_minutes",
    "event_minutes", "estimated_total_minutes", "dwell_status",
    "planned_segments", "zero_boundary_segments", "zero_boundary_pct",
)
STATISTICS_FIELDS = (
    "scope", "process_folder", "actual_run_minutes_sum", "bell_xyz_minutes_sum",
    "total_error_minutes", "total_error_pct", "mae_minutes", "wape_pct", "mape_pct",
    "compared_count", "program_count", "missing_target_count",
    "event_minutes_sum", "estimated_total_minutes_sum",
    "planned_segments", "zero_boundary_segments", "zero_boundary_pct",
    "selection",
)


@dataclass(frozen=True, slots=True)
class ConstraintScales:
    """민감도 실험에 사용할 기본 제약 대비 배율을 보관한다."""

    corner_speed_scale: float = 1.0
    acceleration_scale: float = 1.0
    jerk_scale: float = 1.0


BASELINE_SCALES = ConstraintScales()


@dataclass(slots=True)
class Segment:
    """같은 방향과 이송 상한을 공유하는 연속 이동 블록을 보관한다."""

    direction: tuple[float, float, float]
    limit: float
    a: float
    j: float
    rapid: bool
    frame: str
    tolerance: float
    stop_before: bool
    length: float = 0.0
    blocks: list[tuple[int, str, float]] | None = None
    match_blocks: list[tuple[int, float, float]] | None = None


def number(value):
    """유한한 수치만 반환하고 공란과 비수치값은 None으로 표시한다."""
    try:
        parsed = float(value)
    except (ValueError, TypeError):
        return None
    return parsed if math.isfinite(parsed) else None


def read_events(path):
    """좌표계·실행 단절 이벤트와 윤곽 공차 변경을 읽는다."""
    events = []
    counts = Counter()
    dwells = []
    header = None
    with path.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        required = {"line_no", "event_type", "raw_text", "m_code", "cycle_call", "dwell_seconds"}
        if missing := required - set(reader.fieldnames or ()):
            raise ValueError(f"이벤트 파일 필수 열 누락: {sorted(missing)}")
        for row in reader:
            kind = row["event_type"]
            if kind in STOP_EVENTS or row["cycle_call"] == "1":
                events.append((int(row["line_no"]), "break", None))
            elif number(row["m_code"]) in (0, 1, 2, 5, 6, 17, 30):
                events.append((int(row["line_no"]), "break", None))
            if kind in {"PROGRAM_CALL", "CALL_LABEL", "TOOL_CALL"} or row["cycle_call"] == "1":
                counts[kind] += 1
            body = row["raw_text"].split(";", 1)[0]
            line = int(row["line_no"])
            label = (row.get("nc_label") or "").strip()
            if (dwell := number(row["dwell_seconds"])) is not None and dwell > 0:
                labels = {label} if label else set()
                if header and header[0] + 1 == line:
                    labels.add(header[1])
                dwells.append((labels, dwell))
            header = (line, label) if label and re.search(r"\bCYCL\s+DEF\s+9\.0\s+DWELL\s+TIME\s*$", body, re.I) else None
            match = re.search(r"\bCYCL\s+DEF\s+32\.1(?=\s|$)(.*)", body, re.I)
            if match:
                value = re.search(r"\bT\s*\+?(\d*\.\d+|\d+)", match[1], re.I)
                events.append((int(row["line_no"]), "tolerance", float(value[1]) if value else None))
    return sorted(events, key=lambda event: event[0]), counts, dwells


def observed_dwell_lines(analysis_root, work_order, programs, selected_keys, *, data_root=None):
    """선정 회차에 유일하게 속하는 양수 가동시간 샘플의 블록 번호를 수집한다."""
    candidates = {}
    for program_id, (_, blocks) in programs.items():
        if program_id not in selected_keys:
            continue
        events = blocks.with_name(blocks.name.removesuffix(BLOCK_SUFFIX) + "_nc_events.csv")
        if events.is_file():
            candidates[program_id] = set().union(*(labels for labels, _ in read_events(events)[2]))
    if not any(candidates.values()):
        return {}
    review = analysis_root / "targets" / "review" / f"target_review_{work_order}.csv"
    details = analysis_root / work_order / "validation" / "program_cycle_details.csv"
    source = (data_root or analysis_root.parent / "data") / work_order / "시계열 data" / "가공"
    samples = list(source.rglob("runtime_samples.csv"))
    if not review.is_file() or not details.is_file() or len(samples) != 1:
        print(f"[{work_order}] 드웰 실행 근거를 찾지 못했습니다.", flush=True)
        return {}
    _, by_file = read_selection(work_order, review, details, programs)
    observed = {(program_id, cycle.number): set()
                for cycles in by_file.values() for cycle in cycles
                if (program_id := normalize_id(cycle.program.name)) in candidates}
    for row in csv_rows(samples[0], "work_order_no", "program_name", "epoch", "program_line", "run_seconds_inc"):
        name = telemetry_key(row["program_name"]).rsplit("/", 1)[-1]
        if name not in by_file or row["work_order_no"].strip() != work_order:
            continue
        label = row["program_line"].strip()
        if (number(row["run_seconds_inc"]) or 0) <= 0:
            continue
        epoch = int(row["epoch"])
        matches = [cycle for cycle in by_file[name] if cycle.start <= epoch <= cycle.end]
        if len(matches) == 1:
            cycle = matches[0]
            program_id = normalize_id(cycle.program.name)
            if label in candidates.get(program_id, ()):
                observed[program_id, cycle.number].add(label)
    by_program = defaultdict(list)
    for (program_id, _), labels in observed.items():
        by_program[program_id].append(labels)
    return by_program


def axis_limit(direction, limits):
    """이동 방향의 모든 축 성분이 축별 한계 이내가 되는 상한을 구한다."""
    return min(limit / abs(component) for component, limit in zip(direction, limits) if component)


def read_segments(path, events, fallback_tolerance, keep_blocks, *, scales=BASELINE_SCALES, match_labels=None,
                  feed_override_percent=100.0):
    """파싱된 직선 블록을 읽고 같은 이송의 연속 직선을 합친다."""
    segments = []
    skipped = Counter()
    program = None
    previous_line = 0
    tolerance, event_index, valid_count = fallback_tolerance, 0, 0
    stop_before = True
    with path.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        if missing := BLOCK_FIELDS - set(reader.fieldnames or ()):
            raise ValueError(f"이동 블록 파일 필수 열 누락: {sorted(missing)}")
        for row in reader:
            program = program or row["file_name"]
            line = int(row["line_no"])
            if line <= previous_line or row["file_name"] != program:
                raise ValueError("한 프로그램의 블록이 파일 행 번호 순으로 정렬되어야 합니다.")
            previous_line = line
            while event_index < len(events) and events[event_index][0] <= line:
                _, kind, value = events[event_index]
                if kind == "break":
                    stop_before = True
                else:
                    tolerance = fallback_tolerance if value is None else value
                event_index += 1

            status = row["move_distance_status"]
            frame = row["coordinate_frame_id"]
            if row["motion_type"] != "L" or not frame or status != "computed":
                skipped[status if status != "computed" else "unsupported_motion_or_frame"] += 1
                stop_before = True
                continue
            if row["a_commanded"] == "1" or row["c_commanded"] == "1":
                skipped["simultaneous_rotary"] += 1
                stop_before = True
                continue
            delta = tuple(number(row[f"delta_{axis}"]) for axis in "xyz")
            if None in delta:
                skipped["invalid_delta"] += 1
                stop_before = True
                continue
            length = math.hypot(*delta)
            if length <= EPS:
                skipped["zero_xyz_distance"] += 1
                continue
            direction = tuple(value / length for value in delta)
            feed = row["feed_rate_effective"].strip()
            rapid = feed.replace(" ", "").upper() == "FMAX"
            feed_value = number(feed)
            if not rapid and (feed_value is None or feed_value <= 0):
                skipped["unresolved_feed"] += 1
                stop_before = True
                continue
            limit = min(PATH_SPEED, axis_limit(direction, AXIS_RAPID_MM_S if rapid else AXIS_FEED_MM_S))
            if not rapid:
                limit = min(limit, (feed_value / 60) * (feed_override_percent / 100))
            a, j = min(PATH_A, axis_limit(direction, AXIS_A)), min(PATH_J, axis_limit(direction, AXIS_J))
            a *= scales.acceleration_scale
            j *= scales.jerk_scale
            prior = segments[-1] if segments else None
            compatible = (
                prior is not None and not stop_before and prior.frame == frame and prior.rapid == rapid
                and prior.tolerance == tolerance and math.isclose(prior.limit, limit, rel_tol=1e-9)
                and math.dist(prior.direction, direction) <= 1e-8
            )
            if not compatible:
                stop_before = stop_before or (prior is not None and prior.frame != frame)
                segments.append(Segment(direction, limit, a, j, rapid, frame, tolerance, stop_before))
            segment = segments[-1]
            start_x = segment.length
            segment.length += length
            if keep_blocks:
                if segment.blocks is None:
                    segment.blocks = []
                segment.blocks.append((line, row["nc_label"], length))
            elif match_labels and (label := telemetry_label(row["nc_label"])) in match_labels:
                if segment.match_blocks is None:
                    segment.match_blocks = []
                segment.match_blocks.append((label, start_x, segment.length))
            valid_count += 1
            stop_before = row["cycle_call"] == "1"
    if not segments:
        raise ValueError("계산 가능한 XYZ 직선 이동이 없습니다.")
    return program, segments, valid_count, dict(skipped)


def bell_time(v0, v1, a, j):
    """가속도·저크 한계를 만족하는 Bell 속도 전환 시간을 구한다."""
    delta = abs(v1 - v0)
    return max(1.875 * delta / a, math.sqrt(JERK_FACTOR * delta / j))


def transition_distance(v0, v1, a, j):
    """Bell 속도 전환 동안 이동하는 거리를 구한다."""
    return (v0 + v1) * 0.5 * bell_time(v0, v1, a, j)


def largest_feasible(low, high, limit, cost, *, speed_tolerance=0.0):
    """거리 제약을 만족하는 하한을 반환하고 속도 탐색은 충분히 수렴하면 끝낸다."""
    if cost(high) <= limit:
        return high
    for _ in range(34):
        width = high - low
        if width <= speed_tolerance and width <= low * SPEED_REL_TOL:
            break
        middle = (low + high) * 0.5
        if cost(middle) <= limit:
            low = middle
        else:
            high = middle
    return low


def corner_cap(left, right, scale=1.0):
    """인접 직선을 공차 안에서 원호로 잇는 가정으로 통과 속도를 추정한다."""
    speed = min(left.limit, right.limit)
    if right.stop_before:
        return 0.0
    # shortcut: 등속 원호의 기하 한계로 통과 속도만 추정한다. 제어기 모델이 있으면 교체한다.
    difference = math.dist(left.direction, right.direction)
    if difference <= 1e-8:
        return speed
    tolerance = min(left.tolerance, right.tolerance)
    sin_half = min(1.0, difference * 0.5)
    cos_half = math.sqrt(max(0.0, 1 - sin_half**2))
    if tolerance <= 0 or cos_half <= EPS:
        return 0.0
    radius = min(
        tolerance * cos_half * (1 + cos_half) / sin_half**2,
        0.5 * min(left.length, right.length) * cos_half / sin_half,
    )
    physical_cap = min(math.sqrt(min(left.a, right.a) * radius),
                       (min(left.j, right.j) * radius**2) ** (1 / 3))
    return min(speed, scale * physical_cap)


def reachable(speed, cap, move):
    """주어진 거리에서 가속하거나 감속해 연결할 수 있는 경계 속도를 구한다."""
    if cap <= speed:
        return cap
    return largest_feasible(
        speed, cap, move.length,
        lambda candidate: transition_distance(speed, candidate, move.a, move.j),
        speed_tolerance=SPEED_ABS_TOL_MM_S,
    )


def boundary_speeds(segments, *, corner_speed_scale=1.0):
    """후방 감속 제약과 전방 가속 제약을 적용한다."""
    speeds = [0.0, *(corner_cap(a, b, corner_speed_scale) for a, b in zip(segments, segments[1:])), 0.0]
    for i in range(len(segments) - 1, -1, -1):
        speeds[i] = reachable(speeds[i + 1], speeds[i], segments[i])
    for i, segment in enumerate(segments):
        speeds[i + 1] = reachable(speeds[i], speeds[i + 1], segment)
    return speeds


def profile(segment, v0, v1):
    """시작·종료 속도를 만족하는 최고속도와 가속·정속·감속 시간을 구한다."""
    if v0 == v1 == 0.0:
        # 대칭 전환거리 L = peak * bell_time(0, peak). 두 제약을 각각 역산한다.
        peak = min(
            segment.limit,
            math.sqrt(segment.length * segment.a / 1.875),
            (segment.length * math.sqrt(segment.j / JERK_FACTOR)) ** (2 / 3),
        )
        ramp = bell_time(0.0, peak, segment.a, segment.j)
        ramp_distance = 0.5 * peak * ramp
        cruise = max(0.0, segment.length - 2 * ramp_distance) / peak
        return peak, ramp, cruise, ramp, ramp_distance, ramp_distance
    minimum_peak = max(v0, v1)
    length = segment.length
    a, j = segment.a, segment.j
    if transition_distance(v0, v1, a, j) > length + EPS:
        raise ValueError("블록 경계 속도를 연결하기에 이동거리가 부족합니다.")
    accel_factor = 1.875 / a
    jerk_factor = JERK_FACTOR / j

    def required_distance(speed):
        """최고속도 후보에 필요한 가속·감속 거리를 계산한다."""
        rise, fall = speed - v0, speed - v1
        return (
            (speed + v0) * 0.5 * max(accel_factor * rise, math.sqrt(jerk_factor * rise))
            + (speed + v1) * 0.5 * max(accel_factor * fall, math.sqrt(jerk_factor * fall))
        )

    peak = segment.limit
    if required_distance(peak) > length:
        # 양쪽 전환의 거리 하한을 이용해 최고속도 탐색 상한을 좁힌다.
        time_bound = length / (minimum_peak + 0.5 * (v0 + v1))
        speed_bound = minimum_peak + min(time_bound / accel_factor, time_bound**2 / jerk_factor)
        high = min(peak, math.nextafter(speed_bound, math.inf))
        peak = largest_feasible(
            minimum_peak, high, length, required_distance,
            speed_tolerance=SPEED_ABS_TOL_MM_S,
        )
    up = bell_time(v0, peak, a, j)
    down = bell_time(peak, v1, a, j)
    up_distance = (v0 + peak) * 0.5 * up
    down_distance = (peak + v1) * 0.5 * down
    cruise = max(0.0, length - up_distance - down_distance) / peak
    return peak, up, cruise, down, up_distance, down_distance


def bell_position_speed(x, start, end, duration):
    """전환 구간 이동거리를 역산해 경과시간과 순간 속도를 구한다."""
    change = end - start

    def distance(u):
        """정규화 시간에서 Bell 속도의 적분값을 반환한다."""
        return duration * (start * u + change * u**4 * (2.5 - 3*u + u*u))

    u = largest_feasible(0.0, 1.0, x, distance)
    return u * duration, start + change * u**3 * (10 - 15*u + 6*u*u)


def time_at_position(x, model, v0, v1):
    """구간 내 누적 위치의 통과 시각과 순간 이송속도를 구한다."""
    peak, up, cruise, down, up_distance, _ = model
    cruise_end = up_distance + peak * cruise
    if up and x < up_distance:
        return bell_position_speed(x, v0, peak, up)
    if not down or x <= cruise_end:
        return up + (x - up_distance) / peak, peak
    t, v = bell_position_speed(x - cruise_end, peak, v1, down)
    return up + cruise + t, v


def write_detail(writer, segment, model, v0, v1, program_elapsed):
    """연속 구간을 원본 블록으로 나눠 시간과 속도를 기록한다."""
    peak, up, cruise, down, up_distance, _ = model
    x, t, v = 0.0, 0.0, v0
    blocks = segment.blocks or ()
    for i, (line, label, length) in enumerate(blocks):
        end_x = x + length
        if i + 1 == len(blocks):
            end_t, end_v = up + cruise + down, v1
        else:
            end_t, end_v = time_at_position(end_x, model, v0, v1)
        block_peak = peak if x <= up_distance <= end_x else max(v, end_v)
        writer.writerow((
            line, label, "rapid" if segment.rapid else "feed", length, segment.limit,
            v, end_v, block_peak, end_t - t, program_elapsed + end_t,
        ))
        x, t, v = end_x, end_t, end_v


def write_match_detail(writer, segment, model, v0, v1, program_elapsed):
    """매칭 가능한 블록의 누적 이동시간과 진입·이탈·최고속도만 저장한다."""
    peak, up, cruise, down, up_distance, _ = model
    for label, start_x, end_x in segment.match_blocks or ():
        entry = time_at_position(start_x, model, v0, v1)[1] if start_x else v0
        if end_x == segment.length:
            end_t, exit_speed = up + cruise + down, v1
        else:
            end_t, exit_speed = time_at_position(end_x, model, v0, v1)
        block_peak = peak if start_x <= up_distance <= end_x else max(entry, exit_speed)
        writer.writerow((label, program_elapsed + end_t, entry, exit_speed, block_peak))


def estimate(segments, output, *, corner_speed_scale=1.0, match_only=False):
    """계획된 속도로 일반 이송·급속 이송 시간을 합산한다."""
    speeds = boundary_speeds(segments, corner_speed_scale=corner_speed_scale)
    totals = {"feed": 0.0, "rapid": 0.0}
    elapsed = 0.0
    zero_boundary_segments = 0
    writer = csv.writer(output) if output is not None else None
    if writer is not None:
        writer.writerow(MATCH_BLOCK_FIELDS if match_only else (
            "line_no", "nc_label", "mode", "distance_mm", "speed_limit_mm_s",
            "entry_mm_s", "exit_mm_s", "peak_mm_s", "bell_seconds", "cumulative_seconds",
        ))
    for i, segment in enumerate(segments):
        v0, v1 = speeds[i:i+2]
        zero_boundary_segments += v0 == v1 == 0.0
        model = profile(segment, v0, v1)
        seconds = sum(model[1:4])
        if writer is not None and not match_only:
            write_detail(writer, segment, model, v0, v1, elapsed)
        elif writer is not None and segment.match_blocks:
            write_match_detail(writer, segment, model, v0, v1, elapsed)
        totals["rapid" if segment.rapid else "feed"] += seconds
        elapsed += seconds
    return totals, elapsed, zero_boundary_segments


def normalize_id(value):
    """공정 경로와 파일명의 구분자, 대소문자, 공백을 정규화한다."""
    parts = (part.strip() for part in value.replace("\\", "/").split("/"))
    return "/".join(part for part in parts if part).casefold()


def read_targets(path, work_order):
    """검토된 실측 Target을 프로그램 ID별로 읽는다."""
    targets = {}
    with path.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        required = {"work_order", "program_id", "program_file", "run_minutes_total"}
        if missing := required - set(reader.fieldnames or ()):
            raise ValueError(f"{path}: 필수 열 누락 {sorted(missing)}")
        for row in reader:
            raw_id = row["program_id"].strip().replace("\\", "/")
            key = normalize_id(raw_id)
            actual = number(row["run_minutes_total"])
            if (row["work_order"].strip().casefold() != work_order.casefold()
                    or "/" not in key or key.rsplit("/", 1)[1] != normalize_id(row["program_file"])
                    or actual is None or actual < 0):
                raise ValueError(f"{path}: {reader.line_num}행 작업번호, 프로그램 ID 또는 실측시간 오류")
            if key in targets:
                raise ValueError(f"{path}: 중복 프로그램 ID {raw_id}")
            targets[key] = raw_id, actual
    return targets


def find_programs(parsed_root):
    """파싱 폴더의 전체 공정 경로와 명령 파일명으로 프로그램을 식별한다."""
    programs = {}
    if not parsed_root.is_dir():
        raise FileNotFoundError(f"NC 파싱 폴더가 없습니다: {parsed_root}")
    for path in sorted(parsed_root.rglob(f"*{BLOCK_SUFFIX}")):
        file_name = path.name.removesuffix(BLOCK_SUFFIX)
        if Path(file_name).stem.casefold() != path.parent.name.casefold():
            raise ValueError(f"파싱 폴더명과 NC 파일명이 일치하지 않습니다: {path}")
        raw_id = (path.parent.parent.relative_to(parsed_root) / file_name).as_posix()
        key = normalize_id(raw_id)
        if key in programs:
            raise ValueError(f"중복 파싱 프로그램 ID {raw_id}: {programs[key][1]}, {path}")
        programs[key] = raw_id, path
    if not programs:
        raise ValueError(f"파싱된 NC 블록 파일이 없습니다: {parsed_root}")
    return programs


def estimate_program(blocks_path, fallback_tolerance, events_path=None, blocks_out=None, *,
                     dwell_observations=(), scales=BASELINE_SCALES, match_labels=None):
    """한 NC 프로그램의 Bell 계산 결과와 제외 내역을 반환한다."""
    if events_path is None:
        if not blocks_path.name.endswith(BLOCK_SUFFIX):
            raise ValueError("파일명이 *_nc_blocks.csv가 아니면 --events를 지정하세요.")
        prefix = blocks_path.name.removesuffix(BLOCK_SUFFIX)
        events_path = blocks_path.with_name(prefix + "_nc_events.csv")
    events, excluded_events, dwells = read_events(events_path)
    # shortcut: 같은 회차의 반복 방문은 한 번으로 계산한다. 방문 단위 로그가 확보되면 구분한다.
    dwell_hits = [sum(bool(labels & observed) for observed in dwell_observations) for labels, _ in dwells]
    event_seconds = math.fsum(duration * hits for (_, duration), hits in zip(dwells, dwell_hits))
    if unconfirmed := sum(hits == 0 for hits in dwell_hits):
        excluded_events["unconfirmed_dwell_definitions"] = unconfirmed
    program, segments, valid_count, skipped = read_segments(
        blocks_path, events, fallback_tolerance, keep_blocks=blocks_out is not None and match_labels is None,
        scales=scales, match_labels=match_labels,
    )
    if blocks_path.name.endswith(BLOCK_SUFFIX) and program.casefold() != blocks_path.name.removesuffix(BLOCK_SUFFIX).casefold():
        raise ValueError(f"파싱 파일명과 내부 프로그램명이 일치하지 않습니다: {blocks_path}")
    if blocks_out:
        with blocks_out.open("x", encoding="utf-8-sig", newline="") as file:
            totals, elapsed, zero_boundary_segments = estimate(
                segments, file, corner_speed_scale=scales.corner_speed_scale, match_only=match_labels is not None,
            )
    else:
        totals, elapsed, zero_boundary_segments = estimate(segments, None, corner_speed_scale=scales.corner_speed_scale)
    return {
        "program_file": program,
        "estimated_xyz_seconds": elapsed,
        "event_seconds": event_seconds,
        "estimated_total_seconds": elapsed + event_seconds,
        "confirmed_dwell_count": sum(dwell_hits),
        "dwell_status": (
            "no_positive_dwell" if not dwells else "no_runtime_evidence" if not dwell_observations
            else "not_observed" if not any(dwell_hits) else "partially_confirmed" if unconfirmed else "confirmed"
        ),
        "numeric_feed_seconds": totals["feed"],
        "rapid_seconds": totals["rapid"],
        "calculated_blocks": valid_count,
        "planned_segments": len(segments),
        "zero_boundary_segments": zero_boundary_segments,
        "zero_boundary_pct": 100 * zero_boundary_segments / len(segments),
        "skipped_blocks": skipped,
        "non_motion_events_not_timed": excluded_events,
    }


def program_comparison(work_order, key, program, target, tolerance, blocks_out=None, *,
                       dwell_observations=(), scales=BASELINE_SCALES, match_labels=None):
    """프로그램 한 건의 예측·실측 시간과 매칭 상태를 만든다."""
    raw_id = (program or target)[0]
    process, file_name = raw_id.rsplit("/", 1) if "/" in raw_id else ("", raw_id)
    row = {
        "work_order": work_order, "program_id": raw_id, "process_folder": process,
        "program_file": file_name, "status": "missing_parsed" if target else "missing_target",
        "bell_xyz_minutes": None, "actual_run_minutes": target[1] if target else None,
        "event_minutes": None, "estimated_total_minutes": None, "dwell_status": "",
        "planned_segments": None, "zero_boundary_segments": None, "zero_boundary_pct": None,
        "error_minutes": None, "absolute_error_minutes": None, "absolute_error_pct": None,
        "bell_feed_minutes": None, "bell_rapid_minutes": None, "calculated_blocks": None,
        "skipped_blocks": "", "non_motion_events_not_timed": "", "note": "",
    }
    if not program:
        return row
    try:
        if blocks_out is not None:
            blocks_out.parent.mkdir(parents=True, exist_ok=True)
        estimate_row = estimate_program(program[1], tolerance, blocks_out=blocks_out,
                                        dwell_observations=dwell_observations, scales=scales,
                                        match_labels=match_labels)
    except (OSError, ValueError, csv.Error) as error:
        if blocks_out is not None:
            blocks_out.unlink(missing_ok=True)
        row.update(status="calculation_failed", note=str(error))
        print(f"  {key}: {error}", flush=True)
        return row
    predicted = estimate_row["estimated_total_seconds"] / 60
    row.update(
        bell_xyz_minutes=estimate_row["estimated_xyz_seconds"] / 60,
        event_minutes=estimate_row["event_seconds"] / 60, estimated_total_minutes=predicted,
        dwell_status=estimate_row["dwell_status"], bell_feed_minutes=estimate_row["numeric_feed_seconds"] / 60,
        bell_rapid_minutes=estimate_row["rapid_seconds"] / 60, calculated_blocks=estimate_row["calculated_blocks"],
        skipped_blocks=json.dumps(estimate_row["skipped_blocks"], ensure_ascii=False),
        non_motion_events_not_timed=json.dumps(estimate_row["non_motion_events_not_timed"], ensure_ascii=False),
        planned_segments=estimate_row["planned_segments"],
        zero_boundary_segments=estimate_row["zero_boundary_segments"],
        zero_boundary_pct=estimate_row["zero_boundary_pct"],
    )
    if target:
        actual = target[1]
        error = predicted - actual
        row.update(status="matched" if actual > 0 else "matched_zero_actual", error_minutes=error,
                   absolute_error_minutes=abs(error), absolute_error_pct=abs(error) / actual * 100 if actual else None)
    return row


def summarize(rows, work_order, scope, process, selection):
    """비교 가능한 프로그램만 사용해 합계, 오차율, 평균 절대 오차를 계산한다."""
    pairs = [row for row in rows if row["error_minutes"] is not None]
    available_bell = [row["bell_xyz_minutes"] for row in rows if row["bell_xyz_minutes"] is not None]
    available_actual = [row["actual_run_minutes"] for row in rows if row["actual_run_minutes"] is not None]
    n = len(pairs)
    actual = math.fsum(row["actual_run_minutes"] for row in pairs) if pairs else None
    predicted = math.fsum(row["bell_xyz_minutes"] for row in pairs) if pairs else None
    error_sum = math.fsum(row["error_minutes"] for row in pairs) if pairs else None
    abs_sum = math.fsum(row["absolute_error_minutes"] for row in pairs) if pairs else None
    ape = [row["absolute_error_pct"] for row in pairs if row["absolute_error_pct"] is not None]
    planned = sum(row["planned_segments"] or 0 for row in rows)
    zero = sum(row["zero_boundary_segments"] or 0 for row in rows)
    return {
        "work_order": work_order, "selection": selection, "scope": scope, "process_folder": process,
        "program_count": len(rows), "compared_count": n,
        "bell_available_count": len(available_bell), "actual_available_count": len(available_actual),
        "missing_target_count": sum(row["status"] == "missing_target" for row in rows),
        "missing_parsed_count": sum(row["status"] == "missing_parsed" for row in rows),
        "calculation_failed_count": sum(row["status"] == "calculation_failed" for row in rows),
        "zero_actual_count": n - len(ape),
        "all_available_bell_xyz_minutes_sum": math.fsum(available_bell) if available_bell else None,
        "all_available_actual_run_minutes_sum": math.fsum(available_actual) if available_actual else None,
        "bell_xyz_minutes_sum": predicted, "actual_run_minutes_sum": actual,
        "event_minutes_sum": math.fsum(row["event_minutes"] for row in pairs) if pairs else None,
        "estimated_total_minutes_sum": math.fsum(row["estimated_total_minutes"] for row in pairs) if pairs else None,
        "planned_segments": planned, "zero_boundary_segments": zero,
        "zero_boundary_pct": 100 * zero / planned if planned else None,
        "total_error_minutes": error_sum, "total_error_pct": error_sum / actual * 100 if actual else None,
        "mae_minutes": abs_sum / n if n else None,
        "mape_pct": math.fsum(ape) / len(ape) if ape else None,
        "wape_pct": abs_sum / actual * 100 if actual else None,
    }


def write_rows(path, rows, fields):
    """분 단위 결과와 오차율을 UTF-8 CSV로 저장한다."""
    with path.open("x", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            values = {field: row[field] for field in fields}
            writer.writerow({key: f"{value:.6f}" if isinstance(value, float) else value
                             for key, value in values.items()})


def publish_estimate(stage, parent):
    """작업번호 내 다음 실행 번호를 확보한 뒤 계산 결과를 게시한다."""
    numbers = (
        int(match[1]) for path in parent.iterdir()
        if (match := re.fullmatch(r"run_([0-9]+)", path.name))
    )
    number = max(numbers, default=0) + 1
    while True:
        run = parent / f"run_{number:03d}"
        try:
            run.mkdir()
        except FileExistsError:
            number += 1
            continue
        try:
            stage.rename(run / "estimate")
        except OSError:
            run.rmdir()
            raise
        return run


def format_duration(seconds):
    """경과 시간과 예상 남은 시간을 시:분:초로 표시한다."""
    hours, remainder = divmod(int(seconds + 0.5), 3600)
    minutes, seconds = divmod(remainder, 60)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}"


def program_weight(program):
    """파싱 CSV 크기를 계산량의 근사치로 사용한다."""
    if program is None:
        return 0
    try:
        return max(1, program[1].stat().st_size)
    except OSError:
        return 1


def run_work_order(analysis_root, output_root, work_order, tolerance, selected_ids, *,
                   write_block_details=False, process_folder=None, scales=BASELINE_SCALES,
                   write_match_blocks=False, data_root=None):
    """작업번호의 프로그램 비교표와 작업번호·공정 통계를 생성한다."""
    started = perf_counter()
    programs = find_programs(analysis_root / work_order / "nc data")
    target_path = analysis_root / "targets" / f"reviewed_program_target_{work_order}.csv"
    targets = read_targets(target_path, work_order)
    keys = set(programs) | set(targets)
    if process_folder is not None:
        prefix = normalize_id(process_folder)
        keys = {key for key in keys if prefix and key.startswith(prefix + "/")}
        if not keys:
            raise ValueError(f"파싱·실측 목록에 없는 공정 폴더: {process_folder}")
    if selected_ids:
        if unknown := selected_ids - keys:
            raise ValueError(f"파싱·실측 목록에 없는 프로그램: {', '.join(sorted(unknown))}")
        keys = selected_ids
    ordered_keys = sorted(keys)
    data_root = data_root or analysis_root.parent / "data"
    match_labels = {}
    if write_match_blocks:
        log_dir = resolve_log_dir(data_root, work_order)
        review = analysis_root / "targets" / "review" / f"target_review_{work_order}.csv"
        details = analysis_root / work_order / "validation" / "program_cycle_details.csv"
        _, cycles = read_selection(work_order, review, details, {k: programs[k] for k in keys if k in programs})
        match_labels = collect_match_labels(log_dir, work_order, cycles)
    dwell_observations = observed_dwell_lines(analysis_root, work_order, programs, keys, data_root=data_root)
    weights = {key: program_weight(programs.get(key)) for key in ordered_keys}
    remaining_weight = sum(weights.values())
    completed_weight = 0
    calculation_seconds = 0.0
    parent = output_root / work_order
    parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=parent) as tmp:
        stage = Path(tmp) / "result"
        stage.mkdir()
        if write_match_blocks:
            (stage / MATCH_BLOCK_DIR).mkdir()
        rows = []
        for i, key in enumerate(ordered_keys, start=1):
            now = perf_counter()
            elapsed = format_duration(now - started)
            eta = "산정 중"
            if not remaining_weight:
                eta = format_duration(0)
            elif completed_weight:
                eta = format_duration(calculation_seconds * remaining_weight / completed_weight)
            print(f"[{work_order}] {i}/{len(keys)} {key} | 경과 {elapsed} | 예상 남은 시간 {eta}", flush=True)
            program = programs.get(key)
            blocks_out = None
            if program and (write_block_details or write_match_blocks):
                folder = MATCH_BLOCK_DIR if write_match_blocks else "block_details"
                blocks_out = stage / folder / f"{program[0]}_bell_blocks.csv"
            row = program_comparison(work_order, key, program, targets.get(key), tolerance, blocks_out,
                                     dwell_observations=dwell_observations.get(key, ()), scales=scales,
                                     match_labels=match_labels.pop(key, frozenset()) if write_match_blocks else None)
            rows.append(row)
            weight = weights[key]
            remaining_weight -= weight
            if row["bell_xyz_minutes"] is not None:
                calculation_seconds += perf_counter() - now
                completed_weight += weight

        groups = defaultdict(list)
        for row in rows:
            groups[row["process_folder"]].append(row)
        selection = "selected_process" if process_folder is not None else (
            "selected_programs" if selected_ids else "full_work_order"
        )
        stats = [summarize(rows, work_order, "work_order", "", selection)]
        stats.extend(summarize(group, work_order, "process", process, selection)
                     for process, group in sorted(groups.items()))
        write_rows(stage / "program_comparison.csv", rows, COMPARISON_FIELDS)
        write_rows(stage / "bell_statistics.csv", stats, STATISTICS_FIELDS)
        settings = {**asdict(scales), "corner_tolerance_fallback_mm": tolerance}
        (stage / "bell_settings.json").write_text(json.dumps(settings, indent=2) + "\n", encoding="utf-8")
        destination = publish_estimate(stage, parent)
    elapsed = format_duration(perf_counter() - started)
    print(f"[{work_order}] compared={stats[0]['compared_count']}/{len(rows)} | "
          f"경과 {elapsed} | 예상 남은 시간 00:00:00 -> {destination}", flush=True)
    return destination


def main():
    """작업번호 일괄 실행과 기존 단일 프로그램 실행을 제공한다."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--work-order", nargs="+", metavar="ID", help="계산할 작업번호")
    source.add_argument("--blocks", type=Path, help="단일 프로그램의 *_nc_blocks.csv")
    parser.add_argument("--analysis-root", type=Path, default=ANALYSIS_ROOT)
    parser.add_argument("--data-root", type=Path, help="작업번호 폴더들이 있는 원본 데이터 경로")
    parser.add_argument("--output-root", type=Path, help="기본값: --analysis-root 아래 bell_test")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--program-id", action="append", help="미리보기할 공정경로/프로그램명, 반복 지정 가능")
    selection.add_argument("--process-folder", help="nc data 기준 공정 폴더 상대경로. 하위 프로그램을 모두 계산")
    parser.add_argument("--events", type=Path, help="단일 프로그램의 이벤트 CSV")
    parser.add_argument("--blocks-out", type=Path, help="단일 프로그램의 상세 블록 CSV")
    output = parser.add_mutually_exclusive_group()
    output.add_argument("--write-block-details", action="store_true",
                        help="작업번호 실행 시 block_details에 프로그램별 상세 블록 CSV 저장")
    output.add_argument("--write-match-blocks", action="store_true",
                        help="작업번호 실행 시 match_blocks에 동일 구간 비교용 블록만 저장")
    parser.add_argument("--corner-tolerance-mm", type=float, default=0.0,
                        help="프로그램 공차가 없거나 리셋된 구간의 기본 공차(mm)")
    parser.add_argument("--corner-speed-scale", type=float, default=1.0, help="코너 통과 속도 배율")
    parser.add_argument("--acceleration-scale", type=float, default=1.0, help="가속도 한계 배율")
    parser.add_argument("--jerk-scale", type=float, default=1.0, help="저크 한계 배율")
    args = parser.parse_args()
    scales = ConstraintScales(args.corner_speed_scale, args.acceleration_scale, args.jerk_scale)
    if any(not math.isfinite(scale) or scale <= 0 for scale in asdict(scales).values()):
        parser.error("제약 배율은 양수인 유한한 수여야 합니다.")
    tolerance = args.corner_tolerance_mm
    if not math.isfinite(tolerance) or tolerance < 0:
        parser.error("--corner-tolerance-mm은 0 이상의 유한한 수여야 합니다.")
    if args.work_order:
        if args.events or args.blocks_out:
            parser.error("--events와 --blocks-out은 --blocks에만 사용합니다.")
        if (args.program_id or args.process_folder is not None) and len(args.work_order) != 1:
            parser.error("--program-id와 --process-folder는 작업번호가 한 개일 때 사용할 수 있습니다.")
        output_root = args.output_root or args.analysis_root / "bell_test"
        for work_order in args.work_order:
            if not re.fullmatch(r"[A-Za-z0-9_-]+", work_order):
                parser.error(f"유효하지 않은 작업번호: {work_order}")
            run_work_order(args.analysis_root, output_root, work_order, tolerance,
                           {normalize_id(value) for value in args.program_id or ()},
                           write_block_details=args.write_block_details, process_folder=args.process_folder,
                           scales=scales, write_match_blocks=args.write_match_blocks, data_root=args.data_root)
        return
    if args.program_id or args.process_folder is not None or args.write_block_details or args.write_match_blocks or args.data_root:
        parser.error("--program-id, --process-folder, --write-block-details, --write-match-blocks, --data-root는 --work-order와 함께 사용합니다.")
    result = estimate_program(args.blocks, tolerance, args.events, args.blocks_out, scales=scales)
    result.update(
        scope="explicit_linear_xyz_motion", feed_override_percent=100,
        estimated_xyz_minutes=result["estimated_xyz_seconds"] / 60,
        corner_tolerance_fallback_mm=tolerance,
        blocks_out=str(args.blocks_out) if args.blocks_out else None,
        **asdict(scales),
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
