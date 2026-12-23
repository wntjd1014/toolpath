r"""4230D의 CALL_LABEL·PLANE STAY 전후 실측을 v06 선정 회차에서 추출한다.

PowerShell: python -B .\code\06_bell\audit_4230_stop_boundaries.py
일부 프로그램: --program-id "3축정삭/S23.H" (실제 정지 판단에는 별도 근거 필요)
출력: bell/test/bell_stop_boundary_audit/26M4230D_F03/
위치는 원본 텔레메트리 좌표로 보존한다. NC 좌표와 수치 비교하지 않는다.
"""

import argparse
from bisect import bisect_right
from collections import defaultdict
import csv
import math
from pathlib import Path
import re
from tempfile import TemporaryDirectory

import compare_bell_telemetry as cmp
import estimate_bell_time as bell
from audit_bell_stop_events import stop_type


JOB = "26M4230D_F03"
ROOT = Path(__file__).resolve().parents[2]
AXES = ("axis_pos_x", "axis_pos_y", "axis_pos_z")
SAMPLE_FIELDS = ("sample_id", "epoch", "program_line", *AXES, "axis_pos_source", "feed_rate", "feed_rate_target")
BOUNDARY_FIELDS = (
    "work_order", "program_id", "event_type", "event_file_line", "event_nc_label", "event_raw_text",
    "before_nc_label", "after_nc_label", "screen_status",
)
OBSERVATION_FIELDS = (
    *BOUNDARY_FIELDS, "cycle_no", "machine_id", "observations", "sample_gap_seconds",
    "xyz_change_mm", "evidence",
    *(f"{side}_{name}" for side in ("before", "event", "after") for name in SAMPLE_FIELDS),
)


def motion_blocks(path):
    """필요한 열만 읽고 Bell의 이동 가능 여부를 행마다 반환한다."""
    fields = ("line_no", "nc_label", "motion_type", "coordinate_frame_id", "move_distance_status",
              "a_commanded", "c_commanded", "delta_x", "delta_y", "delta_z", "feed_rate_effective", "cycle_call")
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream)
        header = next(reader, [])
        if missing := set(fields) - set(header):
            raise ValueError(f"{path}: 필수 열 누락 {sorted(missing)}")
        indices = [header.index(field) for field in fields]
        previous_line = 0
        for row in reader:
            line, label, motion, frame, status, a, c, dx, dy, dz, feed, cycle = (row[i] for i in indices)
            line = int(line)
            if line <= previous_line:
                raise ValueError(f"{path}: NC 파일 행 번호 순서 오류 {line}")
            previous_line = line
            if motion != "L" or not frame or status != "computed" or "1" in (a, c):
                yield line, None, True
                continue
            delta = tuple(bell.number(v) for v in (dx, dy, dz))
            if None in delta:
                yield line, None, True
                continue
            if math.hypot(*delta) <= bell.EPS:
                continue
            speed = bell.number(feed)
            if feed.strip().replace(" ", "").upper() != "FMAX" and (speed is None or speed <= 0):
                yield line, None, True
                continue
            yield line, (cmp.label(label), frame, cycle == "1"), False


def screen_program(program, blocks):
    """인접 유효 이동 사이에서 다른 정지 사유가 없는 이벤트를 선별한다."""
    prefix = blocks.name.removesuffix(bell.BLOCK_SUFFIX)
    path = blocks.with_name(prefix + "_nc_events.csv")
    stops = defaultdict(list)
    candidates = {}
    for row in cmp.rows(path, "line_no", "nc_label", "event_type", "raw_text", "m_code", "cycle_call"):
        reason = stop_type(row)
        if reason is None:
            continue
        line = int(row["line_no"])
        stops[line].append(reason)
        if reason == "CALL_LABEL" or (reason == "PLANE" and re.search(
                r"\bSTAY\b", row["raw_text"].split(";", 1)[0], re.I)):
            candidates[line] = {
                "work_order": JOB, "program_id": program,
                "event_type": reason if reason == "CALL_LABEL" else "PLANE_STAY",
                "event_file_line": line, "event_nc_label": cmp.label(row["nc_label"]),
                "event_raw_text": row["raw_text"], "before_nc_label": None, "after_nc_label": None,
                "screen_status": "no_adjacent_motion_pair",
            }
    if not candidates:
        return []
    stop_lines = sorted(stops)
    last_candidate = max(candidates)
    previous = None
    barrier = False
    for line, motion, blocked in motion_blocks(blocks):
        if blocked:
            barrier = True
            continue
        if previous is not None:
            prev_line, (before, prev_frame, prev_cycle) = previous
            gap = stop_lines[bisect_right(stop_lines, prev_line):bisect_right(stop_lines, line)]
            for event in gap:
                if event not in candidates:
                    continue
                after, frame, _ = motion
                result = candidates[event]
                result.update(before_nc_label=before, after_nc_label=after)
                if len(gap) != 1 or len(stops[event]) != 1 or barrier or prev_cycle:
                    result["screen_status"] = "other_stop_or_unsupported_motion"
                elif frame != prev_frame:
                    result["screen_status"] = "coordinate_frame_changed"
                elif (target := result["event_nc_label"]) is None or before is None or after is None or not before < target < after:
                    result["screen_status"] = "invalid_or_unordered_labels"
                else:
                    result["screen_status"] = "eligible"
        previous = line, motion
        barrier = False
        if line >= last_candidate:
            break
    return list(candidates.values())


def collect_samples(path, by_file, wanted):
    """원본 이송 로그를 한 번 읽어 선정 회차와 관심 NC 라벨의 샘플만 보관한다."""
    result = defaultdict(list)
    fields = ("id", "epoch", "collected_at_epoch_ms", "machine_id", "work_order_no", "program_no",
              "program_lines", *AXES, "axis_pos_source", "feed_rate", "feed_rate_target")
    for row in cmp.rows(path, *fields):
        if row["work_order_no"].strip() != JOB:
            continue
        name = cmp.key(row["program_no"]).rsplit("/", 1)[-1]
        if name not in by_file:
            continue
        epoch = int(row["epoch"])
        hits = [cycle for cycle in by_file[name] if cycle.start <= epoch <= cycle.end]
        if len(hits) != 1:
            continue
        cycle = hits[0]
        program = cmp.key(cycle.program.name)
        label = cmp.label(row["program_lines"])
        if label not in wanted.get(program, ()):
            continue
        sample = {
            "sample_id": row["id"], "epoch": epoch, "program_line": label,
            "axis_pos_source": row["axis_pos_source"],
            **{field: cmp.number(row[field]) for field in (*AXES, "feed_rate", "feed_rate_target")},
        }
        millis = cmp.label(row["collected_at_epoch_ms"])
        result[program, cycle.number, row["machine_id"]].append(
            (millis if millis is not None else epoch * 1000, sample)
        )
    return result


def bracket(samples, before, event, after):
    """같은 회차에서 정확한 앞뒤 라벨이 시각 순서로 나타나는 사례를 찾는다."""
    start, at_event = None, []
    for item in sorted(samples, key=lambda item: item[0]):
        label = item[1]["program_line"]
        if label == before:
            start, at_event = item, []
        elif label == event and start is not None:
            at_event.append(item)
        elif label == after and start is not None:
            if start[0] < item[0]:
                yield start, [sample for t, sample in at_event if start[0] < t < item[0]], item
            start, at_event = None, []


def observations(boundary, samples_by_cycle, max_gap):
    """전후 실측을 기록하고 샘플에서 관측된 상태만 표시한다."""
    program = cmp.key(boundary["program_id"])
    labels = tuple(boundary[k] for k in ("before_nc_label", "event_nc_label", "after_nc_label"))
    for (sample_program, cycle, machine), samples in samples_by_cycle.items():
        if sample_program != program:
            continue
        for (start, before), at_event, (end, after) in bracket(samples, *labels):
            gap = (end - start) / 1000
            zero = next((sample for sample in at_event if sample["feed_rate"] == 0), None)
            event = zero or next(iter(at_event), {})
            positions = tuple(row[k] for row in (before, after) for k in AXES)
            same_source = before["axis_pos_source"] and before["axis_pos_source"] == after["axis_pos_source"]
            distance = math.dist(positions[:3], positions[3:]) if same_source and None not in positions else None
            if gap > max_gap:
                evidence = "sample_gap_too_large"
            elif zero:
                evidence = "zero_feed_sample_at_event"
            elif before["feed_rate"] == 0 or after["feed_rate"] == 0:
                evidence = "zero_feed_sample_near_event"
            elif before["feed_rate"] is None or after["feed_rate"] is None:
                evidence = "feed_unavailable"
            else:
                evidence = "stop_between_samples_unknown"
            yield {
                **boundary, "cycle_no": cycle, "machine_id": machine, "observations": len(at_event),
                "sample_gap_seconds": gap, "xyz_change_mm": distance, "evidence": evidence,
                **{f"{side}_{name}": values.get(name) for side, values in
                   (("before", before), ("event", event), ("after", after)) for name in SAMPLE_FIELDS},
            }


def self_check():
    """앞뒤 라벨의 역순과 동일 시각을 제외하는지 점검한다."""
    samples = [(1, {"program_line": 10}), (2, {"program_line": 11}), (3, {"program_line": 12})]
    assert len(list(bracket(samples, 10, 11, 12))) == 1
    assert not list(bracket(samples, 12, 11, 10))
    assert not list(bracket([(1, r) for _, r in samples], 10, 11, 12))


def main():
    """후보 선별 및 관측 CSV를 작업번호 하위 폴더에 저장한다."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=ROOT)
    parser.add_argument("--log-dir", type=Path)
    parser.add_argument("--review", type=Path, help="v06 선정 회차 검토표")
    parser.add_argument("--cycle-details", type=Path, help="검토표의 회차 번호와 대응하는 상세 CSV")
    parser.add_argument("--program-id", action="append", default=[])
    parser.add_argument("--max-gap-seconds", type=float, default=10.0)
    parser.add_argument("--output-dir", type=Path, help="작업번호 하위 폴더를 만들 상위 경로")
    parser.add_argument("--self-check", action="store_true")
    args = parser.parse_args()
    if args.self_check:
        self_check()
        return
    if not math.isfinite(args.max_gap_seconds) or args.max_gap_seconds <= 0:
        parser.error("--max-gap-seconds는 유한한 양수여야 합니다.")
    root = args.project_root
    analysis = root / "analysis"
    output = (args.output_dir or root / "bell/test/bell_stop_boundary_audit") / JOB
    if output.exists():
        parser.error(f"출력 폴더가 이미 있습니다. {output}")

    programs = bell.find_programs(analysis / JOB / "nc data")
    target_tests = analysis / "target_tests"
    review = args.review or target_tests / "v06" / "review" / f"target_review_{JOB}.csv"
    # v06 검토표의 회차 번호는 v05에서 저장한 회차 상세를 참조한다.
    cycle_details = args.cycle_details or target_tests / "v05" / JOB / "validation" / "program_cycle_details.csv"
    selection, by_file = cmp.read_selection(JOB, review, cycle_details, programs)
    selected = {cmp.key(cycle.program.name) for cycles in by_file.values() for cycle in cycles}
    requested = {cmp.key(name) for name in args.program_id}
    if unknown := requested - selected:
        reasons = [f"{key} ({selection[key].status})" if key in selection else key for key in sorted(unknown)]
        parser.error(f"v06 선정 회차 연결 실패: {', '.join(reasons)}")

    boundaries = []
    wanted = defaultdict(set)
    for key in sorted(requested or selected):
        name, blocks = programs[key]
        print(f"[{JOB}] 경계 선별 {name}", flush=True)
        found = screen_program(name, blocks)
        boundaries.extend(found)
        for boundary in found:
            if boundary["screen_status"] == "eligible":
                wanted[key].update(boundary[field] for field in
                                   ("before_nc_label", "event_nc_label", "after_nc_label"))
    samples = {}
    if wanted:
        log_dir = args.log_dir or cmp.resolve_log_dir(root / "data", JOB)
        samples = collect_samples(log_dir / "machining_telemetry.csv", by_file, wanted)
    results = []
    for boundary in boundaries:
        if boundary["screen_status"] != "eligible":
            continue
        matched = list(observations(boundary, samples, args.max_gap_seconds))
        if matched:
            results.extend(matched)
        else:
            row = dict.fromkeys(OBSERVATION_FIELDS)
            row.update(boundary, evidence="no_bracketing_samples")
            results.append(row)

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        stage = Path(temp) / "result"
        stage.mkdir()
        bell.write_rows(stage / "stop_boundary_candidates.csv", boundaries, BOUNDARY_FIELDS)
        bell.write_rows(stage / "stop_boundary_observations.csv", results, OBSERVATION_FIELDS)
        stage.rename(output)
    print(output, flush=True)


if __name__ == "__main__":
    main()
