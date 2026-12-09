# 실행 명령 (CMD)
# python -B "D:\toolpath\code\03_build\build_automatic_target_review.py" --work-order 26M3210D_F03
# 기본 출력에 파일이 있으면 --output-dir에 새 리뷰 폴더를 지정합니다.

r"""Build review CSVs and Model 1 targets from saved cycle details and runtime samples.

CMD (project root): python -B code/03_build/build_automatic_target_review.py
Use --work-order for a single job. Review and training CSVs go into sibling folders.
"""

from __future__ import annotations

import argparse
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
import csv
from dataclasses import dataclass
from itertools import pairwise
import math
import mmap
from pathlib import Path
import re
import runpy
import sys
from tempfile import NamedTemporaryFile
from typing import NamedTuple


CODE_ROOT = Path(__file__).resolve().parents[1]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from common.paths import ANALYSIS_DIR_NAME, WORK_ROOT  # noqa: E402
from common.process_mapping import nc_tool_calls  # noqa: E402


REVIEW_FIELDS = ("work_order", "program_id", "status", "selected_cycles", "selection_method",
                 "target_run_seconds", "reason")
REVIEW_PREFIX = "target_review_"
TARGET_PREFIX = "reviewed_program_target_"
TARGET_FIELDS = ("work_order", "program_id", "program_file", "run_minutes_total")
LABEL = re.compile(rb"(?m)^[ \t]*(\d+)[ \t]+([^\r\n]*)")
BODY_END = re.compile(rb"(?:3D_end|2Ddrill_end)\.txt", re.I)
SAFE_END = re.compile(rb"(?:safePosition[\\/]sP_end|sP_end\.txt)", re.I)
MOVE = re.compile(rb"^(?:L|LP|C|CC|CR|CT|CP)\s+.*?(?<![A-Z])[XYZ][+-]?(?:\d|Q)", re.I)
RAPID = re.compile(rb"\bF\s*MAX\b", re.I)
DRILL = re.compile(rb"\bM99\b|^CYCL\s+CALL\b", re.I)
RETURN_MOVE = re.compile(rb"^L\s+.*\bF\s*MAX\b.*|^PLANE\s+RESET\b", re.I)
TAIL_CONTROL = re.compile(rb"^(?:M(?:5|9|30)\b|END\s+PGM\b)", re.I)
DWELL_HEADER = re.compile(rb"^CYCL\s+DEF\s+9\.0\s+DWELL\s+TIME\b", re.I)
DWELL_VALUE = re.compile(rb"^CYCL\s+DEF\s+9\.1\s+DWELL\s*(\d+(?:\.\d+)?)", re.I)
NORMAL_COVERAGE = 95.0
MAX_SHORT_BLOCKS = 39
MAX_MISSING_TAIL = 2
LOCAL_WINDOW_SECONDS = 300
REFERENCE_SAMPLE_SECONDS = 3
# Upper feed sentinel observed on the MAX3 bundles. It only filters candidate cutting samples.
RAPID_FEED = 50793.5


class Sample(NamedTuple):
    """One ordered runtime reading, including the time attributed to its label."""

    epoch: int
    id: int
    line: int
    seconds: float
    interval_seconds: float
    feed: float
    tool: str
    machine: str
    running: bool


@dataclass
class ProgramEnd:
    """NC evidence for distinguishing body motion, return moves and programmed dwell."""

    body_end: int | None
    last_cut: int | None
    safe: set[int]
    end_reset: set[int]
    dwell: set[int]
    closing: set[int]
    numbered: set[int]


@dataclass
class Candidate:
    """A possible representative cycle and its recorded judgment."""

    numbers: list[str]
    seconds: float
    reason: str
    return_quality: int
    raw_seconds: float
    terminal_return: bool


def num(row, key):
    """Read a numeric field, using zero for an empty observation."""
    return float(row.get(key) or 0)


def read_nc_end(path: Path) -> ProgramEnd:
    """Identify the verified end templates and the commands within them."""
    with path.open("rb") as source:
        head = source.read(8192)
        if len(head) == 8192:
            source.seek(max(0, path.stat().st_size - 262144))
            tail = source.read()
        else:
            tail = head
    blocks = {int(m[1]): m[2].strip() for m in LABEL.finditer(tail)}
    body_end = max((n for n, command in blocks.items() if BODY_END.search(command) and command.startswith(b";")), default=None)
    last_cut = max((n for n, command in blocks.items() if body_end is not None and n < body_end
                    and (DRILL.search(command.split(b";", 1)[0]) or (MOVE.search(command) and not RAPID.search(command)))),
                   default=None)
    safe_marker = max((n for n, command in blocks.items() if SAFE_END.search(command) and command.startswith(b";")), default=None)
    safe, dwell, closing = set(), set(), set()
    preceding_dwell = None
    for n, raw in blocks.items():
        command = raw.split(b";", 1)[0].strip()
        if not command or TAIL_CONTROL.match(command):
            closing.add(n)
        if safe_marker is not None and n > safe_marker and RETURN_MOVE.match(command):
            safe.add(n)
        if DWELL_HEADER.match(command):
            preceding_dwell = n
            continue
        if (value := DWELL_VALUE.match(command)) and float(value[1]) > 0:
            dwell.add(n)
            if preceding_dwell is not None:
                dwell.add(preceding_dwell)
        preceding_dwell = None
    resets = {int(m[1]) for m in LABEL.finditer(head) if m[2].strip().upper().startswith(b"PLANE RESET")}
    return ProgramEnd(body_end, last_cut, safe, resets, dwell, closing, set(blocks))


def read_runtime(path: Path, groups):
    """Load the relevant program samples once and index each chronological trace."""
    names = {rows[0]["program_file"].casefold() for rows in groups.values()}
    by_file = defaultdict(list)
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        required = {"id", "epoch", "program_name", "program_line", "run_seconds_inc", "delta_seconds",
                    "feed_actual", "tool_no", "machine_id", "state"}
        if not required.issubset(reader.fieldnames or ()):
            raise ValueError(f"{path}: 필수 시계열 열 누락 {required - set(reader.fieldnames or ())}")
        for row in reader:
            name = row["program_name"].replace("\\", "/").rsplit("/", 1)[-1].casefold()
            if name in names:
                by_file[name].append(Sample(int(row["epoch"]), int(row["id"]), int(row["program_line"] or -1),
                                            num(row, "run_seconds_inc"), num(row, "delta_seconds"),
                                            num(row, "feed_actual"), row["tool_no"],
                                            row["machine_id"], row["state"].upper() == "RUNNING"))
    return {name: (sorted(samples), sorted(s.epoch for s in samples)) for name, samples in by_file.items()}


def read_terminal_returns(path: Path, work_order: str):
    """Read explicitly excluded terminal return times by program and cycle."""
    if not path.is_file():
        return {}
    returns = defaultdict(float)
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        fields = {"work_order", "program_id", "cycle_no", "exclusion_reason", "excluded_from_target", "segment_run_seconds"}
        missing = fields - set(reader.fieldnames or ())
        if missing:
            raise ValueError(f"{path}: 필수 이벤트 열 누락 {sorted(missing)}")
        for row in reader:
            if (row["work_order"] == work_order and row["exclusion_reason"] == "terminal_plane_reset"
                    and row["excluded_from_target"].casefold() == "true"):
                returns[row["program_id"].casefold(), row["cycle_no"]] += num(row, "segment_run_seconds")
    return returns


def cycle_samples(row, indexed):
    """Slice by the saved cycle's timestamps and observed boundary labels."""
    samples, epochs = indexed.get(row["program_file"].casefold(), ([], []))
    start, end = int(row["start_epoch"]), int(row["end_epoch"])
    first, last = int(num(row, "start_line")), int(num(row, "last_line"))
    subset = samples[bisect_left(epochs, start):bisect_right(epochs, end)]
    left = next((i for i, s in enumerate(subset) if s.epoch == start and s.line == first), 0)
    right = next((i + 1 for i in range(len(subset) - 1, -1, -1)
                  if subset[i].epoch == end and subset[i].line == last), len(subset))
    return subset[left:right]


def normal(sample: Sample) -> bool:
    """Screen for observed motion at a positive, non-rapid feed."""
    return sample.running and 0 < sample.feed < RAPID_FEED and sample.tool not in ("", "0")


def moving_pairs(samples, body, last_cut, *, check_credited_motion=False):
    """Return forward observations at normal feed on one machine and tool."""
    observations = {sample.epoch: sample for sample in samples}
    credited = ({(sample.epoch, sample.line, sample.tool, sample.machine) for sample in samples if sample.seconds > 0}
                if check_credited_motion else set())
    return [(a, b) for a, b in pairwise(observations.values())
            if (b.epoch - a.epoch <= REFERENCE_SAMPLE_SECONDS
                or (check_credited_motion and (b.epoch, a.line, a.tool, a.machine) in credited))
            and normal(a) and normal(b)
            and a.tool == b.tool and a.machine == b.machine and body <= a.line < b.line <= last_cut]


def jump_without_observed_machining(row, samples, machining_end):
    """Flag a near-total jump when machining after it or prior body completion is unobserved."""
    body = int(num(row, "body_start_label"))
    end = int(num(row, "nc_last_line"))
    if not 0 < body < end:
        return False

    def covers_body(first, last):
        """Measure what share of the NC body one recorded change skipped across."""
        covered = min(last.line, end) - max(first.line, body)
        return 100 * covered >= NORMAL_COVERAGE * (end - body)

    observed = (sample for sample in samples if sample.line >= 0)
    jumps = [(a, b) for a, b in pairwise(observed) if a.machine == b.machine
             and 0 <= b.epoch - a.epoch <= REFERENCE_SAMPLE_SECONDS and covers_body(a, b)]
    if not jumps:
        return False
    machining = [(a, b) for a, b in moving_pairs(samples, body, end, check_credited_motion=True)
                 if not covers_body(a, b)]
    for first, last in jumps:
        resumed_after_jump = any(a >= last for a, _ in machining)
        # The terminal marker can fall between observations after the final machining block.
        finished_before_jump = (machining_end is not None and any(b <= first for _, b in machining)
                                and any(s <= first and s.line >= machining_end for s in samples))
        if not (resumed_after_jump or finished_before_jump):
            return True
    return False


def block_positions(path: Path, labels):
    """Map selected labels onto numbered block order so gaps do not inflate distance."""
    result = {}
    with path.open("rb") as source, mmap.mmap(source.fileno(), 0, access=mmap.ACCESS_READ) as data:
        for ordinal, match in enumerate(LABEL.finditer(data)):
            number = int(match[1])
            if number in labels:
                result[number] = ordinal
            if len(result) == len(labels):
                break
    return result


def percentile(values, fraction):
    """Return the nearest-rank percentile for nonempty observations."""
    ordered = sorted(values)
    return ordered[math.ceil(len(ordered) * fraction) - 1]


def rapid_crossing(samples, positions, lower, upper, first_machining):
    """Return rapid observations across the stop window and their largest sample gap."""
    start_line = None
    previous_epoch = None
    max_gap_seconds = 0
    for sample in samples:
        if sample >= first_machining:
            break
        if (sample.machine != first_machining.machine or sample.tool != first_machining.tool
                or not sample.running or sample.feed != RAPID_FEED):
            start_line = previous_epoch = None
            continue
        if start_line is not None and previous_epoch is not None:
            max_gap_seconds = max(max_gap_seconds, sample.epoch - previous_epoch)
        previous_epoch = sample.epoch
        position = positions.get(sample.line)
        if position is None:
            continue
        if position < lower:
            start_line = sample.line
            max_gap_seconds = 0
        elif position > upper and start_line is not None:
            return start_line, sample.line, max_gap_seconds
    return None


def resumed(from_row, before, after, intervening, path, nc, search_ratio):
    """Return a confirmed or unresolved resume when the traces show a plausible connection."""
    body, stop = int(num(from_row, "body_start_label")), int(num(from_row, "last_line"))
    if not before or not after or not nc.last_cut or not body <= stop < nc.last_cut:
        return None
    if before[-1].machine != after[0].machine:
        return None
    previous = moving_pairs([s for s in before if s.epoch >= before[-1].epoch - LOCAL_WINDOW_SECONDS], body, nc.last_cut)
    if not previous:
        # Revisiting an approach line does not by itself establish earlier machining.
        return None
    following = moving_pairs(after, body, nc.last_cut, check_credited_motion=True)
    tool = previous[-1][0].tool
    exact = next((s for s in after if s.line == stop and s.tool == tool and s.machine == before[-1].machine), None)
    exact_followed_by_motion = exact and any(
        s.epoch >= exact.epoch and s.tool == tool and s.machine == exact.machine and s.line > stop and normal(s)
        for s in after
    )
    if not following:
        if exact_followed_by_motion:
            return False, f"중단 {stop}번 재도달 후 가공이 관측됐으나 진행률을 계산할 연속 가공 샘플 부족"
        return None
    if any(moving_pairs(trace, body, nc.last_cut, check_credited_motion=True) for trace in intervening):
        if exact_followed_by_motion:
            return False, f"중단 {stop}번 재도달이 관측됐으나 사이 구간에도 본체 가공이 있어 합산 판단 필요"
        return None
    labels = {s.line for pair in (*previous, *following) for s in pair}
    labels.update(s.line for s in after if s.line >= 0 and (body <= s.line <= nc.last_cut or s.feed == RAPID_FEED))
    labels.add(stop)
    labels.add(after[0].line)
    pos = block_positions(path, labels)
    if stop not in pos:
        return None
    rates = [(pos[b.line] - pos[a.line]) / (b.epoch - a.epoch) for a, b in previous
             if a.tool == tool and a.line in pos and b.line in pos]
    rates = [rate for rate in rates if rate > 0]
    if not rates:
        if exact_followed_by_motion:
            return False, f"중단 {stop}번 재도달 후 가공이 관측됐으나 비교할 NC 블록 진행량 미확인"
        return None
    typical = percentile(rates, .5)
    tolerance_rate = percentile(rates, .9)
    midpoint = pos[stop]
    first_position = pos.get(after[0].line)
    first_machining = next((a for a, _ in following if a.machine == before[-1].machine), None)
    unresolved = ""
    for a, b in following:
        if a.tool != tool or a.machine != before[-1].machine or a.line not in pos or b.line not in pos:
            continue
        distance = math.ceil(tolerance_rate * min(b.epoch - a.epoch, REFERENCE_SAMPLE_SECONDS))
        if a == first_machining and pos[a.line] > midpoint + distance:
            crossing = rapid_crossing(after, pos, midpoint - distance, midpoint + distance, a)
            if crossing is not None:
                start, end, max_gap_seconds = crossing
                stop_window = f"중단 {stop}번(허용 ±{distance}블록)"
                if max_gap_seconds > REFERENCE_SAMPLE_SECONDS:
                    evidence = (f"{stop_window} 양쪽 {start}·{end}번에서 급이송 관측. "
                                f"샘플 최대 간격 {max_gap_seconds}초로 급이송 연속성 미확인")
                else:
                    evidence = f"{stop_window}을 {start}→{end}번 급이송으로 건너뜀"
                return False, f"{evidence}. 정상 이송 전진은 {a.line}번부터 관측돼 중간 가공 미확인"
        near = abs(pos[a.line] - midpoint) <= distance
        progress = pos[b.line] > midpoint
        if not near and progress:
            break
        if not (near and progress):
            continue
        contact = exact if exact and exact.epoch <= b.epoch else a
        elapsed = contact.epoch - after[0].epoch
        within_at_start = first_position is not None and abs(first_position - midpoint) <= distance
        search_blocks = abs(pos[contact.line] - first_position) if first_position is not None else 0
        observed_ratio = search_blocks / max(elapsed, 1) / typical
        # Earlier normal motion well before this local window suggests a restart or a separate pass.
        past_cut = [p for p in following if p[1].epoch < contact.epoch and p[0].line in pos
                    and pos[p[0].line] < midpoint - distance]
        if len(past_cut) >= 2:
            return None
        evidence = f"중단 {stop}번, 재개 가공 {a.line}번, 위치 허용 {distance}블록, 검색 진행률 {observed_ratio:.1f}배"
        if len(rates) < 10 and exact is None:
            return False, f"{evidence}. 위치 허용 범위를 확정할 샘플 부족"
        if not within_at_start and observed_ratio < search_ratio:
            if first_position is not None and observed_ratio <= 1:
                return None
            unresolved = f"{evidence}. 설정한 {search_ratio:g}배 기준 미달"
            continue
        return True, evidence
    if unresolved:
        return False, unresolved
    if exact_followed_by_motion:
        distance = math.ceil(tolerance_rate * REFERENCE_SAMPLE_SECONDS)
        earlier_cut = [p for p in following if p[1].epoch < exact.epoch and p[0].line in pos
                       and pos[p[0].line] < midpoint - distance]
        if len(earlier_cut) >= 2:
            return None
        return False, f"중단 {stop}번 재도달이 관측됐으나 허용 범위 안의 가공 재개 위치 미확인"
    return None


def ending_seconds(row, samples, nc):
    """Deduct intervals whose start and end observations are both in the return phase."""
    base, raw = num(row, "run_seconds"), num(row, "raw_run_seconds")
    if num(row, "excluded_run_seconds") > 0:
        # Saved details already exclude a return. Without matching intervals, a second deduction can overlap it.
        return base, 0.0, 2, 0.0
    if not samples or nc.body_end is None or round(sum(s.seconds for s in samples)) != raw:
        return base, 0.0, 0, 0.0
    tail = False
    safe_seconds = uncertain_seconds = 0.0
    saw_return = previous_was_return = False
    confirmed_lines = set()
    previous = None
    for sample in samples:
        tail = tail or sample.line >= nc.body_end
        is_return = sample.line in nc.safe or (tail and sample.line in nc.end_reset)
        if is_return and sample.seconds > 0:
            saw_return = True
            interval_stays_in_return = (
                previous_was_return and previous.machine == sample.machine
                and 0 < sample.seconds <= sample.interval_seconds <= REFERENCE_SAMPLE_SECONDS
                and sample.epoch - previous.epoch == sample.interval_seconds
            )
            if interval_stays_in_return:
                safe_seconds += sample.seconds
                confirmed_lines.add(sample.line)
            else:
                uncertain_seconds += sample.seconds
        previous, previous_was_return = sample, is_return
    complete_return = not uncertain_seconds and max(nc.safe, default=0) in confirmed_lines
    quality = 2 if complete_return else int(saw_return)
    return max(0.0, base - safe_seconds), safe_seconds, quality, uncertain_seconds


def baseline_valid(row):
    """Apply the existing 95% eligibility rule to a saved detail row."""
    end, start, last = (num(row, key) for key in ("nc_last_line", "start_line", "last_line"))
    if not row["process_folder"] or end <= 0 or num(row, "run_seconds") <= 0 or row.get("review_reason") == "resume_uncertain":
        return False
    if row.get("body_start_label"):
        body = num(row, "body_start_label")
        if not 0 <= body <= end:
            return False
        observed = max(0, min(last, end) - max(start, body) + 1)
        return 100 * observed >= NORMAL_COVERAGE * (end - body + 1)
    return 100 * (last - start) >= NORMAL_COVERAGE * end and 100 * last >= NORMAL_COVERAGE * end


def short_exception(row, samples, nc):
    """Allow a short body whose missing labels are strictly trailing safe commands."""
    body, last, end = (int(num(row, key)) for key in ("body_start_label", "last_line", "nc_last_line"))
    missing = {n for n in nc.numbered if last < n <= end}
    return (0 < body <= end and end - body + 1 <= MAX_SHORT_BLOCKS
            and 0 < end - last <= MAX_MISSING_TAIL and missing == set(range(last + 1, end + 1))
            and missing <= nc.safe | nc.closing and 0 < num(row, "start_line") <= body
            and nc.last_cut is not None and any(s.line == nc.last_cut for s in samples)
            and any(body <= s.line < nc.last_cut and s.seconds > 0 for s in samples))


def dominant_body_tool(samples, body_start, body_end):
    """Return the unique tool with the most observed run time in the NC body."""
    if not 0 < body_start <= body_end:
        return None
    seconds_by_tool = Counter()
    for sample in samples:
        tool = sample.tool.strip()
        if (tool.isdecimal() and int(tool) > 0 and sample.running and sample.seconds > 0
                and body_start <= sample.line <= body_end):
            seconds_by_tool[int(tool)] += sample.seconds
    ranked = seconds_by_tool.most_common(2)
    if not ranked or (len(ranked) == 2 and ranked[0][1] == ranked[1][1]):
        return None
    return ranked[0][0]


def review_program(job, rows, indexed, nc_root, ratio, *, terminal_returns=None):
    """Apply the five review judgments to one mapped program's saved segments."""
    key = rows[0]["program_id"]
    result = dict.fromkeys(REVIEW_FIELDS, "")
    result.update(work_order=job, program_id=key, status="excluded")
    if not rows[0]["process_folder"]:
        return dict(result, reason="공정 매핑 미확정")
    path = nc_root / key
    if not path.is_file():
        return dict(result, reason="원본 NC 파일 확인 필요")
    nc = read_nc_end(path)
    rows = sorted(rows, key=lambda row: int(row["cycle_no"]))
    by_cycle = {row["cycle_no"]: row for row in rows}
    traces = [cycle_samples(row, indexed) for row in rows]
    active = [(i, row) for i, row in enumerate(rows) if num(row, "run_seconds") > 0 and row.get("preparation_only") != "True"]
    jumped = {i for i, row in active
              if jump_without_observed_machining(row, traces[i], nc.last_cut or nc.body_end)}
    candidates = []
    consumed = set()
    unresolved_resumes = {}
    review_reasons = []
    for i, row in active:
        if i in consumed:
            continue
        if i in jumped:
            review_reasons.append(f"{row['cycle_no']}번 큰 라인 점프 이후 본체 가공 증거 부족")
            continue
        if i in unresolved_resumes:
            review_reasons.append(unresolved_resumes[i])
            continue
        trace = traces[i]
        seconds, safe, quality, uncertain_return = ending_seconds(row, trace, nc)
        coverage = num(row, "body_observed_line_span_percent")
        last = int(num(row, "last_line"))
        body = int(num(row, "body_start_label"))
        numbers = [row["cycle_no"]]
        reasons = []
        selected = baseline_valid(row)
        linked = False
        if selected and i and nc.body_end is not None:
            previous = rows[i - 1]
            preceding_end = num(previous, "last_line")
            if num(previous, "run_seconds") > 0 and preceding_end >= nc.body_end and last >= nc.body_end:
                if num(row, "start_line") < body and not moving_pairs(trace, body, nc.last_cut or nc.body_end):
                    continue
        if 0 < body <= last and nc.last_cut is not None and last < nc.last_cut:
            for j, later in active:
                if j <= i or j in consumed or j in jumped or num(later, "last_line") <= last:
                    continue
                if num(later, "last_line") < nc.last_cut and not baseline_valid(later):
                    continue
                resume = resumed(row, trace, traces[j], traces[i + 1:j], path, nc, ratio)
                if resume is not None:
                    confirmed, evidence = resume
                    linked_numbers = f"{row['cycle_no']}·{later['cycle_no']}번"
                    if not confirmed:
                        unresolved_resumes.setdefault(j, f"{linked_numbers} 재개 합산 검토 필요. {evidence}")
                        continue
                    later_seconds, later_safe, later_quality, later_uncertain = ending_seconds(later, traces[j], nc)
                    combined_span = (min(int(num(later, "last_line")), int(num(row, "nc_last_line")))
                                     - max(body, int(num(row, "start_line"))) + 1)
                    total_span = int(num(row, "nc_last_line")) - body + 1
                    if total_span <= 0 or 100 * combined_span / total_span < NORMAL_COVERAGE:
                        unresolved_resumes.setdefault(j, f"{linked_numbers} 재개 합산 검토 필요. 합산 후 관측 범위 95% 미만")
                        continue
                    selected = linked = True
                    seconds += later_seconds
                    uncertain_return += later_uncertain
                    if later_safe or num(later, "excluded_run_seconds"):
                        reasons.append(f"재개 구간의 종료 복귀 {max(later_safe, num(later, 'excluded_run_seconds')):g}초 제외")
                    quality = max(quality, later_quality)
                    numbers.append(later["cycle_no"])
                    consumed.add(j)
                    last = int(num(later, "last_line"))
                    reasons.append(f"중단 후 재개 합산({evidence}). 사이 별도 준비·정지·검색 시간 제외")
                    break
        if not selected and row.get("review_reason") == "resume_uncertain":
            review_reasons.append(f"{row['cycle_no']}번 재개 증거 추가 확인 필요")
            continue
        if not selected and short_exception(row, trace, nc):
            selected = True
            reasons.append("짧은 프로그램 95% 미달 예외. 마지막 가공 명령 관측, 미관측 끝부분은 복귀·종료")
        if not selected:
            continue
        if not linked and i + 1 < len(rows) and nc.body_end is not None and nc.last_cut is not None:
            next_row, next_trace = rows[i + 1], traces[i + 1]
            if next_trace and trace and next_trace[0].machine == trace[-1].machine and round(sum(s.seconds for s in next_trace)) == num(next_row, "raw_run_seconds"):
                dwell = sum(s.seconds for s in next_trace if s.line in nc.dwell and s.line > nc.body_end)
                tail_only = (last >= nc.last_cut or coverage >= NORMAL_COVERAGE) and any(s.line in nc.safe for s in next_trace)
                if dwell > 0 and tail_only and not moving_pairs(next_trace, body, nc.last_cut):
                    seconds += dwell
                    numbers.append(next_row["cycle_no"])
                    consumed.add(i + 1)
                    last = int(num(next_row, "last_line"))
                    reasons.append(f"별도 종료 구간에서 NC 지정 대기 실측 {dwell:g}초만 포함")
        if safe or num(row, "excluded_run_seconds"):
            reasons.append(f"식별된 종료 복귀 {max(safe, num(row, 'excluded_run_seconds')):g}초 제외")
        if uncertain_return:
            reasons.append(f"종료 복귀로 확정할 수 없는 {uncertain_return:g}초는 차감하지 않고 검토 필요")
        elif quality == 1:
            reasons.append("종료 복귀 전체 시간 확인 불가")
        if nc.last_cut is not None and last < nc.last_cut:
            reasons.append("완료 미확인")
        if not reasons:
            reasons.append(f"유효 회차. 본체 관측 범위 {coverage:.4f}%")
        if round(seconds) > 0:
            raw_seconds = sum(num(by_cycle[number], "raw_run_seconds") for number in numbers)
            event_seconds = (terminal_returns or {}).get((key.casefold(), numbers[-1]), 0)
            terminal_return = 0 < round(event_seconds) == num(by_cycle[numbers[-1]], "excluded_run_seconds")
            candidates.append(Candidate(numbers, seconds, ". ".join(reasons), quality, raw_seconds, terminal_return))
    if not candidates:
        result.update(status="pending" if review_reasons else "excluded",
                      reason=". ".join(review_reasons) if review_reasons else "유효 가공 회차 없음")
        return result

    matching_tools = {}
    # 중단·재개 및 종료 대기를 합산한 후보는 기존 선정 규칙을 적용한다.
    if len(candidates) >= 2 and all(len(candidate.numbers) == 1 for candidate in candidates):
        expected_tools = nc_tool_calls(path.read_text(encoding="utf-8-sig", errors="replace"))
        if expected_tools and (body_end := nc.last_cut or nc.body_end):
            traces_by_cycle = {row["cycle_no"]: trace for row, trace in zip(rows, traces)}
            for candidate in candidates:
                cycle_no = candidate.numbers[0]
                tool = dominant_body_tool(
                    traces_by_cycle[cycle_no], num(by_cycle[cycle_no], "body_start_label"), body_end,
                )
                if tool in expected_tools:
                    matching_tools[cycle_no] = tool
    if matching_tools:
        candidates = [candidate for candidate in candidates if candidate.numbers[0] in matching_tools]

    chosen = candidates[0]
    if chosen.return_quality == 1 and chosen.raw_seconds > 0:
        clearer = next((candidate for candidate in candidates[1:]
                        if candidate.terminal_return and candidate.raw_seconds == chosen.raw_seconds), None)
        if clearer:
            first = "·".join(chosen.numbers)
            chosen = clearer
            chosen.reason += (f". 첫 유효 회차 {first}번과 원본 가동시간 {chosen.raw_seconds:g}초가 같고, "
                              "종료 복귀가 별도 이벤트로 확인된 회차를 선정")
    if matching_tools:
        chosen.reason += f". NC TOOL CALL과 본체 실측 공구 {matching_tools[chosen.numbers[0]]}번 일치 우선"
    return dict(result, status="selected", selected_cycles="|".join(chosen.numbers),
                selection_method="merged" if len(chosen.numbers) > 1 else "single",
                target_run_seconds=str(round(chosen.seconds)), reason=". ".join([chosen.reason, *review_reasons]))


def convert_review_rows(rows, work_order, source_name):
    """Validate selected rows and convert target seconds to training minutes."""
    targets = []
    seen_program_ids = set()
    for position, row in enumerate(rows, start=2):
        location = f"{source_name}:{getattr(rows, 'line_num', position)}"
        if (row["work_order"] or "").strip() != work_order:
            raise ValueError(f"{location}: 파일명과 work_order 값이 다릅니다.")
        if (row["status"] or "").strip().casefold() != "selected":
            continue

        raw_id = (row["program_id"] or "").strip().replace("\\", "/")
        parts = [part.strip() for part in raw_id.split("/") if part.strip()]
        if len(parts) < 2:
            raise ValueError(f"{location}: program_id에 공정과 파일명이 필요합니다.")
        program_id = "/".join(parts)
        key = program_id.casefold()
        if key in seen_program_ids:
            raise ValueError(f"{location}: 중복 program_id {program_id}")
        try:
            seconds = int(row["target_run_seconds"] or "")
        except ValueError as error:
            raise ValueError(f"{location}: target_run_seconds가 정수가 아닙니다.") from error
        if seconds <= 0:
            raise ValueError(f"{location}: target_run_seconds는 0초보다 커야 합니다.")

        seen_program_ids.add(key)
        targets.append({"work_order": work_order, "program_id": program_id,
                        "program_file": parts[-1], "run_minutes_total": f"{seconds / 60:.4f}"})
    return targets


def read_selected_targets(path: Path, work_order: str):
    """Read an independently edited review CSV and validate its selected targets."""
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        required = {"work_order", "program_id", "status", "target_run_seconds"}
        missing = required - set(reader.fieldnames or ())
        if missing:
            raise ValueError(f"{path.name}: 필수 열 누락 {', '.join(sorted(missing))}")
        targets = convert_review_rows(reader, work_order, path.name)
    if not targets:
        raise ValueError(f"{path.name}: 선정된 타깃이 없습니다.")
    return targets


def write_csv(path, rows, fields, *, overwrite=False):
    """Write a complete CSV before publishing it at the destination."""
    temporary = None
    try:
        with NamedTemporaryFile(mode="w", encoding="utf-8-sig", newline="", dir=path.parent, delete=False) as stream:
            temporary = Path(stream.name)
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
        if overwrite:
            temporary.replace(path)
        else:
            temporary.rename(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def write_review(path, rows):
    """Publish a review CSV at a new path."""
    write_csv(path, rows, REVIEW_FIELDS)


def write_targets(path, rows, *, overwrite=True):
    """Publish a training target CSV in the Model 1 input format."""
    write_csv(path, rows, TARGET_FIELDS, overwrite=overwrite)


def main():
    """Build both review and training target CSVs for the chosen work orders."""
    parser = argparse.ArgumentParser(description="Build automatic review and training target CSVs from saved cycle details.")
    parser.add_argument("--project-root", type=Path, default=WORK_ROOT)
    parser.add_argument("--cycle-root", type=Path, help="Defaults to the project's analysis/target_tests/v05.")
    parser.add_argument("--output-dir", type=Path, help="Review CSV directory. Defaults to analysis/target_tests/v06/automatic_review/review.")
    parser.add_argument("--target-output-dir", type=Path, help="Training target directory. Defaults to targets beside the review directory.")
    parser.add_argument("--work-order", help="Process one work order; omit to process all available work orders.")
    parser.add_argument("--search-ratio", type=float, default=10.0, help="Minimum search/cutting block-rate ratio.")
    args = parser.parse_args()
    if not math.isfinite(args.search_ratio) or args.search_ratio <= 0:
        parser.error("--search-ratio는 양의 유한수여야 합니다.")
    target_tests_root = args.project_root / ANALYSIS_DIR_NAME / "target_tests"
    cycle_root = args.cycle_root or target_tests_root / "v05"
    inputs = sorted(cycle_root.glob("*/validation/program_cycle_details.csv"))
    if args.work_order:
        inputs = [path for path in inputs if path.parents[1].name == args.work_order]
    if not inputs:
        parser.error(f"회차 상세 CSV가 없습니다: {cycle_root}")
    review_dir = args.output_dir or target_tests_root / "v06" / "automatic_review" / "review"
    target_dir = args.target_output_dir or review_dir.parent / "targets"
    outputs = [(review_dir / f"{REVIEW_PREFIX}{path.parents[1].name}.csv",
                target_dir / f"{TARGET_PREFIX}{path.parents[1].name}.csv") for path in inputs]
    existing = next((path for pair in outputs for path in pair if path.exists()), None)
    if existing is not None:
        parser.error(f"기존 CSV가 있습니다. 새 출력 폴더를 지정하세요: {existing}")
    baseline = runpy.run_path(str(CODE_ROOT / "03_build" / "build_cycle_target.py"))
    batches = []
    for path, (review_path, target_path) in zip(inputs, outputs):
        job = path.parents[1].name
        sources = baseline["get_dataset_paths"](job, work_root=args.project_root)
        groups = defaultdict(list)
        for row in baseline["read_cycles"](path):
            groups[row["program_id"].casefold()].append(row)
        terminal_returns = read_terminal_returns(path.with_name("program_cycle_events.csv"), job)
        indexed = read_runtime(sources.runtime_csv_root / "runtime_samples.csv", groups)
        rows = [review_program(job, group, indexed, sources.nc_root, args.search_ratio, terminal_returns=terminal_returns)
                for group in groups.values()]
        targets = convert_review_rows(rows, job, review_path.name)
        batches.append((review_path, rows, target_path, targets))
        print(f"{job}: {dict(Counter(row['status'] for row in rows))}, 학습용 타깃 {len(targets)}개", flush=True)

    review_dir.mkdir(parents=True, exist_ok=True)
    target_dir.mkdir(parents=True, exist_ok=True)
    published = []
    try:
        for review_path, rows, target_path, targets in batches:
            write_review(review_path, rows)
            published.append(review_path)
            write_targets(target_path, targets, overwrite=False)
            published.append(target_path)
    except (OSError, KeyboardInterrupt):
        for path in reversed(published):
            path.unlink(missing_ok=True)
        raise
    print(f"검토 CSV: {review_dir}\n학습용 타깃 CSV: {target_dir}", flush=True)


if __name__ == "__main__":
    main()
