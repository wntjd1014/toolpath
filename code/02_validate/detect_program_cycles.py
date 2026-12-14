r"""Detect NC program cycles from runtime sample line-number flows.

Run:
    python "D:\toolpath\code\02_validate\detect_program_cycles.py" --dataset 26M2270D_F03
"""

from __future__ import annotations

import argparse
import csv
import io
import re
import sys
from bisect import bisect_left, bisect_right
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path


CODE_ROOT = Path(__file__).resolve().parents[1]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from common.paths import WORK_ROOT, get_dataset_paths  # noqa: E402
from common import process_mapping  # noqa: E402
from common.nc_body import body_span_ratio, find_body_start  # noqa: E402
from common.runtime_samples import SAMPLE_IDENTITY_COLUMNS, check_sample_identity  # noqa: E402


KST = timezone(timedelta(hours=9))
PROGRAM_LABEL_PATTERN = re.compile(r"(?m)^[ \t]*(\d+)[ \t]+([^\r\n]*)")
DWELL_HEADER_PATTERN = re.compile(r"^CYCL\s+DEF\s+9\.0\s+DWELL\s+TIME$", re.I)
DWELL_TIME_PATTERN = re.compile(r"^CYCL\s+DEF\s+9\.1\s+DWELL\s*(\d+(?:\.\d*)?|\.\d+)$", re.I)
BODY_END_PATTERN = re.compile(r"(?:3D_end|2Ddrill_end)\.txt", re.I)
LABEL_CONTROL_PATTERN = re.compile(r"(CALL\s+)?LBL\s+(\d+)", re.I)


def number(value: str | None) -> float:
    """Convert a CSV numeric field to a zero-safe float."""
    try:
        return float(value or 0)
    except (TypeError, ValueError):
        return 0.0


def integer(value: str | None) -> int:
    """Convert a CSV numeric field to a zero-safe integer."""
    return int(number(value))


def observed_line(value: str | None) -> int | None:
    """Read a valid NC line number without treating a missing value as line zero."""
    try:
        line = float(value)
    except (TypeError, ValueError):
        return None
    return int(line) if line >= 0 and line.is_integer() else None


def normalize_program(value: str) -> str:
    """Normalize a controller program path for matching."""
    return value.replace("/", "\\").strip().casefold()


def program_file(value: str) -> str:
    """Extract the NC file name from a controller program path."""
    return value.replace("\\", "/").rstrip("/").split("/")[-1]


def epoch_to_kst(value: int) -> str:
    """Format epoch seconds in Korea Standard Time."""
    return datetime.fromtimestamp(value, tz=KST).strftime("%Y-%m-%d %H:%M:%S")


def nc_index(nc_root: Path) -> dict[str, list[dict[str, object]]]:
    """Index NC files with tool numbers and final command labels by file name."""
    index: dict[str, list[dict[str, object]]] = defaultdict(list)
    for path in sorted(nc_root.rglob("*")):
        if not path.is_file() or path.suffix.casefold() != ".h":
            continue
        text = path.read_text(encoding="utf-8", errors="ignore")
        body_start = find_body_start(io.StringIO(text))
        tool_rpms = process_mapping.nc_tool_rpms(text)
        last_line = None
        plane_reset_labels = set()
        dwell_labels = set()
        dwell_header = None
        subroutines = {}
        subroutine_start = None
        label_calls = []
        pending_call = None
        flow_boundaries = {body_start.get("body_start_label")}
        preceding_command = None
        boundary_starts = {}
        for match in PROGRAM_LABEL_PATTERN.finditer(text):
            command = match[2].strip()
            if not command or re.match(r"END(?:\s|$)", command, re.I):
                continue
            label = int(match[1])
            last_line = label if last_line is None else max(last_line, label)
            if re.match(r"PLANE\s+RESET\b", command, re.I):
                plane_reset_labels.add(label)
            if command.startswith((";", "*")):
                if BODY_END_PATTERN.search(command):
                    flow_boundaries.add(label)
                    if preceding_command is not None:
                        boundary_starts[label] = preceding_command
                continue
            if pending_call is not None:
                label_calls.append((*pending_call, label))
                pending_call = None
            if command[:3].upper() in {"LBL", "CAL"}:
                control = command.split(";", 1)[0].strip()
                label_control = LABEL_CONTROL_PATTERN.fullmatch(control)
                if label_control:
                    name = int(label_control[2])
                    if label_control[1]:
                        pending_call = (label, name)
                        flow_boundaries.add(label)
                    elif name:
                        subroutine_start = (name, label)
                    elif subroutine_start is not None:
                        subroutine, start = subroutine_start
                        subroutines[subroutine] = (start, label)
                        subroutine_start = None
                elif control.upper().startswith("CALL PGM "):
                    flow_boundaries.add(label)
            preceding_command = label
            if command[:4].upper() == "CYCL":
                command = command.split(";", 1)[0].strip()
                if DWELL_HEADER_PATTERN.fullmatch(command):
                    dwell_header = label
                    continue
                dwell = DWELL_TIME_PATTERN.fullmatch(command)
                if dwell and float(dwell[1]) > 0:
                    dwell_labels.add(label)
                    if dwell_header is not None:
                        dwell_labels.add(dwell_header)
            dwell_header = None
        relative = path.relative_to(nc_root)
        boundaries = sorted(line for line in flow_boundaries if line is not None)
        call_returns = []
        for call, name, return_line in label_calls:
            position = bisect_left(boundaries, call)
            preceding = boundaries[position - 1] if position else 0
            following = bisect_right(boundaries, call)
            return_limit = boundaries[following] if following < len(boundaries) else last_line
            if name in subroutines and return_limit is not None:
                call_returns.append((boundary_starts.get(preceding, preceding), call,
                                     *subroutines[name], return_line, return_limit))
        index[path.name.casefold()].append(
            {
                "process_folder": "/".join(relative.parts[:-1]),
                "source_file": str(relative).replace("\\", "/"),
                "tool_calls": set(tool_rpms),
                "tool_rpms": tool_rpms,
                "nc_last_line": last_line,
                **body_start,
                "plane_reset_labels": plane_reset_labels,
                "dwell_labels": dwell_labels,
                "call_returns": call_returns,
            }
        )
    return index


def new_segment(sample: dict[str, object], reason: str, reset_from: int | None = None) -> dict[str, object]:
    """Create one provisional cycle segment from a runtime sample."""
    return {
        "start_epoch": sample["epoch"],
        "end_epoch": sample["epoch"],
        "start_line": sample["line"],
        "last_line": sample["line"],
        "max_line": sample["line"],
        "visit_no": sample.get("visit_no", 0),
        "line_trace": [],
        "missing_line_count": 0,
        "sample_count": 0,
        "run_seconds": 0.0,
        "cut_seconds": 0.0,
        "tool_seconds": defaultdict(float),
        "machining_tools": set(),
        "observed_dwell_labels": set(),
        "boundary_reason": reason,
        "reset_from_line": reset_from,
        "reset_to_line": sample["line"] if reset_from is not None else None,
        "merged_short_resets": 0,
    }


def add_sample(segment: dict[str, object], sample: dict[str, object]) -> None:
    """Accumulate one runtime sample into a provisional segment."""
    segment["end_epoch"] = sample["epoch"]
    line = sample["line"]
    if line is None:
        segment["missing_line_count"] += 1
    else:
        if segment["start_line"] is None:
            segment["start_line"] = line
        if segment["last_line"] != line or not segment["line_trace"]:
            segment["line_trace"].append(line)
        segment["last_line"] = line
        segment["max_line"] = line if segment["max_line"] is None else max(segment["max_line"], line)
    segment["sample_count"] = int(segment["sample_count"]) + 1
    segment["run_seconds"] = float(segment["run_seconds"]) + float(sample["run_seconds_inc"])
    segment["cut_seconds"] = float(segment["cut_seconds"]) + float(sample["cut_seconds_inc"])
    if sample.get("is_dwell_line") and float(sample["run_seconds_inc"]) > 0:
        segment["observed_dwell_labels"].add(sample["line"])
    tool_no = int(sample["tool_no"])
    if tool_no:
        segment["tool_seconds"][tool_no] += float(sample["run_seconds_inc"])
        if tool_no > 0 and float(sample["cut_seconds_inc"]) > 0:
            segment["machining_tools"].add(tool_no)


def is_reset(previous_line: int | None, current_line: int | None) -> bool:
    """Treat any observed line decrease as a provisional boundary."""
    return previous_line is not None and current_line is not None and current_line < previous_line


def merge_segment(target: dict[str, object], source: dict[str, object]) -> None:
    """Accumulate a confirmed NC subroutine return into the preceding cycle."""
    target["end_epoch"] = source["end_epoch"]
    target["last_line"] = source["last_line"]
    target["max_line"] = max(int(target["max_line"]), int(source["max_line"]))
    target["line_trace"].extend(source["line_trace"])
    target["missing_line_count"] += source["missing_line_count"]
    target["sample_count"] = int(target["sample_count"]) + int(source["sample_count"])
    target["run_seconds"] = float(target["run_seconds"]) + float(source["run_seconds"])
    target["cut_seconds"] = float(target["cut_seconds"]) + float(source["cut_seconds"])
    for tool_no, seconds in source["tool_seconds"].items():
        target["tool_seconds"][tool_no] += seconds
    target["machining_tools"].update(source["machining_tools"])
    target["observed_dwell_labels"].update(source["observed_dwell_labels"])
    target["merged_short_resets"] = int(target["merged_short_resets"]) + 1
    if not target["mapping"][1] and source["mapping"][1]:
        target["mapping"] = source["mapping"]


def detect_segments(
    samples_path: Path, valid_programs: set[str], dwell_lines: dict[str, set[int]] | None = None,
    *, work_order: str, progress=None,
) -> tuple[dict[str, list[dict[str, object]]], dict[str, dict[str, object]], float]:
    """Observe program visits and line decreases in the actual controller timeline."""
    segments: dict[str, list[dict[str, object]]] = defaultdict(list)
    states: dict[str, dict[str, object]] = {}
    ordered_rows = []
    source_run_seconds = 0.0
    first_rows_by_id: dict[int, int] = {}
    sample_bytes = samples_path.stat().st_size if progress else 0

    with samples_path.open("r", encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        missing = SAMPLE_IDENTITY_COLUMNS - set(reader.fieldnames or ())
        if missing:
            raise ValueError(f"{samples_path}: 누락 컬럼: {', '.join(sorted(missing))}")
        for row_number, row in enumerate(reader, start=2):
            if progress and row_number % 5000 == 0:
                progress("실측 샘플 읽기", min(source.buffer.tell(), sample_bytes), sample_bytes)
            sample_id, errors = check_sample_identity(row, row_number, work_order, first_rows_by_id)
            if errors:
                details = ", ".join(f"{column}={row.get(column)!r} ({detail})" for _, column, detail in errors)
                raise ValueError(f"{samples_path}: CSV {row_number}행: {details}")
            name = row.get("program_name") or ""
            program_key = normalize_program(name)
            if not program_key:
                continue
            file_name = program_file(name)
            tracked = file_name.casefold() in valid_programs
            ordered_rows.append(
                (
                    integer(row.get("epoch")),
                    sample_id,
                    row.get("machine_id") or "",
                    program_key,
                    name,
                    file_name,
                    tracked,
                    observed_line(row.get("program_line")) if tracked else None,
                    number(row.get("run_seconds_inc")) if tracked else 0.0,
                    number(row.get("cut_seconds_inc")) if tracked else 0.0,
                    integer(row.get("tool_no")) if tracked else 0,
                )
            )

    first_rows_by_id.clear()
    if progress:
        progress("정렬 및 가공 구간 분석", 0, len(ordered_rows))
    ordered_rows.sort(key=lambda item: (item[0], item[1]))
    visits = {}
    dwell_lines = dwell_lines or {}
    for position, (epoch, _, machine, program_key, name, file_name, tracked, line, run_inc, cut_inc, tool_no) in enumerate(ordered_rows, 1):
        if progress and position % 5000 == 0:
            progress("가공 구간 분석", position - 1, len(ordered_rows))
        active_program, visit_no = visits.get(machine, (None, 0))
        if active_program != program_key:
            visit_no += 1
            visits[machine] = (program_key, visit_no)
        if not tracked:
            continue
        key = f"{machine}\0{program_key}" if machine else program_key
        source_run_seconds += run_inc
        sample = {
            "epoch": epoch, "line": line, "run_seconds_inc": run_inc, "cut_seconds_inc": cut_inc,
            "tool_no": tool_no, "program_name": name, "program_file": file_name, "machine_id": machine,
            "visit_no": visit_no, "is_dwell_line": line in dwell_lines.get(file_name.casefold(), ()),
        }
        state = states.setdefault(key, {"segment": None, "meta": sample})
        previous = state["segment"]
        if previous is None:
            reason, reset_from = "first_observation", None
        else:
            reset_from = previous["last_line"] if is_reset(previous["last_line"], line) else None
            reason = ("program_visit_change" if previous["visit_no"] != visit_no
                      else "line_reset" if reset_from is not None else None)
        if reason:
            state["segment"] = new_segment(sample, reason, reset_from)
            segments[key].append(state["segment"])
        add_sample(state["segment"], sample)
    if progress:
        progress("가공 구간 분석", len(ordered_rows), len(ordered_rows))
    return segments, states, source_run_seconds


def confirmed_cycles(provisional: list[dict[str, object]], can_merge) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    """Resolve candidate boundaries using NC control flow and retain independent visits."""
    cycles: list[dict[str, object]] = []
    events: list[dict[str, object]] = []
    for segment in provisional:
        merged = bool(cycles and can_merge(cycles[-1], segment))
        if not merged:
            cycles.append(segment)
        if segment["boundary_reason"] != "first_observation":
            events.append({
                "event": "subroutine_return_merged" if merged else "new_cycle",
                "epoch": segment["start_epoch"], "cycle_index": len(cycles) - 1,
                "reset_from_line": segment["reset_from_line"], "reset_to_line": segment["reset_to_line"],
                "segment_run_seconds": segment["run_seconds"], "segment_cut_seconds": segment["cut_seconds"],
                "segment_max_line": segment["max_line"],
                "observed_dwell_labels": set(segment["observed_dwell_labels"]),
            })
        if merged:
            merge_segment(cycles[-1], segment)
    return cycles, events


def terminal_reset_matches(candidate, reset_from, reset_to, segment_max):
    """Check whether a short reset is consistent with the mapped NC's terminal PLANE RESET."""
    last = candidate.get("nc_last_line") if candidate else None
    return bool(last and reset_from is not None and segment_max is not None
                and reset_to in candidate.get("plane_reset_labels", set())
                and int(reset_from) >= int(last) * 0.95
                and int(segment_max) >= int(last) * 0.95)


def terminal_dwell_present(candidate, event):
    """Protect programmed dwell time observed or reached within the merged terminal tail."""
    dwell_labels = candidate.get("dwell_labels", set())
    reset_from = event["reset_from_line"]
    body_start = candidate.get("body_start_label")
    earliest = body_start if body_start is not None else reset_from
    observed = dwell_labels.intersection(event.get("observed_dwell_labels", set()))
    if any(label >= earliest for label in observed):
        return True
    segment_max = event["segment_max_line"]
    return segment_max <= candidate["nc_last_line"] and any(
        reset_from < label <= segment_max for label in dwell_labels
    )


def assign_cycle_processes(provisional, states, source_index, tool_index, execution_index, ordered_rows,
                           rpm_index=None, rpm_loader=None):
    """Assign direct matches, then resolve remaining cycles in chronological order."""
    pending = []
    rpm_pending = []
    sampled_cycles = defaultdict(list)
    for key, segments in provisional.items():
        meta = states[key]["meta"]
        program_name = meta["program_name"]
        candidates = source_index[program_file(program_name).casefold()]
        for cycle in segments:
            cycle["mapping"] = process_mapping.match_program_tools(candidates, cycle["machining_tools"], tool_index.get)
            if cycle["run_seconds"] <= 0:
                continue
            spanning = [row for row in process_mapping.execution_span(
                program_name, cycle["start_epoch"], cycle["end_epoch"], execution_index,
            ) if process_mapping.same_execution_scope(meta, row)]
            for row in spanning:
                sampled_cycles[row["_sequence"]].append(cycle)
            if cycle["mapping"][0]:
                continue
            if rpm_index and rpm_loader:
                settings = process_mapping.rpm_candidate_settings(
                    candidates, cycle["machining_tools"], tool_index.get, rpm_index.get,
                )
                if settings:
                    rpm_pending.append((cycle, program_name, candidates, settings, spanning))
            if spanning:
                pending.append((cycle, program_name, candidates, spanning[0], spanning[-1]))

    if rpm_pending:
        observations = rpm_loader({program_file(name).casefold() for _, name, _, _, _ in rpm_pending})
        for cycle, name, candidates, settings, spanning in rpm_pending:
            mapping = process_mapping.match_program_rpm(
                candidates, settings, observations.get(program_file(name).casefold(), []),
                cycle["start_epoch"], cycle["end_epoch"], spanning[0] if spanning else None,
            )
            if mapping[0]:
                cycle["mapping"] = mapping

    def mapped_process(row):
        """Use current cycle assignments, including earlier chronological inferences."""
        sampled = sampled_cycles.get(row["_sequence"])
        if sampled is not None:
            processes = {item["mapping"][0] for item in sampled}
            return next(iter(processes)) if len(processes) == 1 else None
        name = process_mapping.normalize_program_file(row.get("program_name"))
        return process_mapping.direct_execution_process(row, source_index.get(name, []), tool_index.get)

    pending.sort(key=lambda item: (item[0]["start_epoch"], item[0]["end_epoch"]))
    for cycle, program_name, candidates, first, last in pending:
        if cycle["mapping"][0]:
            continue
        intervening = ordered_rows[first["_sequence"] + 1:last["_sequence"]]
        if any(not process_mapping.is_utility_context_program(row)
               and process_mapping.normalize_program_name(row.get("program_name")) != normalize_program(program_name)
               and process_mapping.same_execution_scope(first, row) for row in intervening):
            continue
        cycle["mapping"] = process_mapping.resolve_context_process(
            program_name, candidates,
            process_mapping.neighboring_execution(first, ordered_rows, -1),
            process_mapping.neighboring_execution(last, ordered_rows, 1),
            mapped_process,
        )


def subroutine_return_matches(candidate, previous, current):
    """Check entry into the called label block and observed return to its continuation."""
    previous_line, entry_line = previous["last_line"], current["start_line"]
    if previous_line is None or entry_line is None:
        return False
    for call_from, call, entry, end, return_line, return_limit in candidate.get("call_returns", ()):
        if not call_from <= previous_line <= call or not entry <= entry_line <= end:
            continue
        returned = next((line for line in current["line_trace"] if not entry <= line <= end), None)
        if returned is not None and return_line <= returned <= return_limit:
            return True
    return False


def mark_cycle_statuses(cycles, candidates):
    """Identify separate pre-body visits and flag a possible resume for review."""
    pending_preparation = defaultdict(list)
    previous_body = {}
    for cycle in cycles:
        cycle.update(preparation_only=False, review_reason="")
        source = cycle["mapping"][1]
        candidate = candidates.get(source, {})
        body_start = candidate.get("body_start_label")
        max_line = cycle["max_line"]
        if cycle["run_seconds"] <= 0 or body_start is None or max_line is None:
            continue
        if max_line < body_start:
            if not cycle["missing_line_count"]:
                pending_preparation[source].append(cycle)
            continue
        for preparation in pending_preparation.pop(source, []):
            if preparation["visit_no"] != cycle["visit_no"]:
                preparation["preparation_only"] = True
        previous = previous_body.get(source)
        previous_body[source] = cycle
        if previous is None or not candidate.get("nc_last_line"):
            continue
        previous_line = previous["last_line"]
        first_body_line = next((line for line in cycle["line_trace"] if line >= body_start), None)
        if (body_start < previous_line < candidate["nc_last_line"]
                and first_body_line == previous_line and max_line > previous_line):
            cycle["review_reason"] = "resume_uncertain"


def resolve_program_cycles(segments, candidates):
    """Resolve local subroutine returns, then classify preparation and possible resumes."""
    candidates_by_source = {candidate["source_file"]: candidate for candidate in candidates}

    def can_merge(previous, current):
        """Require a matching NC path and control-flow evidence within the same visit."""
        if current["boundary_reason"] != "line_reset" or current["visit_no"] != previous["visit_no"]:
            return False
        _, previous_source, _, previous_evidence = previous["mapping"]
        _, current_source, _, current_evidence = current["mapping"]
        if previous_source and current_source and previous_source != current_source:
            return False
        conflicts = ("same_program_context_conflict=", "surrounding_context_conflict=")
        if previous_evidence.startswith(conflicts) or current_evidence.startswith(conflicts):
            return False
        candidate = candidates_by_source.get(previous_source or current_source)
        return candidate is not None and subroutine_return_matches(candidate, previous, current)

    cycles, events = confirmed_cycles(segments, can_merge)
    mark_cycle_statuses(cycles, candidates_by_source)
    return cycles, events


def write_csv(path: Path, rows: list[dict[str, object]], fields: list[str]) -> None:
    """Write only the selected CSV columns while retaining internal calculation fields."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=fields)
        writer.writeheader()
        writer.writerows({field: row.get(field, "") for field in fields} for row in rows)


def process_work_order(work_order: str, runtime_root: Path | None = None, *, progress=None) -> tuple[int, int, int]:
    """Detect and export cycle-level runtime summaries for one work order."""
    paths = get_dataset_paths(work_order, runtime_root=runtime_root)
    samples_path = paths.runtime_csv_root / "runtime_samples.csv"
    output_root = paths.analysis_root / "validation"
    if progress:
        progress("NC 원본 및 실행 기록 확인", 0, 0)
    index = nc_index(paths.nc_root)
    source_index = {
        file_name: [
            (str(candidate["process_folder"]), str(candidate["source_file"]))
            for candidate in candidates
        ]
        for file_name, candidates in index.items()
    }
    execution_index, ordered_execution_rows = process_mapping.build_execution_index(
        paths.runtime_csv_root / "runtime_program_executions.csv"
    )
    dwell_lines = {name: set().union(*(item.get("dwell_labels", set()) for item in candidates))
                   for name, candidates in index.items()}
    if progress:
        progress("실측 샘플 읽기", 0, 0)
    options = {"progress":progress} if progress else {}
    provisional, states, source_run_seconds = detect_segments(samples_path, set(index), dwell_lines, work_order=work_order, **options)
    if progress:
        progress("공정 매칭", 0, 0)
    tool_index = {item["source_file"]: item.get("tool_calls", set())
                  for candidates in index.values() for item in candidates}
    rpm_index = {item["source_file"]: item.get("tool_rpms", {})
                 for candidates in index.values() for item in candidates}
    assign_cycle_processes(
        provisional, states, source_index, tool_index, execution_index, ordered_execution_rows,
        rpm_index,
        lambda names: process_mapping.load_cutting_rpm_observations(
            samples_path, paths.runtime_csv_root / "machining_telemetry.csv", names,
        ),
    )
    cycle_rows: list[dict[str, object]] = []
    event_rows: list[dict[str, object]] = []

    if progress:
        progress("프로그램별 가공 회차 계산", 0, len(provisional))
    for index_in_stage, (key, segments) in enumerate(provisional.items()):
        if progress and index_in_stage:
            progress("프로그램별 가공 회차 계산", index_in_stage, len(provisional))
        meta = states[key]["meta"]
        candidates = index[meta["program_file"].casefold()]
        cycles, events = resolve_program_cycles(segments, candidates)
        events_by_cycle = defaultdict(list)
        for event in events:
            events_by_cycle[event.pop("cycle_index")].append(event)
        for position, cycle in enumerate(cycles):
            process, source_file, method, mapping_evidence = cycle["mapping"]
            process = process or ""
            dominant_tool = max(cycle["tool_seconds"], key=cycle["tool_seconds"].get, default="")
            nc_candidate = next(
                (
                    candidate
                    for candidate in candidates
                    if candidate["source_file"] == source_file
                ),
                None,
            )
            nc_last_line = nc_candidate["nc_last_line"] if nc_candidate else None
            body_start_label = nc_candidate.get("body_start_label") if nc_candidate else None
            body_start_method = nc_candidate.get("body_start_method", "marker_not_found") if nc_candidate else "nc_unmapped"
            cycle_events = events_by_cycle[position]
            preparation_only = cycle["preparation_only"]
            excluded_run_seconds = float(cycle["run_seconds"]) if preparation_only else 0.0
            excluded_cut_seconds = float(cycle["cut_seconds"]) if preparation_only else 0.0
            for event in cycle_events:
                # Keep the existing terminal-tail policy after confirming the NC return.
                is_terminal_reset = (
                    not preparation_only and event["event"] == "subroutine_return_merged"
                    and terminal_reset_matches(nc_candidate, event["reset_from_line"], event["reset_to_line"], event["segment_max_line"])
                    and not terminal_dwell_present(nc_candidate, event)
                )
                event["excluded_from_target"] = is_terminal_reset or preparation_only
                event["exclusion_reason"] = ("preparation_only" if preparation_only
                                             else "terminal_plane_reset" if is_terminal_reset else "")
                if is_terminal_reset:
                    event["event"] = "short_reset_excluded"
                    excluded_run_seconds += float(event["segment_run_seconds"])
                    excluded_cut_seconds += float(event["segment_cut_seconds"])
            raw_run_seconds = float(cycle["run_seconds"])
            run_seconds = raw_run_seconds - excluded_run_seconds
            start_line, last_line = cycle["start_line"], cycle["last_line"]
            body_coverage = (body_span_ratio(start_line, last_line, nc_last_line, body_start_label)
                             if start_line is not None and last_line is not None else None)
            last_line_coverage_percent = (
                round(last_line / int(nc_last_line) * 100, 4)
                if nc_last_line and last_line is not None
                else ""
            )
            cycle_rows.append(
                {
                    "work_order": work_order,
                    "program_file": meta["program_file"],
                    "process_folder": process,
                    "program_id": f"{process}/{meta['program_file']}" if process else meta["program_file"],
                    "mapping_method": method,
                    "mapping_evidence": mapping_evidence,
                    "cycle_no": 0,
                    "start_epoch": cycle["start_epoch"],
                    "start_at_kst": epoch_to_kst(int(cycle["start_epoch"])),
                    "end_epoch": cycle["end_epoch"],
                    "end_at_kst": epoch_to_kst(int(cycle["end_epoch"])),
                    "wall_seconds": int(cycle["end_epoch"]) - int(cycle["start_epoch"]),
                    "raw_run_seconds": int(round(raw_run_seconds)),
                    "excluded_run_seconds": int(round(excluded_run_seconds)),
                    "run_seconds": int(round(run_seconds)),
                    "run_minutes": round(run_seconds / 60, 2),
                    "raw_cut_seconds": int(round(float(cycle["cut_seconds"]))),
                    "excluded_cut_seconds": int(round(excluded_cut_seconds)),
                    "cut_seconds": int(round(float(cycle["cut_seconds"]) - excluded_cut_seconds)),
                    "sample_count": cycle["sample_count"],
                    "start_line": start_line,
                    "last_line": last_line,
                    "max_line": cycle["max_line"],
                    "nc_last_line": nc_last_line or "",
                    "last_line_coverage_percent": last_line_coverage_percent,
                    "start_line_position_percent": round(start_line / int(nc_last_line) * 100, 4) if nc_last_line and start_line is not None else "",
                    "observed_line_span_percent": round((last_line - start_line) / int(nc_last_line) * 100, 4) if nc_last_line and start_line is not None and last_line is not None else "",
                    "body_start_label": body_start_label if body_start_label is not None else "",
                    "body_start_method": body_start_method,
                    "body_start_marker": nc_candidate.get("body_start_marker", "") if nc_candidate else "",
                    "body_observed_line_span_percent": round(body_coverage * 100, 4) if body_coverage is not None else "",
                    "dominant_tool_no": dominant_tool,
                    "boundary_reason": cycle["boundary_reason"],
                    "reset_from_line": cycle["reset_from_line"],
                    "reset_to_line": cycle["reset_to_line"],
                    "merged_short_resets": cycle["merged_short_resets"],
                    "preparation_only": preparation_only,
                    "review_reason": cycle["review_reason"],
                }
            )
            for event in cycle_events:
                event_rows.append(
                    {
                        "work_order": work_order,
                        "program_file": meta["program_file"],
                        "process_folder": process,
                        "program_id": cycle_rows[-1]["program_id"],
                        "cycle_no": 0,
                        "event_time_kst": epoch_to_kst(int(event["epoch"])),
                        **event,
                        "_cycle_row": cycle_rows[-1],
                    }
                )

    cycle_rows.sort(key=lambda row: (str(row["program_id"]).casefold(), int(row["start_epoch"])))
    counts: dict[str, int] = defaultdict(int)
    for row in cycle_rows:
        counts[str(row["program_id"])] += 1
        row["cycle_no"] = counts[str(row["program_id"])]
    for event in event_rows:
        event["cycle_no"] = event.pop("_cycle_row")["cycle_no"]

    summary_rows = []
    for program_id in sorted(counts, key=str.casefold):
        rows = [row for row in cycle_rows if row["program_id"] == program_id]
        body_line_spans = [
            float(row["body_observed_line_span_percent"])
            for row in rows if row["body_observed_line_span_percent"] != ""
        ]
        summary_rows.append(
            {
                "work_order": work_order,
                "program_id": program_id,
                "program_file": rows[0]["program_file"],
                "process_folder": rows[0]["process_folder"],
                "cycle_count": len(rows),
                "total_run_seconds": sum(int(row["run_seconds"]) for row in rows),
                "total_raw_run_seconds": sum(int(row["raw_run_seconds"]) for row in rows),
                "total_excluded_run_seconds": sum(int(row["excluded_run_seconds"]) for row in rows),
                "total_preparation_run_seconds": sum(int(row["raw_run_seconds"]) for row in rows if row["preparation_only"]),
                "mean_cycle_run_minutes": round(sum(float(row["run_minutes"]) for row in rows) / len(rows), 2),
                "min_cycle_run_minutes": min(float(row["run_minutes"]) for row in rows),
                "max_cycle_run_minutes": max(float(row["run_minutes"]) for row in rows),
                "body_start_label": rows[0]["body_start_label"],
                "body_start_method": rows[0]["body_start_method"],
                "min_body_observed_line_span_percent": min(body_line_spans) if body_line_spans else "",
                "max_body_observed_line_span_percent": max(body_line_spans) if body_line_spans else "",
            }
        )

    cycle_run_seconds = sum(float(row["run_seconds"]) for row in cycle_rows)
    excluded_run_seconds = sum(float(row["excluded_run_seconds"]) for row in cycle_rows)
    if not cycle_rows:
        raise ValueError("검출된 회차가 없습니다")
    if abs(cycle_run_seconds + excluded_run_seconds - round(source_run_seconds)) > 1:
        raise ValueError(
            f"원본과 사용·제외 run_seconds 합계가 다릅니다: "
            f"source={source_run_seconds}, cycles={cycle_run_seconds}, excluded={excluded_run_seconds}"
        )

    cycle_right_fields = [
        "program_id", "mapping_method", "start_epoch", "end_epoch",
    ]
    cycle_excluded_fields = {
        "body_start_note", "mapping_evidence", "start_at_kst", "end_at_kst",
        "dominant_tool_no", "wall_seconds", "raw_cut_seconds", "excluded_cut_seconds", "cut_seconds",
    }
    cycle_fields = [
        field for field in cycle_rows[0]
        if field not in cycle_right_fields and field not in cycle_excluded_fields
    ] + cycle_right_fields
    event_fields = [
        "work_order", "program_file", "process_folder", "cycle_no", "event",
        "reset_from_line", "reset_to_line", "segment_run_seconds", "segment_cut_seconds",
        "excluded_from_target", "exclusion_reason", "program_id",
    ]
    summary_fields = [
        field for field in summary_rows[0]
        if field not in {"program_id", "body_start_label", "body_start_method"}
    ] + ["program_id"]
    write_csv(output_root / "program_cycle_details.csv", cycle_rows, cycle_fields)
    write_csv(output_root / "program_cycle_summary.csv", summary_rows, summary_fields)
    write_csv(output_root / "program_cycle_events.csv", event_rows, event_fields)
    print(
        f"[{work_order}] cycles={len(cycle_rows)}, programs={len(summary_rows)}, "
        f"events={len(event_rows)}, run_seconds={int(round(cycle_run_seconds))}, "
        f"excluded_run_seconds={int(round(excluded_run_seconds))}"
    )
    return len(cycle_rows), len(summary_rows), len(event_rows)


def main() -> None:
    """Detect cycles for one requested work order or every available work order."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", help="작업번호. 생략하면 처리 가능한 전체 작업번호")
    parser.add_argument("--runtime-root", type=Path, help="회차 검출에 사용할 시계열 가공 번들 경로")
    args = parser.parse_args()
    if args.runtime_root and not args.dataset:
        parser.error("--runtime-root는 --dataset으로 작업번호를 지정한 경우에만 사용하세요.")
    if args.dataset:
        process_work_order(args.dataset, args.runtime_root)
        return

    processed = 0
    for data_root in sorted((WORK_ROOT / "data").iterdir()):
        if not data_root.is_dir():
            continue
        paths = get_dataset_paths(data_root.name)
        samples_path = paths.runtime_csv_root / "runtime_samples.csv"
        if not samples_path.is_file() or not paths.nc_root.is_dir():
            continue
        process_work_order(data_root.name)
        processed += 1
    if not processed:
        raise FileNotFoundError("runtime_samples.csv와 nc data가 있는 작업번호가 없습니다")
    print(f"processed_work_orders={processed}")


if __name__ == "__main__":
    main()
