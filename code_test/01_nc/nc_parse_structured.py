from itertools import chain, islice
from contextlib import ExitStack
from pathlib import Path
import csv
import math
import re
import sys
import time


CODE_ROOT = Path(__file__).resolve().parents[1]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from common.paths import NC_ROOT, PARSED_NC_ROOT  # noqa: E402
from common.nc_parameters import (  # noqa: E402
    AXIS_Q_RE, LINEAR_RE, FeedState, linear_axes, parse_feed_token, parse_tokens,
    update_coordinates, update_q_parameters,
)


SOURCE = NC_ROOT
OUTPUT = PARSED_NC_ROOT
NC_PREFIX_RE = re.compile(r"^\s*(\d+)(\s+|$)")
TOOL_CALL_RE = re.compile(r"\bTOOL\s+CALL\s+(\d+)", re.I)
PROGRAM_CALL_RE = re.compile(r"\bCALL\s+PGM\s+(.+)$", re.I)
CYCLE_RE = re.compile(r"\bCYCL\s+DEF\s+([0-9]+(?:\.[0-9]+)?)", re.I)
LABEL_RE = re.compile(r"\bLBL\s+(\d+)", re.I)
Q_PARAM_RE = re.compile(r"\bQ\d+\s*=\s*[-+]?(?:\d+(?:\.\d*)?|\.\d+)", re.I)
CYCLE_PARAMETER_RE = re.compile(r"^Q(\d+)\s*=\s*([-+]?(?:\d+(?:\.\d*)?|\.\d+))$", re.I)
DWELL_RE = re.compile(r"^CYCL\s+DEF\s+9\.1\s+DWELL\s*(\d+(?:\.\d*)?|\.\d+)$", re.I)
CYCLE_FIELDS = ("cycle_call_no", "cycle_depth", "cycle_feed_rate", "cycle_thread_pitch", "cycle_feed_source")


class WorkpieceFrameState:
    """Identify workpiece-coordinate segments without reconstructing the machine transformation."""

    def __init__(self):
        self.datum = {}
        self.plane = None
        self.tcpm = None
        self.dirty = True
        self.frame_count = 0

    def observe(self, upper, tokens):
        """Mark a new frame when a transform changes or cannot be confirmed unchanged."""
        changed = False
        if upper.startswith("CALL") and re.match(r"^CALL\s+(?:PGM|LBL)\b", upper):
            # A called program can modify the active preset, plane, or positioning mode.
            self.datum.clear()
            self.plane = self.tcpm = None
            changed = True
        elif upper.startswith("CYCL") and (definition := CYCLE_RE.match(upper)):
            number = definition.group(1)
            if number == "247" or number == "7":
                self.datum.clear()
                if number == "247":
                    self.plane = None
                changed = True
            elif number.startswith("7.") and number != "7.0":
                seen = False
                for axis in "XYZABC":
                    absolute = tokens.get(axis)
                    incremental = tokens.get(f"I{axis}")
                    if not absolute and not incremental:
                        continue
                    seen = True
                    previous = self.datum.get(axis)
                    if absolute and incremental:
                        self.datum.pop(axis, None)
                        changed = True
                    elif absolute:
                        value = absolute[-1]
                        changed |= previous is None or not math.isclose(previous, value, rel_tol=0, abs_tol=1e-9)
                        self.datum[axis] = value
                    elif incremental[-1] != 0:
                        changed = True
                        if previous is not None:
                            self.datum[axis] = previous + incremental[-1]
                if not seen:
                    self.datum.clear()
                    changed = True
        elif upper.startswith("PLANE "):
            if upper.startswith("PLANE RESET"):
                plane = (0.0, 0.0, 0.0)
            elif upper.startswith("PLANE SPATIAL") and all(tokens.get(axis) for axis in ("SPA", "SPB", "SPC")):
                plane = tuple(tokens[axis][-1] for axis in ("SPA", "SPB", "SPC"))
            else:
                plane = None
            changed |= plane is None or plane != self.plane or bool(re.search(r"\b(?:MOVE|TURN)\b", upper))
            self.plane = plane
        for m_code in tokens.get("M", []):
            if m_code in (128, 129):
                changed |= self.tcpm != m_code
                self.tcpm = m_code
        self.dirty |= changed
        return changed

    def identify(self, coordinate_frame, xyz_commanded=False):
        """Allocate a workpiece-frame ID only when an XYZ positioning block uses it."""
        if coordinate_frame != "workpiece":
            return {"machine": "M1", "machine_reference": "M2"}.get(coordinate_frame, "")
        if xyz_commanded and self.dirty:
            self.frame_count += 1
            self.dirty = False
        return f"W{self.frame_count}" if self.frame_count and not self.dirty else ""


class CycleState:
    """Track the current fixed machining cycle and its continuation parameters."""

    def __init__(self):
        self.cycle_no = ""
        self.continuation_no = ""
        self.parameters = {}

    def observe(self, text, continued):
        """Record a definition or continuation and return its cycle number."""
        if definition := CYCLE_RE.match(text):
            number = definition.group(1)
            if number.isdigit() and int(number) >= 200 and number != "247":
                self.cycle_no = number
                self.parameters.clear()
            self.continuation_no = number if continued else ""
            return number
        if self.continuation_no and text.upper().startswith("Q"):
            number = self.continuation_no
            if number == self.cycle_no:
                match = CYCLE_PARAMETER_RE.fullmatch(text.rstrip("~").strip())
                if match:
                    self.parameters[int(match[1])] = float(match[2])
            if not continued:
                self.continuation_no = ""
            return number
        self.continuation_no = ""
        return ""

    def call_fields(self, spindle):
        """Extract explicit cycle depth and nominal drilling/tapping feed at a call."""
        fields = {key: "" for key in CYCLE_FIELDS}
        fields["cycle_call_no"] = self.cycle_no
        # shortcut: only compute cycle parameters for observed cycles 203 and 207; do not reconstruct the internal toolpath.
        if self.cycle_no not in ("203", "207"):
            return fields
        fields["cycle_depth"] = self.parameters.get(201, "")
        if self.cycle_no == "203" and self.parameters.get(206, 0) > 0:
            fields.update(cycle_feed_rate=self.parameters[206], cycle_feed_source="Q206")
        elif self.cycle_no == "207":
            pitch = self.parameters.get(239, "")
            fields["cycle_thread_pitch"] = pitch
            if pitch != "" and pitch != 0 and spindle != "" and spindle > 0:
                fields.update(cycle_feed_rate=abs(pitch) * spindle, cycle_feed_source="nominal_S_times_Q239")
        return fields


def parse_event_fields(text, tokens):
    """Extract event-specific values from tool, program, cycle, label, Q, and M syntax."""
    tool_match = TOOL_CALL_RE.search(text)
    program_match = PROGRAM_CALL_RE.search(text)
    cycle_match = CYCLE_RE.search(text)
    label_match = LABEL_RE.search(text)
    return {
        "tool_no": tool_match.group(1) if tool_match else "",
        "program_path": program_match.group(1).strip() if program_match else "",
        "cycle_no": cycle_match.group(1) if cycle_match else "",
        "label_no": label_match.group(1) if label_match else "",
        "q_parameters": "; ".join(Q_PARAM_RE.findall(text)),
        "m_code": tokens.get("M", [""])[-1],
    }


def parse_metadata(lines, source_path=None):
    """Extract one-time program metadata from header comments."""
    source_path = SOURCE if source_path is None else source_path
    text = "\n".join(lines[:80])
    def find(pattern):
        match = re.search(pattern, text, re.I)
        return match.group(1).strip() if match else ""
    return {
        "file_name": source_path.name,
        "source_path": str(source_path),
        "program_name": find(r"BEGIN\s+PGM\s+([^\s]+)"),
        "machine_id": find(r"(?:;\s*)?(DINO_MAX#?3)") or "DINO_MAX#3",
        "work_order_no": find(r"JOB[ \t]+NO[ \t]*:[ \t]*([^\r\n]*)"),
        "date": find(r"Date[ \t]*:[ \t]*([^\r\n]*)"),
        "unit": find(r"BEGIN\s+PGM\s+[^\s]+\s+([^\s]+)"),
        "tool_name": find(r"TNAME[ \t]*:[ \t]*([^\r\n]*)"),
        "allowance": find(r"allowance[ \t]*:[ \t]*([-+]?\d+(?:\.\d+)?)"),
        "header_feed": find(r"(?:^|\n)[ \t]*(?:\d+[ \t]+)?;[ \t]*Feed[ \t]*:[ \t]*([-+]?\d+(?:\.\d+)?)"),
        "header_z_feed": find(r"(?:^|\n)[ \t]*(?:\d+[ \t]+)?;[ \t]*Z[ \t]+Feed[ \t]*:[ \t]*([-+]?\d+(?:\.\d+)?)"),
    }


def parse_file():
    """Stream one NC file into metadata, motion blocks, and events."""
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with SOURCE.open("r", encoding="latin-1", errors="replace") as fh:
        return parse_lines(fh)


def parse_lines(source, *, source_path=None, output_dir=None, on_block=None, on_event=None):
    """Parse in program order, sending rows to callbacks or the existing CSV outputs."""
    if (on_block is None) != (on_event is None):
        raise ValueError("Provide both block and event callbacks")
    write_csv = on_block is None
    source_path = SOURCE if source_path is None else source_path
    output_dir = OUTPUT if output_dir is None else output_dir
    header = list(islice(source, 80))
    metadata = parse_metadata(header, source_path)
    metadata.update({"line_count": 0, "source_size_bytes": source_path.stat().st_size})
    file_name = metadata["file_name"]

    block_fields = [
        "file_name", "line_no", "nc_label", "nc_row_key", "raw_text", "motion_type", "x", "y", "z", "a", "c",
        "prev_x", "prev_y", "prev_z", "delta_x", "delta_y", "delta_z", "move_distance",
        "coordinate_frame", "coordinate_frame_id", "move_distance_status", "a_commanded", "c_commanded", "cycle_call", *CYCLE_FIELDS,
        "feed_rate", "effective_feed_rate", "feed_rate_command", "feed_rate_effective",
        "feed_rate_source_line", "feed_rate_is_inherited",
        "spindle_speed", "spindle_speed_command", "spindle_speed_effective", "spindle_speed_source_line",
        "spindle_speed_is_inherited", "tool_no", "is_rapid", "is_cutting",
    ]
    event_fields = [
        "file_name", "line_no", "nc_label", "nc_row_key", "event_key", "raw_text", "event_type",
        "source_record_type", "tool_no", "program_path", "spindle_speed", "spindle_speed_command",
        "spindle_speed_effective", "spindle_speed_source_line", "spindle_speed_is_inherited",
        "feed_rate", "feed_rate_command", "feed_rate_effective", "feed_rate_source_line",
        "feed_rate_is_inherited", "cycle_no", "label_no", "q_parameters", "m_code",
        "cycle_call", *CYCLE_FIELDS, "dwell_seconds",
    ]
    prev = {k: None for k in ("X", "Y", "Z", "A", "C")}
    q_parameters = {}
    xyz_axes = ("X", "Y", "Z")
    feed_state = FeedState()
    cycle_state = CycleState()
    workpiece_frame = WorkpieceFrameState()
    coordinate_frame = None
    effective_spindle = ""
    spindle_source_line = ""
    current_tool = ""
    metadata["motion_block_count"] = 0
    metadata["event_count"] = 0
    metadata["total_move_distance"] = 0.0
    metadata["known_distance_count"] = 0
    metadata["unresolved_distance_count"] = 0
    metadata["rapid_distance"] = 0.0
    metadata["feed_distance"] = 0.0
    metadata["unknown_count"] = 0

    with ExitStack() as files:
        if write_csv:
            def open_writer(name, fields):
                """Open a detailed CSV and return its row writer."""
                fh = files.enter_context((output_dir / name).open("w", newline="", encoding="utf-8-sig"))
                writer = csv.DictWriter(fh, fieldnames=fields)
                writer.writeheader()
                return writer.writerow

            on_block = open_writer("nc_blocks.csv", block_fields)
            on_event = open_writer("nc_events.csv", event_fields)
            on_error = open_writer("parse_errors.csv", ["line_no", "raw_text", "error"])
            on_unparsed = open_writer(
                "nc_unparsed.csv", ["file_name", "line_no", "nc_label", "nc_row_key", "raw_text", "reason"],
            )

        line_no = 0
        for line_no, raw in enumerate(chain(header, source), 1):
            raw_text = raw.rstrip("\r\n")
            prefix = NC_PREFIX_RE.match(raw_text)
            nc_label = prefix[1] if prefix and prefix[2] else ""
            nc_row_key = f"{file_name}::{line_no}"
            body = raw_text[prefix.end():].strip() if prefix else raw_text.strip()
            body_no_comment = body.split(";", 1)[0].strip()
            tokens = parse_tokens(body_no_comment)
            upper = body_no_comment.upper()
            is_linear = bool(LINEAR_RE.match(body_no_comment))
            axis_references = AXIS_Q_RE.findall(body_no_comment) if is_linear and "Q" in upper else ()
            axes = linear_axes(tokens, axis_references) if is_linear else set()
            is_motion = bool(axes)
            q_assignment = update_q_parameters(body_no_comment, q_parameters)
            definition_cycle_no = cycle_state.observe(body_no_comment, body.rstrip().endswith("~"))
            cycle_call = (99 in tokens.get("M", []) and (is_linear or upper.startswith("M"))) or bool(re.match(r"^CYCL\s+CALL\b", upper))
            dwell = DWELL_RE.fullmatch(body_no_comment) if definition_cycle_no == "9.1" else None
            is_event = (
                any(x in upper for x in (
                    "BEGIN PGM", "END PGM", "TOOL CALL", "CALL PGM",
                    "CYCL DEF", "PLANE", "LBL", "CALL LBL",
                ))
                or upper.startswith("M")
                or bool(Q_PARAM_RE.search(body_no_comment))
                or q_assignment
                or is_linear
                or cycle_call
                or bool(definition_cycle_no)
            )

            tool_call_match = TOOL_CALL_RE.search(body_no_comment)
            if tool_call_match:
                current_tool = tool_call_match.group(1)

            errors = []
            feed_command = parse_feed_token(body_no_comment, tokens, is_linear=is_linear)
            effective_feed, feed_source_line = feed_state.apply(feed_command, q_parameters, line_no)
            if feed_command != "" and effective_feed == "":
                errors.append(f"unresolved_feed_parameter: {feed_command}")
            xyz_commands = axes.intersection(xyz_axes)
            frame_changed = workpiece_frame.observe(upper, tokens)
            m_codes = tokens.get("M", [])
            if frame_changed and (
                coordinate_frame == "workpiece"
                or re.match(r"^CALL\s+(?:PGM|LBL)\b", upper)
                or 128 in m_codes or 129 in m_codes
            ):
                for axis in xyz_axes:
                    prev[axis] = None
            if xyz_commands:
                new_frame = "machine" if 91 in m_codes else "machine_reference" if 92 in m_codes else "workpiece"
                if new_frame != coordinate_frame:
                    for axis in xyz_axes:
                        prev[axis] = None
                coordinate_frame = new_frame
            frame_id = workpiece_frame.identify(coordinate_frame, bool(xyz_commands)) if is_motion else ""
            old = tuple(prev[axis] for axis in xyz_axes)
            if is_motion:
                errors.extend(update_coordinates(
                    body_no_comment, tokens, prev, q_parameters, axis_references=axis_references,
                ))
            if write_csv:
                for error in errors:
                    on_error({"line_no": line_no, "raw_text": raw_text, "error": error})
            spindle_command = tokens.get("S", [""])[-1] if is_linear or tool_call_match or re.match(r"^(?:M[34]\b|S[-+]?\d)", upper) else ""
            if spindle_command != "":
                effective_spindle = spindle_command
                spindle_source_line = line_no
            feed_is_inherited = int(feed_command == "" and feed_source_line != "")
            spindle_is_inherited = int(spindle_command == "" and effective_spindle != "")
            cycle_fields = cycle_state.call_fields(effective_spindle) if cycle_call else {}

            if is_motion:
                # Distances are XYZ-only and valid only for known positions in the same frame.
                if not xyz_commands:
                    delta, distance, distance_status = (0.0, 0.0, 0.0), 0.0, "rotary_only"
                elif all(old[i] is not None and prev[axis] is not None for i, axis in enumerate(xyz_axes) if axis in xyz_commands):
                    delta = tuple(prev[axis] - old[i] if axis in xyz_commands else 0.0 for i, axis in enumerate(xyz_axes))
                    distance, distance_status = math.sqrt(sum(v * v for v in delta)), "computed"
                else:
                    delta, distance, distance_status = ("", "", ""), "", "unresolved_position"
                rapid = int(effective_feed == "F MAX") if effective_feed != "" else ""
                row = {"file_name": file_name, "line_no": line_no, "nc_label": nc_label,
                            "nc_row_key": nc_row_key, "raw_text": raw_text, "motion_type": "L",
                            "feed_rate": effective_feed, "effective_feed_rate": effective_feed,
                            "feed_rate_command": feed_command, "feed_rate_effective": effective_feed,
                            "feed_rate_source_line": feed_source_line,
                            "feed_rate_is_inherited": feed_is_inherited,
                            "spindle_speed": spindle_command, "spindle_speed_command": spindle_command,
                            "spindle_speed_effective": effective_spindle,
                            "spindle_speed_source_line": spindle_source_line,
                            "spindle_speed_is_inherited": spindle_is_inherited,
                            "tool_no": current_tool, "is_rapid": rapid,
                            "is_cutting": int(not rapid) if rapid != "" else "", "move_distance": distance,
                            "coordinate_frame": coordinate_frame or "unknown", "coordinate_frame_id": frame_id,
                            "move_distance_status": distance_status,
                            "a_commanded": int("A" in axes), "c_commanded": int("C" in axes),
                            "cycle_call": int(cycle_call), **cycle_fields}
                # F MAX describes the positioning block, not the internal cutting motion of a cycle call.
                if cycle_call:
                    row["is_cutting"] = ""
                for key, col in (("X", "x"), ("Y", "y"), ("Z", "z"), ("A", "a"), ("C", "c")):
                    row[col] = prev[key] if prev[key] is not None else ""
                for i, col in enumerate(("delta_x", "delta_y", "delta_z")):
                    row[col] = delta[i]
                if old:
                    for i, col in enumerate(("prev_x", "prev_y", "prev_z")):
                        row[col] = old[i]
                on_block(row)
                metadata["motion_block_count"] += 1
                if distance != "":
                    metadata["total_move_distance"] += distance
                    metadata["rapid_distance"] += distance if rapid == 1 else 0.0
                    metadata["feed_distance"] += distance if rapid == 0 else 0.0
                    if distance_status == "computed":
                        metadata["known_distance_count"] += 1
                else:
                    metadata["unresolved_distance_count"] += 1
                for m_index, m_code in enumerate(tokens.get("M", []), 1):
                    on_event({
                        "file_name": file_name,
                        "line_no": line_no,
                        "nc_label": nc_label,
                        "nc_row_key": nc_row_key,
                        "event_key": f"{nc_row_key}::M{m_index}",
                        "raw_text": raw_text,
                        "event_type": "M_CODE_EMBEDDED",
                        "source_record_type": "BLOCK",
                        "tool_no": current_tool,
                        "program_path": "",
                        "spindle_speed": spindle_command,
                        "spindle_speed_command": spindle_command,
                        "spindle_speed_effective": effective_spindle,
                        "spindle_speed_source_line": spindle_source_line,
                        "spindle_speed_is_inherited": spindle_is_inherited,
                        "feed_rate": effective_feed,
                        "feed_rate_command": feed_command,
                        "feed_rate_effective": effective_feed,
                        "feed_rate_source_line": feed_source_line,
                        "feed_rate_is_inherited": feed_is_inherited,
                        "cycle_no": cycle_state.cycle_no if m_code == 99 else "",
                        "label_no": "",
                        "q_parameters": "",
                        "m_code": m_code,
                        "cycle_call": int(m_code == 99),
                        **(cycle_fields if m_code == 99 else {}),
                    })
                    metadata["event_count"] += 1
            elif is_event:
                if upper.startswith("BEGIN PGM"): event_type = "PROGRAM_START"
                elif upper.startswith("END PGM"): event_type = "PROGRAM_END"
                elif "TOOL CALL" in upper: event_type = "TOOL_CALL"
                elif PROGRAM_CALL_RE.search(body_no_comment): event_type = "PROGRAM_CALL"
                elif "CYCL DEF" in upper: event_type = "CYCLE"
                elif cycle_call and not tokens.get("M"): event_type = "CYCLE_CALL"
                elif "PLANE" in upper: event_type = "PLANE"
                elif "CALL LBL" in upper: event_type = "CALL_LABEL"
                elif "LBL" in upper: event_type = "LABEL"
                elif q_assignment or Q_PARAM_RE.search(body_no_comment) or definition_cycle_no: event_type = "Q_PARAMETER"
                elif is_linear and not tokens.get("M"): event_type = "SETTING"
                else: event_type = "M_CODE"
                parsed_event = parse_event_fields(body_no_comment, tokens)
                on_event({
                     "file_name": file_name,
                    "line_no": line_no,
                    "nc_label": nc_label,
                    "nc_row_key": nc_row_key,
                    "event_key": nc_row_key,
                    "raw_text": raw_text,
                    "event_type": event_type,
                    "source_record_type": "EVENT",
                    "tool_no": parsed_event["tool_no"],
                    "program_path": parsed_event["program_path"],
                    "spindle_speed": spindle_command,
                    "spindle_speed_command": spindle_command,
                    "spindle_speed_effective": effective_spindle,
                    "spindle_speed_source_line": spindle_source_line,
                    "spindle_speed_is_inherited": spindle_is_inherited,
                    "feed_rate": effective_feed,
                    "feed_rate_command": feed_command,
                    "feed_rate_effective": effective_feed,
                    "feed_rate_source_line": feed_source_line,
                    "feed_rate_is_inherited": feed_is_inherited,
                    "cycle_no": (cycle_state.cycle_no if cycle_call else definition_cycle_no) or parsed_event["cycle_no"],
                    "label_no": parsed_event["label_no"],
                    "q_parameters": parsed_event["q_parameters"],
                    "m_code": parsed_event["m_code"],
                    "cycle_call": int(cycle_call),
                    "dwell_seconds": float(dwell[1]) if dwell else "",
                    **cycle_fields,
                })
                metadata["event_count"] += 1
            elif body_no_comment and not body_no_comment.startswith(";") and not body_no_comment.startswith("*"):
                metadata["unknown_count"] += 1
                if write_csv:
                    on_unparsed({
                         "file_name": file_name,
                         "line_no": line_no,
                         "nc_label": nc_label,
                         "nc_row_key": nc_row_key,
                         "raw_text": raw_text,
                         "reason": "unrecognized_nc_line",
                    })

            if cycle_call:
                # Internal cycle axis motion is not part of the explicit L endpoint calculation.
                prev["Z"] = None

    metadata["line_count"] = line_no
    xyz_count = metadata["known_distance_count"] + metadata["unresolved_distance_count"]
    metadata["distance_known_ratio"] = metadata["known_distance_count"] / xyz_count if xyz_count else ""
    if metadata["unresolved_distance_count"] and not metadata["known_distance_count"]:
        metadata["total_move_distance"] = ""
    if write_csv:
        with (output_dir / "file_metadata.csv").open("w", newline="", encoding="utf-8-sig") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(metadata))
            writer.writeheader(); writer.writerow(metadata)
        for name in ("nc_blocks.csv", "nc_events.csv", "nc_unparsed.csv", "file_metadata.csv", "parse_errors.csv"):
            (output_dir / name).replace(output_dir / f"{source_path.name}_{name}")
    return metadata


def parse_folder(source_root, output_root):
    """Parse every .H file recursively and return the failed-file count."""
    global SOURCE, OUTPUT
    source_root = Path(source_root)
    output_root = Path(output_root)
    files = sorted(p for p in source_root.rglob("*") if p.is_file() and p.suffix.upper() == ".H")
    if not files:
        raise FileNotFoundError(f"No .H NC files found under: {source_root}")
    original_source, original_output = SOURCE, OUTPUT
    started_at = time.perf_counter()
    total_files = len(files)
    statistics = []
    management_dir = output_root / "_관리"
    management_dir.mkdir(parents=True, exist_ok=True)
    print(f"발견한 H 파일: {total_files}개", flush=True)
    try:
        for index, source in enumerate(files, 1):
            relative_parent = source.relative_to(source_root).parent
            file_folder_name = source.stem  # SS44.H -> SS44
            target_dir = output_root / relative_parent / file_folder_name
            target_dir.mkdir(parents=True, exist_ok=True)
            SOURCE, OUTPUT = source, target_dir
            file_started_at = time.perf_counter()
            try:
                metadata = parse_file()
                statistics.append({
                    "file_name": source.name,
                    "relative_path": str(source.relative_to(source_root)),
                    "output_folder": str(target_dir),
                    "status": "ok",
                    "elapsed_seconds": round(time.perf_counter() - file_started_at, 3),
                    "line_count": metadata.get("line_count", ""),
                    "motion_block_count": metadata.get("motion_block_count", ""),
                    "event_count": metadata.get("event_count", ""),
                    "unknown_count": metadata.get("unknown_count", ""),
                    "source_size_bytes": metadata.get("source_size_bytes", ""),
                    "total_move_distance": metadata.get("total_move_distance", ""),
                    "known_distance_count": metadata.get("known_distance_count", ""),
                    "unresolved_distance_count": metadata.get("unresolved_distance_count", ""),
                    "distance_known_ratio": metadata.get("distance_known_ratio", ""),
                    "rapid_distance": metadata.get("rapid_distance", ""),
                    "feed_distance": metadata.get("feed_distance", ""),
                    "error": "",
                })
            except Exception as exc:
                statistics.append({
                    "file_name": source.name,
                    "relative_path": str(source.relative_to(source_root)),
                    "output_folder": str(target_dir),
                    "status": "error",
                    "elapsed_seconds": round(time.perf_counter() - file_started_at, 3),
                    "line_count": "", "motion_block_count": "", "event_count": "",
                    "unknown_count": "", "source_size_bytes": source.stat().st_size,
                    "total_move_distance": "", "rapid_distance": "", "feed_distance": "", "unresolved_distance_count": "",
                    "known_distance_count": "", "distance_known_ratio": "",
                    "error": repr(exc),
                })
                print(f"[{index}/{total_files}] ERROR | {source.name} | {exc}", flush=True)
            elapsed = time.perf_counter() - started_at
            average = elapsed / index
            remaining = max(0, average * (total_files - index))
            percent = index / total_files * 100 if total_files else 100
            print(
                f"[{index}/{total_files}] {percent:6.2f}% | {source.name} | "
                f"경과 {elapsed / 60:.1f}분 | 예상 남은 시간 {remaining / 60:.1f}분",
                flush=True,
            )
        statistics_path = management_dir / "nc_parsing_statistics.csv"
        fields = [
            "file_name", "relative_path", "output_folder", "status", "elapsed_seconds",
            "line_count", "motion_block_count", "event_count", "unknown_count",
            "source_size_bytes", "total_move_distance", "rapid_distance", "feed_distance",
            "known_distance_count", "unresolved_distance_count", "distance_known_ratio", "error",
        ]
        with statistics_path.open("w", newline="", encoding="utf-8-sig") as fh:
            writer = csv.DictWriter(fh, fieldnames=fields)
            writer.writeheader()
            writer.writerows(statistics)
    finally:
        SOURCE, OUTPUT = original_source, original_output
    failed_count = sum(row["status"] == "error" for row in statistics)
    print(f"files={len(files)} failed={failed_count} output={output_root}")
    return failed_count


if __name__ == "__main__":
    input_path = Path(sys.argv[1]) if len(sys.argv) > 1 else SOURCE
    output_root = Path(sys.argv[2]) if len(sys.argv) > 2 else OUTPUT
    if input_path.is_dir():
        raise SystemExit(1 if parse_folder(input_path, output_root) else 0)
    else:
        input_root = SOURCE
        try:
            relative_parent = input_path.parent.relative_to(input_root)
        except ValueError:
            relative_parent = Path()
        SOURCE = input_path
        OUTPUT = output_root / relative_parent / input_path.stem
        OUTPUT.mkdir(parents=True, exist_ok=True)
        parse_file()
        print(f"output={OUTPUT}")
