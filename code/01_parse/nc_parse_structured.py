from pathlib import Path
import csv
import math
import re
import sys
import time


CODE_ROOT = Path(__file__).resolve().parents[1]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from common.paths import ANALYSIS_ROOT, NC_ROOT  # noqa: E402


SOURCE = NC_ROOT
OUTPUT = ANALYSIS_ROOT / "nc data"
TOKEN_RE = re.compile(r"(?<![A-Z])([A-Z]+)([-+]?(?:\d+(?:\.\d*)?|\.\d+))", re.I)
NC_LABEL_RE = re.compile(r"^\s*(\d+)\s+")
F_MAX_RE = re.compile(r"\bF\s*MAX\b", re.I)
TOOL_CALL_RE = re.compile(r"\bTOOL\s+CALL\s+(\d+)", re.I)
PROGRAM_CALL_RE = re.compile(r"\bCALL\s+PGM\s+(.+)$", re.I)
CYCLE_RE = re.compile(r"\bCYCL\s+DEF\s+([0-9]+(?:\.[0-9]+)?)", re.I)
LABEL_RE = re.compile(r"\bLBL\s+(\d+)", re.I)
Q_PARAM_RE = re.compile(r"\bQ\d+\s*=\s*[-+]?(?:\d+(?:\.\d*)?|\.\d+)", re.I)


def parse_tokens(text):
    """Extract numeric NC tokens such as X, Y, Z, F, S, M, and T."""
    values = {}
    for key, value in TOKEN_RE.findall(text):
        values.setdefault(key.upper(), []).append(float(value))
    return values


def parse_nc_label(raw_text):
    """Extract the numeric NC label while preserving physical line_no separately."""
    match = NC_LABEL_RE.match(raw_text)
    return match.group(1) if match else ""


def parse_feed_token(text, tokens):
    """Return the feed token as a number string or the literal F MAX."""
    if F_MAX_RE.search(text):
        return "F MAX"
    return tokens.get("F", [""])[-1]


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


def parse_metadata(lines):
    """Extract one-time program metadata from header comments."""
    text = "\n".join(lines[:80])
    def find(pattern):
        match = re.search(pattern, text, re.I)
        return match.group(1).strip() if match else ""
    return {
        "file_name": SOURCE.name,
        "source_path": str(SOURCE),
        "program_name": find(r"BEGIN\s+PGM\s+([^\s]+)"),
        "machine_id": find(r"(?:;\s*)?(DINO_MAX#?3)") or "DINO_MAX#3",
        "work_order_no": find(r"JOB\s+NO\s*:\s*([^\r\n]+)"),
        "date": find(r"Date\s*:\s*([^\r\n]+)"),
        "unit": find(r"BEGIN\s+PGM\s+[^\s]+\s+([^\s]+)"),
        "tool_name": find(r"TNAME\s*:\s*([^\r\n]+)"),
        "allowance": find(r"allowance\s*:\s*([-+]?\d+(?:\.\d+)?)"),
        "header_feed": find(r"(?:^|\n)\s*(?:\d+\s+)?;\s*Feed\s*:\s*([-+]?\d+(?:\.\d+)?)"),
        "header_z_feed": find(r"(?:^|\n)\s*(?:\d+\s+)?;\s*Z\s+Feed\s*:\s*([-+]?\d+(?:\.\d+)?)"),
    }


def parse_file():
    """Stream one NC file into metadata, motion blocks, and events."""
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with SOURCE.open("r", encoding="latin-1", errors="replace") as fh:
        lines = fh.readlines()
    metadata = parse_metadata(lines)
    metadata.update({"line_count": len(lines), "source_size_bytes": SOURCE.stat().st_size})

    block_fields = [
        "file_name", "line_no", "nc_label", "nc_row_key", "raw_text", "motion_type", "x", "y", "z", "a", "c",
        "prev_x", "prev_y", "prev_z", "delta_x", "delta_y", "delta_z", "move_distance",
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
    ]
    prev = {k: None for k in ("X", "Y", "Z", "A", "C")}
    effective_feed = ""
    feed_source_line = ""
    effective_spindle = ""
    spindle_source_line = ""
    current_tool = ""
    parse_file.last_point = None
    metadata["motion_block_count"] = 0
    metadata["event_count"] = 0
    metadata["total_move_distance"] = 0.0
    metadata["rapid_distance"] = 0.0
    metadata["feed_distance"] = 0.0
    metadata["unknown_count"] = 0

    with (OUTPUT / "nc_blocks.csv").open("w", newline="", encoding="utf-8-sig") as block_fh, \
         (OUTPUT / "nc_events.csv").open("w", newline="", encoding="utf-8-sig") as event_fh, \
         (OUTPUT / "parse_errors.csv").open("w", newline="", encoding="utf-8-sig") as error_fh, \
         (OUTPUT / "nc_unparsed.csv").open("w", newline="", encoding="utf-8-sig") as unparsed_fh:
        bw = csv.DictWriter(block_fh, fieldnames=block_fields); bw.writeheader()
        ew = csv.DictWriter(event_fh, fieldnames=event_fields); ew.writeheader()
        errw = csv.DictWriter(error_fh, fieldnames=["line_no", "raw_text", "error"]); errw.writeheader()
        unw = csv.DictWriter(
            unparsed_fh,
            fieldnames=["file_name", "line_no", "nc_label", "nc_row_key", "raw_text", "reason"],
        )
        unw.writeheader()

        for line_no, raw in enumerate(lines, 1):
            raw_text = raw.rstrip("\r\n")
            nc_label = parse_nc_label(raw_text)
            nc_row_key = f"{SOURCE.name}::{line_no}"
            body = re.sub(r"^\s*\d+\s+", "", raw_text.strip())
            body_no_comment = body.split(";", 1)[0].strip()
            tokens = parse_tokens(body_no_comment)
            upper = body_no_comment.upper()
            is_motion = bool(re.match(r"^L(?:\s|$)", body_no_comment, re.I))
            is_event = (
                any(x in upper for x in (
                    "BEGIN PGM", "END PGM", "TOOL CALL", "CALL PGM",
                    "CYCL DEF", "PLANE", "LBL", "CALL LBL",
                ))
                or upper.startswith("M")
                or bool(Q_PARAM_RE.search(body_no_comment))
            )

            tool_call_match = TOOL_CALL_RE.search(body_no_comment)
            if tool_call_match:
                current_tool = tool_call_match.group(1)

            for key in prev:
                if key in tokens:
                    prev[key] = tokens[key][-1]
            feed_command = parse_feed_token(body_no_comment, tokens)
            if feed_command != "":
                effective_feed = feed_command
                feed_source_line = line_no
            spindle_command = tokens.get("S", [""])[-1]
            if spindle_command != "":
                effective_spindle = spindle_command
                spindle_source_line = line_no
            feed_is_inherited = int(feed_command == "" and effective_feed != "")
            spindle_is_inherited = int(spindle_command == "" and effective_spindle != "")

            if is_motion and any(prev[k] is not None for k in ("X", "Y", "Z")):
                current = tuple(prev[k] if prev[k] is not None else 0.0 for k in ("X", "Y", "Z"))
                old = getattr(parse_file, "last_point", None)
                delta = tuple(current[i] - old[i] for i in range(3)) if old else ("", "", "")
                distance = math.sqrt(sum(v * v for v in delta)) if old else 0.0
                rapid = int("F MAX" in body_no_comment.upper() or "M91" in body_no_comment.upper())
                row = {k: "" for k in block_fields}
                row.update({"file_name": SOURCE.name, "line_no": line_no, "nc_label": nc_label,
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
                            "is_cutting": int(not rapid), "move_distance": distance})
                for key, col in (("X", "x"), ("Y", "y"), ("Z", "z"), ("A", "a"), ("C", "c")):
                    row[col] = prev[key] if prev[key] is not None else ""
                for i, col in enumerate(("delta_x", "delta_y", "delta_z")):
                    row[col] = delta[i]
                if old:
                    for i, col in enumerate(("prev_x", "prev_y", "prev_z")):
                        row[col] = old[i]
                bw.writerow(row)
                parse_file.last_point = current
                metadata["motion_block_count"] += 1
                metadata["total_move_distance"] += distance
                metadata["rapid_distance"] += distance if rapid else 0.0
                metadata["feed_distance"] += distance if not rapid else 0.0
                for m_index, m_code in enumerate(tokens.get("M", []), 1):
                    ew.writerow({
                        "file_name": SOURCE.name,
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
                        "cycle_no": "",
                        "label_no": "",
                        "q_parameters": "",
                        "m_code": m_code,
                    })
                    metadata["event_count"] += 1
            elif is_event:
                if upper.startswith("BEGIN PGM"): event_type = "PROGRAM_START"
                elif upper.startswith("END PGM"): event_type = "PROGRAM_END"
                elif "TOOL CALL" in upper: event_type = "TOOL_CALL"
                elif PROGRAM_CALL_RE.search(body_no_comment): event_type = "PROGRAM_CALL"
                elif "CYCL DEF" in upper: event_type = "CYCLE"
                elif "PLANE" in upper: event_type = "PLANE"
                elif "CALL LBL" in upper: event_type = "CALL_LABEL"
                elif "LBL" in upper: event_type = "LABEL"
                elif Q_PARAM_RE.search(body_no_comment): event_type = "Q_PARAMETER"
                else: event_type = "M_CODE"
                parsed_event = parse_event_fields(body_no_comment, tokens)
                ew.writerow({
                    "file_name": SOURCE.name,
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
                    "cycle_no": parsed_event["cycle_no"],
                    "label_no": parsed_event["label_no"],
                    "q_parameters": parsed_event["q_parameters"],
                    "m_code": parsed_event["m_code"],
                })
                metadata["event_count"] += 1
            elif body_no_comment and not body_no_comment.startswith(";") and not body_no_comment.startswith("*"):
                metadata["unknown_count"] += 1
                unw.writerow({
                    "file_name": SOURCE.name,
                    "line_no": line_no,
                    "nc_label": nc_label,
                    "nc_row_key": nc_row_key,
                    "raw_text": raw_text,
                    "reason": "unrecognized_nc_line",
                })

    parse_file.last_point = None
    with (OUTPUT / "file_metadata.csv").open("w", newline="", encoding="utf-8-sig") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(metadata))
        writer.writeheader(); writer.writerow(metadata)
    return metadata


def parse_folder(source_root, output_root):
    """Parse every .H file recursively and mirror its folder structure in output_root."""
    global SOURCE, OUTPUT
    source_root = Path(source_root)
    output_root = Path(output_root)
    files = sorted(p for p in source_root.rglob("*") if p.is_file() and p.suffix.upper() == ".H")
    original_source, original_output = SOURCE, OUTPUT
    output_names = ("nc_blocks.csv", "nc_events.csv", "nc_unparsed.csv", "file_metadata.csv", "parse_errors.csv")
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
                for name in output_names:
                    generated = target_dir / name
                    if generated.exists():
                        generated.replace(target_dir / f"{source.name}_{name}")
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
                    "total_move_distance": "", "rapid_distance": "", "feed_distance": "",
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
            "source_size_bytes", "total_move_distance", "rapid_distance", "feed_distance", "error",
        ]
        with statistics_path.open("w", newline="", encoding="utf-8-sig") as fh:
            writer = csv.DictWriter(fh, fieldnames=fields)
            writer.writeheader()
            writer.writerows(statistics)
    finally:
        SOURCE, OUTPUT = original_source, original_output
    print(f"files={len(files)} output={output_root}")


if __name__ == "__main__":
    input_path = Path(sys.argv[1]) if len(sys.argv) > 1 else SOURCE
    output_root = Path(sys.argv[2]) if len(sys.argv) > 2 else OUTPUT
    if input_path.is_dir():
        parse_folder(input_path, output_root)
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
