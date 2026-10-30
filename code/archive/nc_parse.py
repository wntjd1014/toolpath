from pathlib import Path
import csv
import re
import sys


CODE_ROOT = Path(__file__).resolve().parents[1]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from common.paths import NC_ROOT, TEST_ROOT  # noqa: E402


SOURCE = NC_ROOT / "3축정삭"
OUTPUT = TEST_ROOT / "nc_parse_output_SS44"

TOKEN_RE = re.compile(r"(?<![A-Z])([A-Z]+)([-+]?(?:\d+(?:\.\d*)?|\.\d+))", re.I)
COMMENT_RE = re.compile(r";.*$|\([^)]*\)")


def read_lines(path):
    """Read one NC file with a practical encoding fallback."""
    # NC headers may mix Korean bytes with ASCII toolpath; replacement keeps rows parseable.
    return "latin-1-replace", path.open("r", encoding="latin-1", errors="replace")


def parse_file(path, detail_dir, error_writer):
    """Stream-parse one Heidenhain NC file and write its row-level CSV."""
    relative = path.relative_to(SOURCE)
    out = detail_dir / (str(relative).replace("\\", "__").replace("/", "__") + ".csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "file_name", "relative_path", "line_no", "raw_text", "command_type",
        "x", "y", "z", "a", "c", "feed_rate", "spindle_speed", "tool_no",
        "g_code", "m_code", "cycle_no", "q_parameters", "label_no",
        "is_comment", "is_rapid", "parse_status", "encoding",
    ]
    summary = {
        "file_name": path.name, "relative_path": str(relative), "encoding": "",
        "line_count": 0, "motion_line_count": 0, "comment_line_count": 0,
        "unknown_line_count": 0, "tool_change_count": 0, "tool_count": 0,
        "cycle_count": 0, "label_count": 0, "rapid_move_count": 0,
        "total_move_distance": 0.0, "rapid_distance": 0.0, "feed_distance": 0.0,
        "x_min": "", "x_max": "", "y_min": "", "y_max": "", "z_min": "", "z_max": "",
        "feed_min": "", "feed_max": "", "feed_mean": "", "spindle_min": "", "spindle_max": "",
        "uses_a_axis": 0, "uses_c_axis": 0, "allowance": "", "parse_error_count": 0,
    }
    feeds, spindles, tools = [], [], set()
    previous = {k: None for k in ("X", "Y", "Z", "A", "C", "F", "S", "T")}
    points = []
    encoding, fh = read_lines(path)
    try:
        summary["encoding"] = encoding
        with out.open("w", newline="", encoding="utf-8-sig") as out_fh:
            writer = csv.DictWriter(out_fh, fieldnames=fields)
            writer.writeheader()
            for line_no, raw in enumerate(fh, 1):
                text = raw.rstrip("\r\n")
                stripped = text.strip()
                summary["line_count"] += 1
                body = COMMENT_RE.sub("", stripped).strip()
                body = re.sub(r"^\d+\s+", "", body)
                is_comment = not body
                tokens = [(k.upper(), float(v)) for k, v in TOKEN_RE.findall(body)]
                values = {}
                for key, value in tokens:
                    values.setdefault(key, []).append(value)
                command = "COMMENT" if is_comment else "UNKNOWN"
                if re.match(r"^L(?:\s|$)", body, re.I):
                    command = "MOTION"
                elif "CYCL DEF" in body.upper():
                    command = "CYCLE"
                elif "LBL" in body.upper():
                    command = "LABEL"
                elif "TOOL CALL" in body.upper() or " T" in (" " + body.upper()):
                    command = "TOOL"
                elif body.startswith("M"):
                    command = "M_CODE"
                if command == "MOTION":
                    summary["motion_line_count"] += 1
                elif command == "COMMENT":
                    summary["comment_line_count"] += 1
                elif command == "UNKNOWN":
                    summary["unknown_line_count"] += 1
                for key in previous:
                    if key in values:
                        previous[key] = values[key][-1]
                if "T" in values:
                    tools.add(int(values["T"][-1]))
                if "F" in values:
                    feeds.append(values["F"][-1])
                if "S" in values:
                    spindles.append(values["S"][-1])
                if "A" in values:
                    summary["uses_a_axis"] = 1
                if "C" in values:
                    summary["uses_c_axis"] = 1
                if "CYCL DEF" in body.upper():
                    summary["cycle_count"] += 1
                if "LBL" in body.upper():
                    summary["label_count"] += 1
                if "M6" in body.upper() or "TOOL CALL" in body.upper():
                    summary["tool_change_count"] += 1
                if "allowance" in body.lower():
                    match = re.search(r"allowance\s*:\s*([-+]?\d+(?:\.\d+)?)", body, re.I)
                    if match:
                        summary["allowance"] = match.group(1)
                if command == "MOTION" and any(k in values for k in ("X", "Y", "Z")):
                    current = tuple(previous[k] for k in ("X", "Y", "Z"))
                    if all(v is not None for v in current):
                        points.append(current)
                        if len(points) > 1:
                            p, q = points[-2], points[-1]
                            distance = sum((q[i] - p[i]) ** 2 for i in range(3)) ** 0.5
                            summary["total_move_distance"] += distance
                            rapid = "F MAX" in body.upper() or "M91" in body.upper()
                            if rapid:
                                summary["rapid_distance"] += distance
                                summary["rapid_move_count"] += 1
                            else:
                                summary["feed_distance"] += distance
                row = {k: "" for k in fields}
                row.update({"file_name": path.name, "relative_path": str(relative), "line_no": line_no,
                            "raw_text": text, "command_type": command, "is_comment": int(is_comment),
                            "is_rapid": int("F MAX" in body.upper() or "M91" in body.upper()),
                            "parse_status": "ok", "encoding": encoding})
                for key, col in (("X", "x"), ("Y", "y"), ("Z", "z"), ("A", "a"), ("C", "c"),
                                 ("F", "feed_rate"), ("S", "spindle_speed"), ("T", "tool_no"),
                                 ("G", "g_code"), ("M", "m_code")):
                    if key in values:
                        row[col] = values[key][-1]
                row["cycle_no"] = values.get("CYCL", [""])[-1] if "CYCL" in values else ""
                row["q_parameters"] = ";".join(f"{k}={v}" for k, vals in values.items() if k == "Q" for v in vals)
                row["label_no"] = values.get("LBL", [""])[-1] if "LBL" in values else ""
                writer.writerow(row)
    finally:
        fh.close()
    summary["tool_count"] = len(tools)
    for key, vals in (("feed_min", feeds), ("spindle_min", spindles)):
        if vals:
            summary[key] = min(vals)
            summary[key.replace("_min", "_max")] = max(vals)
            summary[key.replace("_min", "_mean")] = sum(vals) / len(vals)
    return summary


def main():
    """Parse all .H files and write detail, summary, and error CSVs."""
    OUTPUT.mkdir(parents=True, exist_ok=True)
    detail_dir = OUTPUT / "lines"
    files = sorted({p for p in SOURCE.rglob("*") if p.is_file() and p.suffix.upper() == ".H" and p.name.upper() == "SS44.H"})
    summaries, errors = [], []
    for path in files:
        try:
            summaries.append(parse_file(path, detail_dir, errors))
        except Exception as exc:
            errors.append({"file_name": path.name, "relative_path": str(path.relative_to(SOURCE)), "error": repr(exc)})
    if summaries:
        with (OUTPUT / "nc_program_features.csv").open("w", newline="", encoding="utf-8-sig") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(summaries[0]))
            writer.writeheader(); writer.writerows(summaries)
    with (OUTPUT / "nc_parse_errors.csv").open("w", newline="", encoding="utf-8-sig") as fh:
        writer = csv.DictWriter(fh, fieldnames=["file_name", "relative_path", "error"])
        writer.writeheader(); writer.writerows(errors)
    print(f"files={len(files)} parsed={len(summaries)} errors={len(errors)} output={OUTPUT}")


if __name__ == "__main__":
    main()
