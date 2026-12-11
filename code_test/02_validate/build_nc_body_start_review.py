"""Extract review candidates without changing cycle CSVs or Target selection.

Run: python code/02_validate/build_nc_body_start_review.py --output-json review.json
The first 400 physical lines are inspected; later operations are not exhaustively scanned.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from collections import Counter
from itertools import islice
from pathlib import Path


CODE_ROOT = Path(__file__).resolve().parents[1]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from common.nc_body import BEGIN_RE, BODY_START_SCAN_LINES, LABEL_RE, body_span_ratio, find_body_start  # noqa: E402


SCAN_LINES = BODY_START_SCAN_LINES


def decode_line(raw: bytes) -> str:
    """Decode one NC line while keeping Korean header comments readable."""
    for encoding in ("utf-8-sig", "cp949"):
        try:
            return raw.decode(encoding).rstrip("\r\n")
        except UnicodeDecodeError:
            continue
    return raw.decode("cp949", errors="replace").rstrip("\r\n")


def normalize_id(value: str) -> str:
    """Normalize a relative NC path for case-insensitive cycle matching."""
    return "/".join(part.strip() for part in value.replace("\\", "/").split("/") if part.strip()).casefold()


def inspect_program(path: Path, nc_root: Path, work_order: str) -> dict:
    """Find the first template marker and following XYZ approach command as a candidate."""
    with path.open("rb") as source:
        lines = [decode_line(raw) for raw in islice(source, SCAN_LINES)]
    body_start = find_body_start(lines)
    commands = []
    markers = []
    for line_no, raw in enumerate(lines, 1):
        match = LABEL_RE.match(raw)
        if not match:
            continue
        label, body = int(match[1]), match[2].strip()
        marker = BEGIN_RE.search(body) if body.startswith(";") else None
        if marker:
            markers.append((line_no, label, marker[1], raw))
        executable = body.split(";", 1)[0].strip()
        if executable and not executable.startswith("*"):
            commands.append((line_no, label, executable, raw))

    relative = path.relative_to(nc_root).as_posix()
    row = {
        "work_order": work_order,
        "process_folder": path.parent.relative_to(nc_root).as_posix(),
        "program_file": path.name,
        "candidate_status": "수동 검토 필요",
        "body_start_label": None,
        "begin_marker_label": None,
        "begin_marker_name": "",
        "body_start_raw_text": "",
        "following_command_1": "",
        "following_command_2": "",
        "review_note": "",
        "program_id": relative,
        "source_path": str(path),
        "begin_marker_raw_text": "",
        "previous_command": "",
        "tool_call_before_body": "",
        "begin_markers_in_prefix": len(markers),
        "scanned_physical_lines": len(lines),
        "detection_method": "unresolved",
    }
    if not markers:
        row["review_note"] = "첫 400행 안에서 가공 시작 주석을 찾지 못함"
        return row
    marker_line, marker_label, marker_name, marker_raw = markers[0]
    row.update(begin_marker_label=marker_label, begin_marker_name=marker_name,
               begin_marker_raw_text=marker_raw)
    next_marker_line = markers[1][0] if len(markers) > 1 else SCAN_LINES + 1
    following = [command for command in commands if marker_line < command[0] < next_marker_line]
    candidate_index = next((i for i, command in enumerate(following) if command[1] == body_start["body_start_label"]), None)
    if candidate_index is None:
        row["review_note"] = body_start["body_start_note"]
        row["detection_method"] = body_start["body_start_method"]
        return row
    candidate = following[candidate_index]
    before = [command for command in commands if command[0] < candidate[0]]
    tool_calls = [command for command in before if re.match(r"TOOL\s+CALL\b", command[2], re.I)]
    row.update(
        body_start_label=candidate[1], body_start_raw_text=candidate[3],
        previous_command=before[-1][3] if before else "",
        tool_call_before_body=tool_calls[-1][3] if tool_calls else "",
        detection_method="first_begin_marker_first_xyz_move",
    )
    for index, command in enumerate(following[candidate_index + 1:candidate_index + 3], 1):
        row[f"following_command_{index}"] = command[3]
    notes = [body_start["body_start_note"]]
    if len(markers) > 1:
        notes.append("첫 400행 안에 시작 주석 여러 개: 첫 가공 구간 사용")
    row["candidate_status"] = "규칙 일치 후보"
    row["review_note"] = "; ".join(notes)
    return row


def compare_cycles(path: Path, work_order: str, candidates: dict[str, dict]) -> list[dict]:
    """Compare original and candidate-body observation spans for existing cycle rows."""
    if not path.is_file():
        return []
    with path.open(encoding="utf-8-sig", newline="") as source:
        rows = list(csv.DictReader(source))
    comparisons = []
    for row in rows:
        candidate = candidates.get(normalize_id(row["program_id"]))
        start, last = int(row["start_line"]), int(row["last_line"])
        nc_end = int(row.get("nc_last_line") or 0)
        body_start = candidate["body_start_label"] if candidate else None
        old_span = (last - start) / nc_end * 100 if nc_end else None
        body_coverage = body_span_ratio(start, last, nc_end, body_start)
        body_span = body_coverage * 100 if body_coverage is not None else None
        old_pass = old_span >= 95 and last / nc_end >= 0.95 if old_span is not None else None
        new_pass = body_span >= 95 if body_span is not None else None
        comparison = "후보 미확정"
        if old_pass is not None and new_pass is not None:
            comparison = f"{'충족' if old_pass else '미달'} → {'충족' if new_pass else '미달'}"
        comparisons.append({
            "work_order": work_order, "process_folder": row["process_folder"],
            "program_file": row["program_file"], "cycle_no": int(row["cycle_no"]),
            "start_line": start, "last_line": last, "nc_last_line": nc_end or None,
            "body_start_label": body_start,
            "start_location": ("본체 진입 전/시작점" if start <= body_start else "본체 내부") if body_start is not None else "미확정",
            "original_span_percent": round(old_span, 4) if old_span is not None else None,
            "candidate_body_span_percent": round(body_span, 4) if body_span is not None else None,
            "line_rule_comparison": comparison,
            "run_minutes": round(float(row["run_seconds"]) / 60, 4),
            "review_note": "마지막 라인이 최대 도달 라인보다 작음: 리셋 여부 검토" if last < int(row["max_line"]) else "",
            "candidate_status": candidate["candidate_status"] if candidate else "수동 검토 필요",
            "program_id": row["program_id"],
            "source_path": str(path),
        })
    return comparisons


def build_review(work_root: Path) -> dict:
    """Build all-work-order NC candidates and cycle comparisons in memory."""
    programs, comparisons = [], []
    for job in sorted((work_root / "data").iterdir()):
        nc_root = job / "nc data"
        if not nc_root.is_dir():
            continue
        candidates = [inspect_program(path, nc_root, job.name)
                      for path in sorted(nc_root.rglob("*")) if path.is_file() and path.suffix.casefold() == ".h"]
        programs.extend(candidates)
        comparisons.extend(compare_cycles(
            work_root / "analysis" / job.name / "validation" / "program_cycle_details.csv",
            job.name, {normalize_id(row["program_id"]): row for row in candidates},
        ))
    assert len({(row["work_order"], normalize_id(row["program_id"])) for row in programs}) == len(programs)
    return {"programs": programs, "cycles": comparisons,
            "program_counts": dict(Counter(row["work_order"] for row in programs)),
            "status_counts": dict(Counter(row["candidate_status"] for row in programs)),
            "cycle_comparison_counts": dict(Counter(row["line_rule_comparison"] for row in comparisons))}


def main() -> None:
    """Extract review data to JSON for a review table without updating pipeline outputs."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-root", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--output-json", type=Path, required=True)
    args = parser.parse_args()
    payload = build_review(args.work_root)
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({key: value for key, value in payload.items() if key not in {"programs", "cycles"}}, ensure_ascii=False))


if __name__ == "__main__":
    main()
