from __future__ import annotations

import argparse
import csv
import re
import sys
from collections import defaultdict
from pathlib import Path


CODE_ROOT = Path(__file__).resolve().parents[1]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from common.paths import ANALYSIS_ROOT, NC_ROOT, RUNTIME_CSV_ROOT  # noqa: E402


SOURCE_NC_ROOT = NC_ROOT
DEFAULT_INPUT = ANALYSIS_ROOT / "preprocessing" / "program_machining_time.csv"
DEFAULT_OUTPUT = ANALYSIS_ROOT / "preprocessing" / "program_machining_time_with_process.csv"
DEFAULT_ISSUES_OUTPUT = ANALYSIS_ROOT / "preprocessing" / "program_mapping_issues.csv"
DEFAULT_EXECUTIONS_SOURCE = RUNTIME_CSV_ROOT / "runtime_program_executions.csv"

TOOL_CALL_RE = re.compile(r"\bTOOL\s+CALL\s+([+-]?\d+(?:\.\d+)?)\b", re.IGNORECASE)
PROGRAM_LABEL_RE = re.compile(r"^\s*(\d+)\s+(.*)$")

ISSUE_FIELDS = [
    "issue_type",
    "program_name",
    "program_file",
    "process_folder",
    "source_path",
    "candidate_source_paths",
    "execution_count",
    "cut_seconds_total",
    "mapping_status",
    "match_method",
    "match_score",
    "match_evidence",
    "action_required",
]


def normalize_program_file(value):
    """Normalize an NC filename for case-insensitive matching."""
    return Path(str(value or "").strip().replace("\\", "/")).name.casefold()


def to_int(value):
    """Convert a numeric text value to an integer when possible."""
    try:
        return int(float(str(value).strip()))
    except (TypeError, ValueError):
        return None


def read_nc_metadata(path):
    """Extract TOOL CALL numbers and the last executable program label from an NC file."""
    tool_nos = set()
    max_command_line = None
    with Path(path).open("r", encoding="utf-8-sig", errors="replace") as fh:
        for raw_line in fh:
            line = raw_line.strip()
            tool_match = TOOL_CALL_RE.search(line)
            if tool_match:
                tool_no = to_int(tool_match.group(1))
                if tool_no is not None:
                    tool_nos.add(tool_no)

            label_match = PROGRAM_LABEL_RE.match(line)
            if not label_match:
                continue
            body = label_match.group(2).strip()
            if not body or re.match(r"END(?:\s|$)", body, re.IGNORECASE):
                continue
            label = int(label_match.group(1))
            max_command_line = label if max_command_line is None else max(max_command_line, label)
    return {"tool_nos": tool_nos, "max_command_line": max_command_line}


def build_execution_index(executions_source):
    """Index runtime execution rows by normalized NC filename."""
    index = defaultdict(list)
    with Path(executions_source).open("r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        required = {"program_name", "end_reason", "tool_no", "max_program_line"}
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(
                "Runtime execution CSV missing required columns: "
                + ", ".join(sorted(missing))
            )
        for row in reader:
            file_key = normalize_program_file(row.get("program_name"))
            if file_key:
                index[file_key].append(row)
    return index


def resolve_duplicate_candidates(candidates, execution_rows, metadata_cache, source_root):
    """Resolve a duplicate filename using clean execution metadata without forcing ties."""
    clean_rows = [
        row
        for row in execution_rows
        if (row.get("end_reason") or "").strip().lower() == "program_change"
    ]
    rows_for_match = clean_rows or execution_rows
    evidence_scope = "clean_execution" if clean_rows else "interrupted_only"
    scored = []

    for process_folder, source_path in candidates:
        metadata = metadata_cache.setdefault(source_path, read_nc_metadata(source_root / source_path))
        score = 0
        evidence = []
        max_matches = sum(
            to_int(row.get("max_program_line")) == metadata["max_command_line"]
            for row in rows_for_match
            if to_int(row.get("max_program_line")) is not None
            and metadata["max_command_line"] is not None
        )
        tool_matches = sum(
            to_int(row.get("tool_no")) in metadata["tool_nos"]
            for row in rows_for_match
            if to_int(row.get("tool_no")) is not None and metadata["tool_nos"]
        )
        if max_matches:
            score += max_matches * 100
            evidence.append(f"max_program_line={metadata['max_command_line']} x{max_matches}")
        if tool_matches:
            score += tool_matches * 10
            evidence.append(f"tool_no in TOOL CALL x{tool_matches}")
        scored.append(
            {
                "process_folder": process_folder,
                "source_path": source_path,
                "score": score,
                "evidence": ", ".join(evidence) or "no matching execution metadata",
            }
        )

    best_score = max(item["score"] for item in scored) if scored else 0
    winners = [item for item in scored if item["score"] == best_score and best_score > 0]
    score_text = "; ".join(
        f"{item['source_path']}={item['score']} ({item['evidence']})" for item in scored
    )
    if len(winners) != 1:
        return None, "execution_metadata_ambiguous", best_score, f"{evidence_scope}; {score_text}"
    winner = winners[0]
    return winner, f"execution_metadata_{evidence_scope}", winner["score"], score_text


def build_source_index(source_root):
    """Index NC file names to their source process folders."""
    source_root = Path(source_root)
    index = defaultdict(list)
    for path in sorted(source_root.rglob("*.H")) + sorted(source_root.rglob("*.h")):
        relative = path.relative_to(source_root)
        if not relative.parts:
            continue
        process_folder = "/".join(relative.parts[:-1])
        candidate = (process_folder, str(relative).replace("\\", "/"))
        if candidate not in index[normalize_program_file(path.name)]:
            index[normalize_program_file(path.name)].append(candidate)
    return index


def build_issue_rows(target_rows, source_index):
    """Build rows for target-only, ambiguous, and NC-only program mappings."""
    issue_rows = []
    target_keys = {normalize_program_file(row.get("program_file")) for row in target_rows}

    for row in target_rows:
        status = row["mapping_status"]
        if status not in {"not_found", "ambiguous"}:
            continue
        issue_rows.append(
            {
                "issue_type": "actual_only" if status == "not_found" else "ambiguous",
                "program_name": row.get("program_name", ""),
                "program_file": row.get("program_file", ""),
                "process_folder": "",
                "source_path": "",
                "candidate_source_paths": row.get("candidate_source_paths", ""),
                "execution_count": row.get("execution_count", ""),
                "cut_seconds_total": row.get("cut_seconds_total", ""),
                "mapping_status": status,
                "match_method": row.get("match_method", ""),
                "match_score": row.get("match_score", ""),
                "match_evidence": row.get("match_evidence", ""),
                "action_required": (
                    "원본 NC 파일 또는 별칭 확인"
                    if status == "not_found"
                    else "공정 구분 기준 확인"
                ),
            }
        )

    for file_key, candidates in sorted(source_index.items()):
        if file_key in target_keys:
            continue
        for process_folder, source_path in sorted(candidates):
            issue_rows.append(
                {
                    "issue_type": "nc_only",
                    "program_name": "",
                    "program_file": Path(source_path).name,
                    "process_folder": process_folder,
                    "source_path": source_path,
                    "candidate_source_paths": source_path,
                    "execution_count": "",
                    "cut_seconds_total": "",
                    "mapping_status": "nc_only",
                    "action_required": "실행 이력 존재 여부 확인",
                }
            )
    return issue_rows


def enrich_target(input_path, output_path, issues_output, source_root, executions_source):
    """Create the process-aware target CSV and a separate mapping-issue CSV."""
    input_path = Path(input_path)
    output_path = Path(output_path)
    source_root = Path(source_root)
    executions_source = Path(executions_source)
    source_index = build_source_index(source_root)
    execution_index = build_execution_index(executions_source)
    metadata_cache = {}
    with input_path.open("r", newline="", encoding="utf-8-sig") as fh:
        reader = csv.DictReader(fh)
        rows = list(reader)
        fields = reader.fieldnames or []
    if "program_file" not in fields:
        raise ValueError("Target CSV must contain program_file")

    extra_fields = [
        "process_folder",
        "program_id",
        "mapping_status",
        "candidate_source_paths",
        "match_method",
        "match_score",
        "match_evidence",
    ]
    output_fields = fields + [field for field in extra_fields if field not in fields]
    counts = defaultdict(int)
    for row in rows:
        file_key = normalize_program_file(row.get("program_file"))
        candidates = source_index.get(file_key, [])
        paths = sorted({path for _, path in candidates})
        row["candidate_source_paths"] = ";".join(paths)
        if len(candidates) == 1:
            process_folder, source_path = candidates[0]
            row["process_folder"] = process_folder
            row["program_id"] = source_path
            row["mapping_status"] = "matched"
            row["match_method"] = "unique_filename"
            row["match_score"] = ""
            row["match_evidence"] = "unique NC filename"
        elif len(candidates) > 1:
            resolved, method, score, evidence = resolve_duplicate_candidates(
                candidates,
                execution_index.get(file_key, []),
                metadata_cache,
                source_root,
            )
            row["match_method"] = method
            row["match_score"] = score
            row["match_evidence"] = evidence
            if resolved:
                row["process_folder"] = resolved["process_folder"]
                row["program_id"] = resolved["source_path"]
                row["mapping_status"] = "matched"
            else:
                row["process_folder"] = ""
                row["program_id"] = ""
                row["mapping_status"] = "ambiguous"
        else:
            row["process_folder"] = ""
            row["program_id"] = ""
            row["mapping_status"] = "not_found"
            row["match_method"] = "no_filename_candidate"
            row["match_score"] = ""
            row["match_evidence"] = "no NC candidate"
        counts[row["mapping_status"]] += 1

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8-sig") as fh:
        writer = csv.DictWriter(fh, fieldnames=output_fields)
        writer.writeheader()
        writer.writerows(rows)

    issue_rows = build_issue_rows(rows, source_index)
    issues_output.parent.mkdir(parents=True, exist_ok=True)
    with issues_output.open("w", newline="", encoding="utf-8-sig") as fh:
        writer = csv.DictWriter(fh, fieldnames=ISSUE_FIELDS)
        writer.writeheader()
        writer.writerows(issue_rows)

    issue_counts = defaultdict(int)
    for row in issue_rows:
        issue_counts[row["issue_type"]] += 1
    print(f"target_rows={len(rows)}")
    print(f"matched={counts['matched']}")
    print(f"ambiguous={counts['ambiguous']}")
    print(f"not_found={counts['not_found']}")
    print(f"output={output_path}")
    print(f"issues_actual_only={issue_counts['actual_only']}")
    print(f"issues_ambiguous={issue_counts['ambiguous']}")
    print(f"issues_nc_only={issue_counts['nc_only']}")
    print(f"issues_output={issues_output}")


def main():
    """Parse paths and create a target CSV with process-aware IDs."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--issues-output", type=Path, default=DEFAULT_ISSUES_OUTPUT)
    parser.add_argument("--source-root", type=Path, default=SOURCE_NC_ROOT)
    parser.add_argument("--executions-source", type=Path, default=DEFAULT_EXECUTIONS_SOURCE)
    args = parser.parse_args()
    enrich_target(
        args.input,
        args.output,
        args.issues_output,
        args.source_root,
        args.executions_source,
    )


if __name__ == "__main__":
    main()
