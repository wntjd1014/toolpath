from __future__ import annotations

import argparse
import csv
import hashlib
import re
import sys
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path


CODE_ROOT = Path(__file__).resolve().parents[1]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from common.execution_runs import merge_execution_rows  # noqa: E402
from common.paths import ANALYSIS_ROOT, NC_ROOT, RUNTIME_CSV_ROOT  # noqa: E402


SOURCE_NC_ROOT = NC_ROOT
DEFAULT_INPUT = ANALYSIS_ROOT / "preprocessing" / "program_machining_time.csv"
DEFAULT_OUTPUT = ANALYSIS_ROOT / "preprocessing" / "program_machining_time_with_process.csv"
DEFAULT_ISSUES_OUTPUT = ANALYSIS_ROOT / "preprocessing" / "program_mapping_issues.csv"
DEFAULT_EXECUTIONS_SOURCE = RUNTIME_CSV_ROOT / "runtime_program_executions.csv"

# 중복 파일명에서 앞뒤 유일 매칭 공정을 사용할지 여부입니다.
USE_DUPLICATE_CONTEXT = True
_DUPLICATE_CONTEXT_LOOKAROUND = 250
KST = timezone(timedelta(hours=9))

TOOL_CALL_BYTES_RE = re.compile(rb"\bTOOL\s+CALL\s+([+-]?\d+(?:\.\d+)?)\b", re.IGNORECASE)
PROGRAM_LABEL_BYTES_RE = re.compile(rb"(?m)^[ \t]*(\d+)[ \t]+([^\r\n]*)")

ISSUE_FIELDS = [
    "issue_type",
    "program_name",
    "program_file",
    "process_folder",
    "source_path",
    "candidate_source_paths",
    "execution_count",
    "run_seconds_total",
    "run_minutes_total",
    "mapping_status",
    "match_method",
    "match_score",
    "match_evidence",
    "action_required",
]


def normalize_program_file(value):
    """Normalize an NC filename for case-insensitive matching."""
    return Path(str(value or "").strip().replace("\\", "/")).name.casefold()


def normalize_program_name(value):
    """Normalize a controller program path for exact target row matching."""
    return str(value or "").strip().replace("/", "\\").casefold()


def to_int(value):
    """Convert a numeric text value to an integer when possible."""
    try:
        return int(float(str(value).strip()))
    except (TypeError, ValueError):
        return None


def to_epoch(value):
    """Convert an epoch value to a float when possible."""
    try:
        return float(str(value).strip())
    except (TypeError, ValueError):
        return None


def to_float(value):
    """Convert a numeric text value to a float when possible."""
    try:
        return float(str(value).strip())
    except (TypeError, ValueError):
        return 0.0


def as_output_number(value):
    """Write integral aggregates as integers and other values as floats."""
    return int(value) if float(value).is_integer() else value


def epoch_to_kst(epoch):
    """Format epoch seconds as Korea Standard Time."""
    return datetime.fromtimestamp(int(epoch), tz=KST).strftime("%Y-%m-%d %H:%M:%S")


def read_nc_metadata(path):
    """Extract TOOL CALL numbers and the last executable program label from an NC file."""
    data = Path(path).read_bytes()
    tool_nos = {
        int(float(match.group(1)))
        for match in TOOL_CALL_BYTES_RE.finditer(data)
    }
    max_command_line = None
    for match in PROGRAM_LABEL_BYTES_RE.finditer(data):
        body = match.group(2).strip()
        if body and not re.match(rb"END(?:\s|$)", body, re.IGNORECASE):
            label = int(match.group(1))
            max_command_line = label if max_command_line is None else max(max_command_line, label)
    return {
        "tool_nos": tool_nos,
        "max_command_line": max_command_line,
        "file_size": Path(path).stat().st_size,
    }


def file_content_hash(path):
    """Calculate a SHA-256 hash for exact NC file-content comparison."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_execution_index(executions_source):
    """Index runtime execution rows and return their global time order."""
    index = defaultdict(list)
    with Path(executions_source).open("r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        required = {
            "program_name", "started_epoch", "end_reason", "tool_no", "max_program_line",
            "cut_seconds", "run_seconds", "setup_seconds", "alarm_seconds",
            "observed_seconds",
        }
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(
                "Runtime execution CSV missing required columns: "
                + ", ".join(sorted(missing))
            )
        rows = list(reader)
        for source_order, row in enumerate(rows):
            row["_source_order"] = source_order
            file_key = normalize_program_file(row.get("program_name"))
            if file_key:
                index[file_key].append(row)
    rows.sort(
        key=lambda row: (
            to_epoch(row.get("started_epoch")) is None,
            to_epoch(row.get("started_epoch"))
            if to_epoch(row.get("started_epoch")) is not None
            else row["_source_order"],
        )
    )
    for sequence, row in enumerate(rows):
        row["_sequence"] = sequence
    return index, rows


def nearest_unique_anchor(row, direction, ordered_rows, source_index, candidate_processes):
    """Find the nearest execution sharing exactly one candidate process."""
    sequence = row.get("_sequence")
    if sequence is None:
        return None
    step = -1 if direction == "previous" else 1
    start = sequence + step
    stop = (
        max(-1, sequence - _DUPLICATE_CONTEXT_LOOKAROUND)
        if step < 0
        else min(len(ordered_rows), sequence + _DUPLICATE_CONTEXT_LOOKAROUND + 1)
    )
    for position in range(start, stop, step):
        candidate_rows = source_index.get(
            normalize_program_file(ordered_rows[position].get("program_name")), []
        )
        shared_processes = candidate_processes & {
            process_folder for process_folder, _ in candidate_rows
        }
        if len(shared_processes) != 1:
            continue
        process_folder = next(iter(shared_processes))
        source_path = next(
            source_path
            for candidate_process, source_path in candidate_rows
            if candidate_process == process_folder
        )
        return process_folder, source_path
    return None


def infer_context_process(row, candidates, ordered_rows, source_index):
    """Infer a duplicate file's process from nearby unique NC executions."""
    candidate_processes = {process for process, _ in candidates}
    previous = nearest_unique_anchor(
        row, "previous", ordered_rows, source_index, candidate_processes
    )
    following = nearest_unique_anchor(
        row, "next", ordered_rows, source_index, candidate_processes
    )
    previous_process = previous[0] if previous and previous[0] in candidate_processes else None
    following_process = following[0] if following and following[0] in candidate_processes else None
    evidence = f"previous={previous[0] if previous else '-'}, next={following[0] if following else '-'}"

    if previous_process and following_process and previous_process != following_process:
        return None, f"context_conflict; {evidence}"
    if previous_process:
        return previous_process, f"context_previous; {evidence}"
    if following_process:
        return following_process, f"context_next; {evidence}"
    return None, f"context_no_candidate_anchor; {evidence}"


def candidates_have_identical_content(candidates, metadata_cache, source_root):
    """Return whether all duplicate NC candidates have identical content."""
    if len({(source_root / path).stat().st_size for _, path in candidates}) != 1:
        return None
    hashes = set()
    for _, source_path in candidates:
        if source_path not in metadata_cache:
            metadata_cache[source_path] = {}
        item = metadata_cache[source_path]
        if "content_hash" not in item:
            item["content_hash"] = file_content_hash(source_root / source_path)
        hashes.add(item["content_hash"])
    return len(hashes) == 1


def score_execution_row(row, candidates, metadata_cache, source_root):
    """Match one execution row to a duplicate candidate using controller metadata."""
    scored = []
    row_max_line = to_int(row.get("max_program_line"))
    row_tool_no = to_int(row.get("tool_no"))
    for process_folder, source_path in candidates:
        metadata = metadata_cache.setdefault(source_path, {})
        if "tool_nos" not in metadata:
            metadata.update(read_nc_metadata(source_root / source_path))
        score = 0
        evidence = []
        if row_max_line is not None and row_max_line == metadata["max_command_line"]:
            score += 100
            evidence.append(f"max_program_line={row_max_line}")
        if row_tool_no is not None and row_tool_no in metadata["tool_nos"]:
            score += 10
            evidence.append(f"tool_no={row_tool_no}")
        scored.append((score, process_folder, source_path, ", ".join(evidence)))

    best_score = max(item[0] for item in scored) if scored else 0
    winners = [item for item in scored if item[0] == best_score and best_score > 0]
    if len(winners) != 1:
        return None, "execution_metadata_ambiguous", "; ".join(
            f"{item[2]}={item[0]} ({item[3] or 'no match'})" for item in scored
        )
    _, process_folder, source_path, evidence = winners[0]
    return process_folder, "execution_metadata", evidence


def resolve_execution_process(
    row,
    candidates,
    ordered_execution_rows,
    source_index,
    metadata_cache,
    source_root,
):
    """Resolve one duplicate execution by metadata and nearby process context."""
    process_folder, method, evidence = score_execution_row(
        row, candidates, metadata_cache, source_root
    )
    if process_folder:
        source_path = next(path for process, path in candidates if process == process_folder)
        return process_folder, source_path, method, evidence

    if USE_DUPLICATE_CONTEXT:
        process_folder, context_evidence = infer_context_process(
            row, candidates, ordered_execution_rows, source_index
        )
        if process_folder:
            source_path = next(path for process, path in candidates if process == process_folder)
            return process_folder, source_path, "execution_context", context_evidence
    else:
        context_evidence = "context_disabled"
    if candidates_have_identical_content(candidates, metadata_cache, source_root):
        method = "identical_content_ambiguous"
        evidence = f"{evidence}; identical_file_content"
    return None, None, method, f"{evidence}; {context_evidence}"


TARGET_SUM_FIELDS = {
    "cut_seconds_total": "cut_seconds",
    "run_seconds_total": "run_seconds",
    "setup_seconds_total": "setup_seconds",
    "alarm_seconds_total": "alarm_seconds",
    "observed_seconds_total": "observed_seconds",
}


def aggregate_target_row(base_row, execution_rows):
    """Recalculate target metrics for one process-specific execution group."""
    result = dict(base_row)
    if not execution_rows:
        return result

    logical_rows = merge_execution_rows(execution_rows, TARGET_SUM_FIELDS.values())
    cuts = [to_float(row.get("cut_seconds")) for row in logical_rows]
    started = [to_epoch(row.get("started_epoch")) for row in logical_rows]
    ended = [
        to_epoch(row.get("ended_epoch") or row.get("last_seen_epoch"))
        for row in logical_rows
    ]
    started = [value for value in started if value is not None]
    ended = [value for value in ended if value is not None]
    execution_count = len(logical_rows)
    clean_count = sum(
        (row.get("end_reason") or "").strip().lower() == "program_change"
        for row in logical_rows
    )
    cut_total = sum(cuts)

    result["execution_count"] = execution_count
    if "raw_execution_count" in result:
        result["raw_execution_count"] = len(execution_rows)
    result["clean_execution_count"] = clean_count
    result["interrupted_execution_count"] = execution_count - clean_count
    result["cut_minutes_total"] = cut_total / 60
    result["cut_hours_total"] = cut_total / 3600
    result["cut_minutes_mean"] = cut_total / execution_count / 60 if execution_count else 0
    result["cut_seconds_min"] = as_output_number(min(cuts))
    result["cut_seconds_max"] = as_output_number(max(cuts))
    for target_field, source_field in TARGET_SUM_FIELDS.items():
        result[target_field] = as_output_number(
            sum(to_float(row.get(source_field)) for row in logical_rows)
        )
    result["run_minutes_total"] = to_float(result["run_seconds_total"]) / 60
    result["run_hours_total"] = to_float(result["run_seconds_total"]) / 3600
    if started:
        result["first_started_epoch"] = int(min(started))
        result["first_started_at_kst"] = epoch_to_kst(min(started))
    if ended:
        result["last_ended_epoch"] = int(max(ended))
        result["last_ended_at_kst"] = epoch_to_kst(max(ended))
    return result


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
                "run_seconds_total": row.get("run_seconds_total", ""),
                "run_minutes_total": row.get("run_minutes_total", ""),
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
                    "run_seconds_total": "",
                    "run_minutes_total": "",
                    "mapping_status": "nc_only",
                    "action_required": "실행 이력 존재 여부 확인",
                }
            )
    return issue_rows


def map_target_row(
    row,
    candidates,
    execution_index,
    ordered_execution_rows,
    source_index,
    metadata_cache,
    source_root,
):
    """Map one target row and split it when duplicate executions belong to multiple processes."""
    if len(candidates) == 1:
        process_folder, source_path = candidates[0]
        mapped = dict(row)
        mapped.update(
            {
                "process_folder": process_folder,
                "program_id": source_path,
                "mapping_status": "matched",
                "match_method": "unique_filename",
                "match_score": "",
                "match_evidence": "unique NC filename",
            }
        )
        return [mapped]

    file_key = normalize_program_file(row.get("program_file"))
    execution_rows = execution_index.get(file_key, [])
    if row.get("program_name"):
        target_name = normalize_program_name(row["program_name"])
        execution_rows = [
            item for item in execution_rows
            if normalize_program_name(item.get("program_name")) == target_name
        ]
    if not execution_rows:
        identical = candidates_have_identical_content(
            candidates, metadata_cache, source_root
        )
        mapped = dict(row)
        mapped.update(
            {
                "process_folder": "",
                "program_id": "",
                "mapping_status": "ambiguous",
                "match_method": (
                    "identical_content_no_execution_context"
                    if identical
                    else "no_matching_execution"
                ),
                "match_score": "",
                "match_evidence": (
                    "Identical NC contents but no execution context"
                    if identical
                    else "No execution rows for this controller program path"
                ),
            }
        )
        return [mapped]
    if execution_rows:
        grouped = defaultdict(list)
        unresolved = []
        methods = defaultdict(lambda: defaultdict(int))
        for execution_row in execution_rows:
            process_folder, source_path, method, evidence = resolve_execution_process(
                execution_row,
                candidates,
                ordered_execution_rows,
                source_index,
                metadata_cache,
                source_root,
            )
            if process_folder:
                grouped[(process_folder, source_path)].append(execution_row)
                methods[(process_folder, source_path)][method] += 1
            else:
                unresolved.append((execution_row, evidence))

        # A program may briefly report the preceding tool before its own TOOL CALL.
        if unresolved and len(grouped) == 1:
            only_key = next(iter(grouped))
            if (
                methods[only_key].get("execution_metadata")
                or methods[only_key].get("execution_context")
            ):
                grouped[only_key].extend(item for item, _ in unresolved)
                methods[only_key]["same_program_context"] += len(unresolved)
                unresolved.clear()

        mapped_rows = []
        for key, process_rows in grouped.items():
            process_folder, source_path = key
            mapped = aggregate_target_row(row, process_rows)
            method_counts = dict(methods[key])
            mapped.update(
                {
                    "process_folder": process_folder,
                    "program_id": source_path,
                    "mapping_status": "matched",
                    "match_method": (
                        "execution_context_split" if len(grouped) > 1
                        else next(iter(method_counts)) if len(method_counts) == 1
                        else "execution_mixed_evidence"
                    ),
                    "match_score": "",
                    "match_evidence": (
                        f"process={process_folder}; executions={len(process_rows)}; "
                        f"methods={method_counts}"
                    ),
                }
            )
            mapped_rows.append(mapped)
        if unresolved:
            mapped = aggregate_target_row(row, [item for item, _ in unresolved])
            mapped.update(
                {
                    "process_folder": "",
                    "program_id": "",
                    "mapping_status": "ambiguous",
                    "match_method": "unresolved_executions",
                    "match_score": "",
                    "match_evidence": (
                        f"unresolved_executions={len(unresolved)}; "
                        f"first_reason={unresolved[0][1]}"
                    ),
                }
            )
            mapped_rows.append(mapped)
        return mapped_rows


def enrich_target(input_path, output_path, issues_output, source_root, executions_source):
    """Create the process-aware target CSV and a separate mapping-issue CSV."""
    input_path = Path(input_path)
    output_path = Path(output_path)
    source_root = Path(source_root)
    executions_source = Path(executions_source)
    source_index = build_source_index(source_root)
    execution_index, ordered_execution_rows = build_execution_index(executions_source)
    metadata_cache = {}
    with input_path.open("r", newline="", encoding="utf-8-sig") as fh:
        reader = csv.DictReader(fh)
        rows = list(reader)
        fields = reader.fieldnames or []
    missing = {"program_name", "program_file"} - set(fields)
    if missing:
        raise ValueError(f"Target CSV missing required columns: {', '.join(sorted(missing))}")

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
    output_rows = []
    for row in rows:
        file_key = normalize_program_file(row.get("program_file"))
        candidates = source_index.get(file_key, [])
        paths = sorted({path for _, path in candidates})
        row["candidate_source_paths"] = ";".join(paths)
        if not candidates:
            row["process_folder"] = ""
            row["program_id"] = ""
            row["mapping_status"] = "not_found"
            row["match_method"] = "no_filename_candidate"
            row["match_score"] = ""
            row["match_evidence"] = "no NC candidate"
            mapped_rows = [row]
        else:
            mapped_rows = map_target_row(
                row,
                candidates,
                execution_index,
                ordered_execution_rows,
                source_index,
                metadata_cache,
                source_root,
            )
        output_rows.extend(mapped_rows)
        for mapped in mapped_rows:
            counts[mapped["mapping_status"]] += 1

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8-sig") as fh:
        writer = csv.DictWriter(fh, fieldnames=output_fields)
        writer.writeheader()
        writer.writerows(output_rows)

    issue_rows = build_issue_rows(output_rows, source_index)
    issues_output.parent.mkdir(parents=True, exist_ok=True)
    with issues_output.open("w", newline="", encoding="utf-8-sig") as fh:
        writer = csv.DictWriter(fh, fieldnames=ISSUE_FIELDS)
        writer.writeheader()
        writer.writerows(issue_rows)

    issue_counts = defaultdict(int)
    for row in issue_rows:
        issue_counts[row["issue_type"]] += 1
    print(f"target_rows={len(output_rows)}")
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
