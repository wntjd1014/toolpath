from __future__ import annotations

import argparse
import csv
import sys
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path


CODE_ROOT = Path(__file__).resolve().parents[1]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from common.execution_runs import merge_execution_rows  # noqa: E402
from common.paths import NC_ROOT, PREPROCESSING_ROOT, RUNTIME_CSV_ROOT  # noqa: E402
from common import process_mapping  # noqa: E402


SOURCE_NC_ROOT = NC_ROOT
DEFAULT_INPUT = PREPROCESSING_ROOT / "program_machining_time.csv"
DEFAULT_OUTPUT = PREPROCESSING_ROOT / "program_machining_time_with_process.csv"
DEFAULT_ISSUES_OUTPUT = PREPROCESSING_ROOT / "program_mapping_issues.csv"
DEFAULT_OVERRIDES = PREPROCESSING_ROOT / "program_mapping_overrides.csv"
DEFAULT_TRANSITION_REVIEW_OUTPUT = PREPROCESSING_ROOT / "program_transition_review.csv"
DEFAULT_EXECUTIONS_SOURCE = RUNTIME_CSV_ROOT / "runtime_program_executions.csv"

KST = timezone(timedelta(hours=9))
resolve_execution_process = process_mapping.resolve_execution_process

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

TRANSITION_REVIEW_FIELDS = [
    "program_name",
    "program_file",
    "process_folder",
    "program_id",
    "raw_execution_count",
    "execution_count",
    "match_method",
    "match_evidence",
    "action_required",
]


def normalize_program_file(value):
    """Normalize an NC filename for case-insensitive matching."""
    return Path(str(value or "").strip().replace("\\", "/")).name.casefold()


def normalize_program_name(value):
    """Normalize a controller program path for exact target row matching."""
    return str(value or "").strip().replace("/", "\\").casefold()


def normalize_process_folder(value):
    """Normalize a process folder for case-insensitive path comparison."""
    return "/".join(
        part.strip()
        for part in str(value or "").replace("\\", "/").split("/")
        if part.strip()
    ).casefold()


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


def read_mapping_overrides(overrides_path, source_index):
    """Read validated manual mappings for duplicate NC filenames when automatic evidence is insufficient."""
    overrides_path = Path(overrides_path) if overrides_path else None
    if overrides_path is None or not overrides_path.exists():
        return {}

    with overrides_path.open("r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        required = {"program_file", "process_folder"}
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Override CSV missing columns: {', '.join(sorted(missing))}")
        rows = list(reader)

    overrides = {}
    for row in rows:
        file_key = normalize_program_file(row.get("program_file"))
        process_key = normalize_process_folder(row.get("process_folder"))
        if not file_key or not process_key:
            continue
        if file_key in overrides:
            raise ValueError(f"Duplicate override program_file: {row.get('program_file')}")
        match = next(
            (
                (process_folder, source_path)
                for process_folder, source_path in source_index.get(file_key, [])
                if normalize_process_folder(process_folder) == process_key
            ),
            None,
        )
        if match is None:
            raise ValueError(
                f"Override process folder not found for {row.get('program_file')}: "
                f"{row.get('process_folder')}"
            )
        process_folder, source_path = match
        overrides[file_key] = {
            "process_folder": process_folder,
            "source_path": source_path,
            "reason": str(row.get("reason") or "").strip(),
        }
    return overrides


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
    execution_mappings=None,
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
        mapped = dict(row)
        mapped.update(
            {
                "process_folder": "",
                "program_id": "",
                "mapping_status": "ambiguous",
                "match_method": "no_matching_execution",
                "match_score": "",
                "match_evidence": "No execution rows for this controller program path",
            }
        )
        return [mapped]
    if execution_rows:
        grouped = defaultdict(list)
        unresolved = []
        methods = defaultdict(lambda: defaultdict(int))
        for execution_row in execution_rows:
            mapping = execution_mappings.get(execution_row.get("_sequence")) if execution_mappings is not None else None
            if mapping is None:
                mapping = process_mapping.resolve_execution_process(
                    execution_row, candidates, ordered_execution_rows, source_index, metadata_cache, source_root,
                )
            process_folder, source_path, method, evidence = mapping
            if process_folder:
                grouped[(process_folder, source_path)].append(execution_row)
                methods[(process_folder, source_path)][method] += 1
            else:
                unresolved.append((execution_row, evidence))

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


def map_override_row(row, override):
    """Apply a validated manual process mapping to one aggregated target row."""
    mapped = dict(row)
    mapped.update(
        {
            "process_folder": override["process_folder"],
            "program_id": override["source_path"],
            "mapping_status": "matched",
            "match_method": "manual_override",
            "match_score": "",
            "match_evidence": override["reason"] or "Validated manual mapping override",
        }
    )
    return [mapped]


def build_transition_review_rows(target_rows):
    """List target programs whose boundary execution rows were absorbed into one process."""
    review_rows = []
    for row in target_rows:
        if "same_program_context" not in str(row.get("match_evidence") or ""):
            continue
        review_rows.append(
            {
                "program_name": row.get("program_name", ""),
                "program_file": row.get("program_file", ""),
                "process_folder": row.get("process_folder", ""),
                "program_id": row.get("program_id", ""),
                "raw_execution_count": row.get("raw_execution_count", ""),
                "execution_count": row.get("execution_count", ""),
                "match_method": row.get("match_method", ""),
                "match_evidence": row.get("match_evidence", ""),
                "action_required": "전환 행이 본 공정에 합산되었는지 검토",
            }
        )
    return review_rows


def enrich_target(
    input_path,
    output_path,
    issues_output,
    source_root,
    executions_source,
    overrides_path=None,
    transition_review_output=None,
):
    """Create the process-aware target CSV and a separate mapping-issue CSV."""
    input_path = Path(input_path)
    output_path = Path(output_path)
    source_root = Path(source_root)
    executions_source = Path(executions_source)
    source_index = build_source_index(source_root)
    overrides = read_mapping_overrides(overrides_path, source_index)
    execution_index, ordered_execution_rows = process_mapping.build_execution_index(executions_source)
    metadata_cache = {}
    execution_mappings = process_mapping.resolve_ordered_executions(
        ordered_execution_rows, source_index, metadata_cache, source_root,
        lambda names: process_mapping.load_cutting_rpm_observations(
            executions_source.parent / "runtime_samples.csv",
            executions_source.parent / "machining_telemetry.csv",
            names,
        ),
    )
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
        if file_key in overrides:
            mapped_rows = map_override_row(row, overrides[file_key])
        elif not candidates:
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
                execution_mappings,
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

    transition_rows = build_transition_review_rows(output_rows)
    if transition_review_output:
        transition_review_output = Path(transition_review_output)
        transition_review_output.parent.mkdir(parents=True, exist_ok=True)
        with transition_review_output.open("w", newline="", encoding="utf-8-sig") as fh:
            writer = csv.DictWriter(fh, fieldnames=TRANSITION_REVIEW_FIELDS)
            writer.writeheader()
            writer.writerows(transition_rows)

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
    print(f"transition_review_rows={len(transition_rows)}")
    if transition_review_output:
        print(f"transition_review_output={transition_review_output}")


def main():
    """Parse paths and create a target CSV with process-aware IDs."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--issues-output", type=Path, default=DEFAULT_ISSUES_OUTPUT)
    parser.add_argument("--overrides", type=Path, default=DEFAULT_OVERRIDES)
    parser.add_argument("--transition-review-output", type=Path, default=DEFAULT_TRANSITION_REVIEW_OUTPUT)
    parser.add_argument("--source-root", type=Path, default=SOURCE_NC_ROOT)
    parser.add_argument("--executions-source", type=Path, default=DEFAULT_EXECUTIONS_SOURCE)
    args = parser.parse_args()
    enrich_target(
        args.input,
        args.output,
        args.issues_output,
        args.source_root,
        args.executions_source,
        args.overrides,
        args.transition_review_output,
    )


if __name__ == "__main__":
    main()
