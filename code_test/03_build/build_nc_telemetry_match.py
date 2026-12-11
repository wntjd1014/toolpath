# 실행 명령 (CMD)
# python -B "D:\toolpath\code\03_build\build_nc_telemetry_match.py" --nc-row-source raw
# 기본 작업번호는 common/paths.py의 TOOLPATH_DATASET 설정을 사용합니다.

from __future__ import annotations

import argparse
import csv
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path


CODE_ROOT = Path(__file__).resolve().parents[1]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from common.paths import ANALYSIS_ROOT, NC_ROOT, PARSED_NC_ROOT, RUNTIME_CSV_ROOT, TELEMETRY_MATCH_ROOT  # noqa: E402
from common.nc_parameters import (  # noqa: E402
    FeedState, motion_axes, parse_feed_token, parse_tokens, update_q_parameters,
)


DEFAULT_NC_ROOT = PARSED_NC_ROOT
DEFAULT_TELEMETRY = RUNTIME_CSV_ROOT / "machining_telemetry.csv"
DEFAULT_OUTPUT_ROOT = TELEMETRY_MATCH_ROOT
DEFAULT_CYCLE_DETAILS = ANALYSIS_ROOT / "validation" / "program_cycle_details.csv"
NC_LABEL_RE = re.compile(r"^\s*(\d+)\s+")

BLOCK_OUTPUT_FIELDS = [
    "program_id", "nc_row_key", "nc_label", "telemetry_id", "program_lines",
    "epoch", "collected_at_epoch_ms", "telemetry_feed_rate",
    "telemetry_feed_rate_target", "match_status",
]
TELEMETRY_OUTPUT_FIELDS = [
    "id", "program_no", "program_lines", "epoch", "collected_at_epoch_ms",
    "feed_rate", "feed_rate_target",
]


def normalize_program_name(value):
    """Normalize a program path to a case-insensitive NC filename."""
    text = str(value or "").strip().replace("/", "\\")
    return Path(text).name.casefold() if text else ""


def normalize_label(value):
    """Normalize a program-line label for NC and telemetry matching."""
    return str(value or "").strip()


def normalize_program_id(value):
    """Normalize separators and case for process-aware program matching."""
    parts = [part.strip() for part in str(value or "").replace("\\", "/").split("/") if part.strip()]
    return "/".join(parts).casefold()


def make_nc_row_key(row):
    """Create a unique NC-row key from the source file and physical line number."""
    file_name = str(row.get("file_name", "")).strip()
    line_no = str(row.get("line_no", "")).strip()
    return f"{file_name}::{line_no}" if file_name and line_no else ""


def get_match_status(nc_label, matches):
    """Classify an NC row by its label and matched telemetry sample count."""
    if not nc_label:
        return "nc_label_blank"
    if not matches:
        return "not_matched"
    return "matched_once" if len(matches) == 1 else "matched_multiple"


def to_float(value):
    """Convert a numeric CSV value to float."""
    try:
        text = str(value or "").strip()
        return float(text) if text else None
    except (TypeError, ValueError):
        return None


def iter_csv_block_rows(block_path):
    """Yield parsed NC block rows from the existing large CSV."""
    with Path(block_path).open("r", newline="", encoding="utf-8-sig") as source:
        yield from csv.DictReader(source)


def raw_nc_source(block_path):
    """Resolve the original NC file from the parsed file metadata."""
    block_path = Path(block_path)
    prefix = block_path.name[: -len("_nc_blocks.csv")]
    metadata_path = block_path.parent / f"{prefix}_file_metadata.csv"
    if not metadata_path.is_file():
        raise FileNotFoundError(f"NC metadata CSV not found: {metadata_path}")
    with metadata_path.open("r", newline="", encoding="utf-8-sig") as source:
        metadata = next(csv.DictReader(source), None)
    source_path = Path((metadata or {}).get("source_path", ""))
    if not source_path.is_file():
        raise FileNotFoundError(f"Original NC file not found: {source_path}")
    return source_path


def iter_raw_block_rows(block_path):
    """Yield compact motion-block fields directly from the original NC file."""
    source_path = raw_nc_source(block_path)
    q_parameters = {}
    feed_state = FeedState()
    with source_path.open("r", encoding="latin-1", errors="replace") as source:
        for line_no, raw in enumerate(source, 1):
            raw_text = raw.rstrip("\r\n")
            label_match = NC_LABEL_RE.match(raw_text)
            nc_label = label_match.group(1) if label_match else ""
            body = re.sub(r"^\s*\d+(?:\s+|$)", "", raw_text).strip()
            body_no_comment = body.split(";", 1)[0].strip()
            tokens = parse_tokens(body_no_comment)
            update_q_parameters(body_no_comment, q_parameters)
            feed_command = parse_feed_token(body_no_comment, tokens)
            effective_feed, _ = feed_state.apply(feed_command, q_parameters, line_no)
            if not motion_axes(body_no_comment, tokens):
                continue
            yield {
                "file_name": source_path.name,
                "line_no": line_no,
                "nc_label": nc_label,
                "feed_rate": effective_feed,
            }


def iter_block_rows(block_path, nc_row_source):
    """Yield NC motion rows from the selected raw-NC or parsed-CSV source."""
    if nc_row_source == "csv":
        yield from iter_csv_block_rows(block_path)
        return
    yield from iter_raw_block_rows(block_path)


def load_telemetry(path):
    """Load compact telemetry samples grouped by program name and NC label."""
    grouped = defaultdict(lambda: defaultdict(list))
    with Path(path).open("r", newline="", encoding="utf-8-sig") as fh:
        for row in csv.DictReader(fh):
            program = normalize_program_name(row.get("program_no"))
            label = normalize_label(row.get("program_lines"))
            if not program or not label:
                continue
            grouped[program][label].append(
                {
                    "id": row.get("id", ""),
                    "program_no": row.get("program_no", ""),
                    "program_lines": row.get("program_lines", ""),
                    "epoch": row.get("epoch", ""),
                    "collected_at_epoch_ms": row.get("collected_at_epoch_ms", ""),
                    "feed_rate": row.get("feed_rate", ""),
                    "feed_rate_target": row.get("feed_rate_target", ""),
                }
            )
    return grouped


def load_process_mappings(path):
    """Load process-aware program IDs and observed time ranges from detected cycles."""
    mappings = defaultdict(list)
    with Path(path).open("r", newline="", encoding="utf-8-sig") as fh:
        reader = csv.DictReader(fh)
        required = {"program_file", "program_id", "process_folder", "start_epoch", "end_epoch"}
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Target mapping CSV missing columns: {sorted(missing)}")
        for row in reader:
            file_key = normalize_program_name(row.get("program_file"))
            if not file_key:
                continue
            program_id = (normalize_program_id(row.get("program_id"))
                          if str(row.get("process_folder") or "").strip() else "")
            mappings[file_key].append(
                {
                    "program_id": program_id,
                    "first_epoch": to_float(row.get("start_epoch")),
                    "last_epoch": to_float(row.get("end_epoch")),
                }
            )
    return mappings


def select_process_telemetry(telemetry_by_label, program_id, mappings, duplicate_file):
    """Assign duplicate-name telemetry to one process-aware NC program without overlap."""
    if not duplicate_file:
        return telemetry_by_label

    normalized_id = normalize_program_id(program_id)
    if normalized_id not in {item["program_id"] for item in mappings}:
        return {}
    if any(not item["program_id"] and (item["first_epoch"] is None or item["last_epoch"] is None
                                       or item["first_epoch"] > item["last_epoch"])
           for item in mappings):
        return {}

    selected = defaultdict(list)
    for label, samples in telemetry_by_label.items():
        for sample in samples:
            epoch = to_float(sample.get("epoch"))
            candidates = {
                item["program_id"]
                for item in mappings
                if epoch is not None
                and item["first_epoch"] is not None
                and item["last_epoch"] is not None
                and item["first_epoch"] <= epoch <= item["last_epoch"]
            }
            if candidates == {normalized_id}:
                selected[label].append(sample)
    return selected


def update_feed_comparison(stats, nc_feed, telemetry_target):
    """Update telemetry-sample-based same, different, and F MAX counts."""
    target = str(telemetry_target or "").strip()
    feed = str(nc_feed or "").strip()
    if not target:
        return
    if feed.upper() == "F MAX":
        stats["fmax_samples"] += 1
        stats["fmax_target_values"][target] += 1
        return
    feed_value = to_float(feed)
    target_value = to_float(target)
    if feed_value is None or target_value is None:
        return
    stats["numeric_feed_samples"] += 1
    if feed_value == target_value:
        stats["feed_same_samples"] += 1
    else:
        stats["feed_different_samples"] += 1


def make_feed_stats():
    """Create counters for telemetry-based Feed comparison."""
    return {
        "numeric_feed_samples": 0,
        "feed_same_samples": 0,
        "feed_different_samples": 0,
        "fmax_samples": 0,
        "fmax_target_values": Counter(),
    }


def expected_program_folder(block_path):
    """Return the expected per-program folder name for a parsed NC file."""
    prefix = block_path.name[: -len("_nc_blocks.csv")]
    return prefix[:-2] if prefix.upper().endswith(".H") else prefix


def build_program_match(
    block_path,
    event_path,
    telemetry_by_label,
    output_dir,
    program_id="",
    nc_row_source="raw",
):
    """Create one program's matched-only block delta, event, and statistics files."""
    block_path = Path(block_path)
    event_path = Path(event_path)
    output_dir = Path(output_dir)
    prefix = block_path.name[: -len("_nc_blocks.csv")]
    output_dir.mkdir(parents=True, exist_ok=True)
    block_output = output_dir / f"{prefix}_nc_blocks_telemetry_match.csv"
    event_output = output_dir / f"{prefix}_nc_events_telemetry_match.csv"
    unmatched_output = output_dir / f"{prefix}_unmatched_telemetry.csv"
    stats_output = output_dir / f"{prefix}_telemetry_match_statistics.csv"

    stats = make_feed_stats()
    nc_labels = set()
    matched_labels = set()
    matched_block_rows = 0
    unmatched_block_rows = 0
    matched_telemetry_rows = 0
    block_rows = 0

    with block_output.open("w", newline="", encoding="utf-8-sig") as target:
        writer = csv.DictWriter(target, fieldnames=BLOCK_OUTPUT_FIELDS)
        writer.writeheader()
        for block in iter_block_rows(block_path, nc_row_source):
            block_rows += 1
            label = normalize_label(block.get("nc_label"))
            if label:
                nc_labels.add(label)
            matches = telemetry_by_label.get(label, [])
            if not matches:
                unmatched_block_rows += 1
                continue
            matched_block_rows += 1
            matched_labels.add(label)
            matched_telemetry_rows += len(matches)
            for telemetry in matches:
                update_feed_comparison(stats, block.get("feed_rate"), telemetry.get("feed_rate_target"))
                writer.writerow(
                    {
                        "program_id": program_id,
                        "nc_row_key": make_nc_row_key(block),
                        "nc_label": label,
                        "telemetry_id": telemetry.get("id", ""),
                        "program_lines": telemetry.get("program_lines", ""),
                        "epoch": telemetry.get("epoch", ""),
                        "collected_at_epoch_ms": telemetry.get("collected_at_epoch_ms", ""),
                        "telemetry_feed_rate": telemetry.get("feed_rate", ""),
                        "telemetry_feed_rate_target": telemetry.get("feed_rate_target", ""),
                        "match_status": get_match_status(label, matches),
                    }
                )

    event_rows = 0
    event_labels = set()
    event_matched_labels = set()
    event_matched_telemetry_rows = 0
    if event_path.exists():
        with event_path.open("r", newline="", encoding="utf-8-sig") as source, event_output.open(
            "w", newline="", encoding="utf-8-sig"
        ) as target:
            reader = csv.DictReader(source)
            event_fields = reader.fieldnames or []
            appended_fields = [
                field
                for field in (
                    "nc_row_key", "match_status",
                    "telemetry_feed_rate", "telemetry_feed_rate_target",
                )
                if field not in event_fields
            ]
            writer = csv.DictWriter(
                target,
                fieldnames=event_fields + appended_fields,
            )
            writer.writeheader()
            for event in reader:
                event_rows += 1
                label = normalize_label(event.get("nc_label"))
                if label:
                    event_labels.add(label)
                matches = telemetry_by_label.get(label, [])
                if not matches:
                    writer.writerow(
                        {
                            **event,
                            "nc_row_key": make_nc_row_key(event),
                            "match_status": get_match_status(label, matches),
                            "telemetry_feed_rate": "",
                            "telemetry_feed_rate_target": "",
                        }
                    )
                    continue
                event_matched_labels.add(label)
                event_matched_telemetry_rows += len(matches)
                for telemetry in matches:
                    writer.writerow(
                        {
                            **event,
                            "nc_row_key": make_nc_row_key(event),
                            "match_status": get_match_status(label, matches),
                            "telemetry_feed_rate": telemetry.get("feed_rate", ""),
                            "telemetry_feed_rate_target": telemetry.get("feed_rate_target", ""),
                        }
                    )

    unmatched_telemetry = [
        sample
        for label, samples in telemetry_by_label.items()
        if label not in nc_labels | event_labels
        for sample in samples
    ]
    with unmatched_output.open("w", newline="", encoding="utf-8-sig") as target:
        writer = csv.DictWriter(target, fieldnames=TELEMETRY_OUTPUT_FIELDS)
        writer.writeheader()
        writer.writerows(unmatched_telemetry)

    telemetry_rows = sum(len(samples) for samples in telemetry_by_label.values())
    matched_once = sum(1 for label in matched_labels if len(telemetry_by_label[label]) == 1)
    matched_multiple = sum(1 for label in matched_labels if len(telemetry_by_label[label]) > 1)
    numeric_count = stats["numeric_feed_samples"]
    summary = {
        "program_file": prefix,
        "block_rows": block_rows,
        "event_rows": event_rows,
        "telemetry_rows": telemetry_rows,
        "telemetry_labels": len(telemetry_by_label),
        "nc_labels": len(nc_labels),
        "matched_labels": len(matched_labels),
        "matched_labels_once": matched_once,
        "matched_labels_multiple": matched_multiple,
        "unmatched_telemetry_rows": len(unmatched_telemetry),
        "matched_telemetry_rows": matched_telemetry_rows,
        "matched_block_rows": matched_block_rows,
        "unmatched_block_rows": unmatched_block_rows,
        "numeric_feed_samples": numeric_count,
        "feed_same_samples": stats["feed_same_samples"],
        "feed_different_samples": stats["feed_different_samples"],
        "feed_same_ratio": stats["feed_same_samples"] / numeric_count if numeric_count else "",
        "feed_different_ratio": stats["feed_different_samples"] / numeric_count if numeric_count else "",
        "fmax_samples": stats["fmax_samples"],
        "fmax_target_distribution": ";".join(
            f"{key}:{value}" for key, value in sorted(stats["fmax_target_values"].items())
        ),
        "event_matched_labels": len(event_matched_labels),
        "event_matched_telemetry_rows": event_matched_telemetry_rows,
        "nc_row_source": nc_row_source,
        "method": "matched-only delta; join to nc_blocks by program_id + nc_row_key",
    }
    with stats_output.open("w", newline="", encoding="utf-8-sig") as target:
        writer = csv.writer(target)
        writer.writerow(["metric", "value"])
        for key, value in summary.items():
            writer.writerow([key, value])
    return summary


def build_folder(
    nc_root,
    telemetry_path,
    output_root,
    cycle_details_path,
    nc_row_source="raw",
    source_nc_root=NC_ROOT,
):
    """Process every parsed NC program and mirror its folder structure in output."""
    nc_root = Path(nc_root)
    telemetry_path = Path(telemetry_path)
    output_root = Path(output_root)
    block_paths = [
        path
        for path in sorted(nc_root.rglob("*_nc_blocks.csv"))
        if path.parent.name.casefold() == expected_program_folder(path).casefold()
    ]
    if not block_paths:
        raise FileNotFoundError(f"No parsed NC block CSV found under {nc_root}")
    source_files, file_counts = source_nc_index(source_nc_root)
    planned_ids = {
        normalize_program_id(str(path.parent.parent.relative_to(nc_root) / path.name[:-len("_nc_blocks.csv")]))
        for path in block_paths
    }
    missing = planned_ids - source_files
    if missing:
        raise ValueError(f"Parsed NC path missing from source NC root: {sorted(missing)}")
    telemetry = load_telemetry(telemetry_path)
    process_mappings = load_process_mappings(cycle_details_path)

    summaries = []
    started = time.monotonic()
    print(f"NC 프로그램 발견: {len(block_paths)}개")
    for index, block_path in enumerate(block_paths, start=1):
        relative_parent = block_path.parent.parent.relative_to(nc_root)
        output_dir = output_root / relative_parent / block_path.parent.name
        prefix = block_path.name[: -len("_nc_blocks.csv")]
        program_id = str(relative_parent / prefix).replace("\\", "/")
        telemetry_by_label = select_process_telemetry(
            telemetry.get(prefix.casefold(), {}),
            program_id,
            process_mappings.get(prefix.casefold(), []),
            file_counts[prefix.casefold()] > 1,
        )
        summary = build_program_match(
            block_path,
            block_path.parent / f"{prefix}_nc_events.csv",
            telemetry_by_label,
            output_dir,
            program_id,
            nc_row_source,
        )
        summary["relative_folder"] = str(block_path.parent.relative_to(nc_root))
        summary["output_folder"] = str(output_dir.relative_to(output_root))
        summaries.append(summary)
        elapsed = time.monotonic() - started
        eta = elapsed / index * (len(block_paths) - index)
        print(f"[{index}/{len(block_paths)}] {prefix} 완료 | 경과 {elapsed:.1f}s | 예상 잔여 {eta:.1f}s")

    management_dir = output_root / "_관리"
    management_dir.mkdir(parents=True, exist_ok=True)
    management_path = management_dir / "telemetry_match_statistics.csv"
    fields = list(summaries[0])
    with management_path.open("w", newline="", encoding="utf-8-sig") as target:
        writer = csv.DictWriter(target, fieldnames=fields)
        writer.writeheader()
        writer.writerows(summaries)
    print(f"_관리 통계: {management_path}")
    return management_path


def source_nc_index(source_root):
    """Index original NC paths and count duplicates even when parsed files are missing."""
    root = Path(source_root)
    if not root.is_dir():
        raise FileNotFoundError(f"Original NC folder not found: {root}")
    paths = [path for path in root.rglob("*") if path.is_file() and path.suffix.casefold() == ".h"]
    return {normalize_program_id(path.relative_to(root).as_posix()) for path in paths}, Counter(path.name.casefold() for path in paths)


def main():
    """Parse folder paths and run telemetry matching for all NC programs."""
    parser = argparse.ArgumentParser(description="Match parsed NC folders to telemetry samples.")
    parser.add_argument("--nc-root", type=Path, default=DEFAULT_NC_ROOT)
    parser.add_argument("--source-nc-root", type=Path, default=NC_ROOT, help="원본 NC 폴더 (중복 파일명 판단 기준)")
    parser.add_argument("--telemetry", type=Path, default=DEFAULT_TELEMETRY)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--cycle-details", type=Path, default=DEFAULT_CYCLE_DETAILS)
    parser.add_argument(
        "--nc-row-source",
        choices=("raw", "csv"),
        default="raw",
        help="NC 행 입력: raw=원본 .H(기본, 빠름), csv=기존 nc_blocks.csv",
    )
    args = parser.parse_args()
    build_folder(
        args.nc_root,
        args.telemetry,
        args.output_root,
        args.cycle_details,
        args.nc_row_source,
        args.source_nc_root,
    )


if __name__ == "__main__":
    main()
