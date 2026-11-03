from __future__ import annotations

import argparse
import csv
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path


CODE_ROOT = Path(__file__).resolve().parents[1]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from common.paths import ANALYSIS_ROOT, PARSED_NC_ROOT, RUNTIME_CSV_ROOT  # noqa: E402


DEFAULT_NC_ROOT = PARSED_NC_ROOT
DEFAULT_TELEMETRY = RUNTIME_CSV_ROOT / "machining_telemetry.csv"
DEFAULT_OUTPUT_ROOT = ANALYSIS_ROOT / "nc telemetry match"
DEFAULT_TARGET_MAPPING = ANALYSIS_ROOT / "preprocessing" / "program_machining_time_with_process.csv"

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
    """Load matched process-aware program IDs and their observed time ranges."""
    mappings = defaultdict(list)
    with Path(path).open("r", newline="", encoding="utf-8-sig") as fh:
        reader = csv.DictReader(fh)
        required = {
            "program_file", "program_id", "mapping_status",
            "first_started_epoch", "last_ended_epoch",
        }
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Target mapping CSV missing columns: {sorted(missing)}")
        for row in reader:
            if str(row.get("mapping_status") or "").strip().casefold() != "matched":
                continue
            file_key = normalize_program_name(row.get("program_file"))
            program_id = normalize_program_id(row.get("program_id"))
            if not file_key or not program_id:
                continue
            mappings[file_key].append(
                {
                    "program_id": program_id,
                    "first_epoch": to_float(row.get("first_started_epoch")),
                    "last_epoch": to_float(row.get("last_ended_epoch")),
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
    if len(mappings) == 1:
        return telemetry_by_label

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


def build_program_match(block_path, event_path, telemetry_by_label, output_dir, program_id=""):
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

    with block_path.open("r", newline="", encoding="utf-8-sig") as source, block_output.open(
        "w", newline="", encoding="utf-8-sig"
    ) as target:
        reader = csv.DictReader(source)
        writer = csv.DictWriter(target, fieldnames=BLOCK_OUTPUT_FIELDS)
        writer.writeheader()
        for block in reader:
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
        "method": "matched-only delta; join to nc_blocks by program_id + nc_row_key",
    }
    with stats_output.open("w", newline="", encoding="utf-8-sig") as target:
        writer = csv.writer(target)
        writer.writerow(["metric", "value"])
        for key, value in summary.items():
            writer.writerow([key, value])
    return summary


def build_folder(nc_root, telemetry_path, output_root, target_mapping_path):
    """Process every parsed NC program and mirror its folder structure in output."""
    nc_root = Path(nc_root)
    telemetry_path = Path(telemetry_path)
    output_root = Path(output_root)
    telemetry = load_telemetry(telemetry_path)
    process_mappings = load_process_mappings(target_mapping_path)
    block_paths = [
        path
        for path in sorted(nc_root.rglob("*_nc_blocks.csv"))
        if path.parent.name.casefold() == expected_program_folder(path).casefold()
    ]
    if not block_paths:
        raise FileNotFoundError(f"No parsed NC block CSV found under {nc_root}")
    file_counts = Counter(
        path.name[: -len("_nc_blocks.csv")].casefold()
        for path in block_paths
    )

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


def main():
    """Parse folder paths and run telemetry matching for all NC programs."""
    parser = argparse.ArgumentParser(description="Match parsed NC folders to telemetry samples.")
    parser.add_argument("--nc-root", type=Path, default=DEFAULT_NC_ROOT)
    parser.add_argument("--telemetry", type=Path, default=DEFAULT_TELEMETRY)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--target-mapping", type=Path, default=DEFAULT_TARGET_MAPPING)
    args = parser.parse_args()
    build_folder(args.nc_root, args.telemetry, args.output_root, args.target_mapping)


if __name__ == "__main__":
    main()
