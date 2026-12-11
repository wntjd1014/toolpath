# 실행 명령 (CMD)
# python -B "D:\toolpath\code\03_build\build_program_features.py" --input-root "D:\toolpath\analysis\26M3210D_F03\nc data" --output "D:\toolpath\analysis\model1\features\program_features_26M3210D_F03.csv"

from __future__ import annotations

import argparse
import csv
import math
import sys
from contextlib import nullcontext
from pathlib import Path


CODE_ROOT = Path(__file__).resolve().parents[1]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from common.paths import DATASET_NAME, MODEL1_PATHS, PARSED_NC_ROOT  # noqa: E402
from common.nc_block_rows import aggregate_block_rows, to_float  # noqa: E402


DEFAULT_INPUT_ROOT = PARSED_NC_ROOT
DEFAULT_OUTPUT = MODEL1_PATHS.features_root / f"program_features_{DATASET_NAME}.csv"


def update_numeric(stats, key, value):
    """Update count, mean, variance, minimum, and maximum online."""
    if value is None or not math.isfinite(value):
        return
    count = stats[f"{key}_count"] + 1
    delta = value - stats[f"{key}_mean"]
    stats[f"{key}_mean"] += delta / count
    stats[f"{key}_m2"] += delta * (value - stats[f"{key}_mean"])
    stats[f"{key}_count"] = count
    stats[f"{key}_min"] = value if stats[f"{key}_min"] is None else min(stats[f"{key}_min"], value)
    stats[f"{key}_max"] = value if stats[f"{key}_max"] is None else max(stats[f"{key}_max"], value)


def numeric_summary(stats, key):
    """Return the final mean, standard deviation, minimum, and maximum."""
    count = stats[f"{key}_count"]
    variance = stats[f"{key}_m2"] / (count - 1) if count > 1 else 0.0
    return {
        f"{key}_mean": stats[f"{key}_mean"] if count else "",
        f"{key}_std": math.sqrt(max(variance, 0.0)) if count else "",
        f"{key}_min": stats[f"{key}_min"] if count else "",
        f"{key}_max": stats[f"{key}_max"] if count else "",
    }


def aggregate_blocks(path):
    """Aggregate movement, coordinate, Feed, and axis features."""
    return aggregate_block_rows(path, summarize_basic_blocks)[0]


def summarize_basic_blocks(fields):
    """Accumulate basic features from decoded NC blocks and yield the final row."""
    stats = {
        "motion_block_count": 0,
        "total_move_distance": 0.0,
        "rapid_distance": 0.0,
        "feed_distance": 0.0,
        "distance_known_count": 0,
        "distance_unresolved_count": 0,
        "fmax_count": 0,
        "numeric_feed_count": 0,
        "feed_change_count": 0,
        "a_axis_move_count": 0,
        "c_axis_move_count": 0,
        "a_axis_command_count": 0,
        "c_axis_command_count": 0,
        "a_axis_unresolved_count": 0,
        "c_axis_unresolved_count": 0,
        "workpiece_frame_count": 0,
        "x_local_range_max": "", "y_local_range_max": "", "z_local_range_max": "",
        "feed_count": 0, "feed_mean": 0.0, "feed_m2": 0.0, "feed_min": None, "feed_max": None,
    }
    feeds = set()
    previous_feed = None
    previous_axes = {"a": None, "c": None}
    frame_bounds = {}
    known_by_feed = {"rapid": 0, "feed": 0}
    unresolved_by_feed = {"rapid": 0, "feed": 0}
    axis_command_fields = {axis: f"{axis}_commanded" in fields for axis in ("a", "c")}
    while (block := (yield)) is not None:
        row, distance, feed, numeric_feed = block
        stats["motion_block_count"] += 1
        xyz_block = row.get("move_distance_status") != "rotary_only"
        if xyz_block:
            if distance is None:
                stats["distance_unresolved_count"] += 1
            else:
                stats["distance_known_count"] += 1
        if distance is not None:
            stats["total_move_distance"] += distance
        if feed.upper() == "F MAX":
            stats["fmax_count"] += 1
            if distance is not None:
                stats["rapid_distance"] += distance
            if xyz_block:
                (unresolved_by_feed if distance is None else known_by_feed)["rapid"] += 1
        elif numeric_feed is not None:
            if distance is not None:
                stats["feed_distance"] += distance
            if xyz_block:
                (unresolved_by_feed if distance is None else known_by_feed)["feed"] += 1
            stats["numeric_feed_count"] += 1
            update_numeric(stats, "feed", numeric_feed)
            feeds.add(numeric_feed)
        if feed and feed != previous_feed:
            stats["feed_change_count"] += 1
            previous_feed = feed
        frame_id = row.get("coordinate_frame_id")
        if row.get("coordinate_frame") == "workpiece" and frame_id:
            bounds = frame_bounds.setdefault(frame_id, {})
            for axis in ("x", "y", "z"):
                value = to_float(row.get(axis))
                if value is not None:
                    low, high = bounds.get(axis, (value, value))
                    bounds[axis] = (min(low, value), max(high, value))
        for axis in ("a", "c"):
            value = to_float(row.get(axis))
            previous = previous_axes[axis]
            if axis_command_fields[axis]:
                if row.get(f"{axis}_commanded") in (1, "1"):
                    stats[f"{axis}_axis_command_count"] += 1
                    if value is None:
                        stats[f"{axis}_axis_unresolved_count"] += 1
                    elif previous is not None and not math.isclose(value, previous, rel_tol=0, abs_tol=1e-9):
                        stats[f"{axis}_axis_move_count"] += 1
                previous_axes[axis] = value
            elif value is not None:
                if previous is None or not math.isclose(value, previous, rel_tol=0, abs_tol=1e-9):
                    stats[f"{axis}_axis_move_count"] += 1
                previous_axes[axis] = value
    # The sum includes only known XYZ distances; keep incomplete coverage visible.
    distance_known = stats["distance_known_count"]
    distance_unresolved = stats["distance_unresolved_count"]
    if distance_unresolved and not distance_known:
        stats["total_move_distance"] = ""
    for kind in ("rapid", "feed"):
        if unresolved_by_feed[kind] and not known_by_feed[kind]:
            stats[f"{kind}_distance"] = ""
    stats["distance_known_ratio"] = distance_known / (distance_known + distance_unresolved) if distance_known + distance_unresolved else ""
    if "move_distance_status" not in fields:
        for field in ("distance_known_count", "distance_unresolved_count", "distance_known_ratio"):
            stats[field] = ""
    for axis in ("a", "c"):
        if f"{axis}_commanded" not in fields:
            stats[f"{axis}_axis_command_count"] = stats[f"{axis}_axis_unresolved_count"] = ""
    stats["unique_numeric_feed_count"] = len(feeds)
    stats.update(numeric_summary(stats, "feed"))
    stats.pop("feed_count")
    stats.pop("feed_m2")
    stats["fmax_ratio"] = stats["fmax_count"] / stats["motion_block_count"] if stats["motion_block_count"] else 0.0
    # Local extents are model descriptors, not a globally transformed machining envelope.
    stats["workpiece_frame_count"] = len(frame_bounds) if "coordinate_frame_id" in fields else ""
    for axis in ("x", "y", "z"):
        ranges = [bounds[axis][1] - bounds[axis][0] for bounds in frame_bounds.values() if axis in bounds]
        stats[f"{axis}_local_range_max"] = max(ranges) if ranges else ""
    yield stats


def aggregate_events(path=None, *, rows=None):
    """Aggregate event counts and spindle values from a CSV or parsed event rows."""
    path = Path(path) if path is not None else None
    result = {
        "event_count": 0,
        "tool_call_count": 0,
        "cycle_count": 0,
        "machining_cycle_definition_count": 0,
        "machining_cycle_call_count": 0,
        "cycle_203_call_count": 0,
        "cycle_207_call_count": 0,
        "cycle_depth_known_count": 0,
        "cycle_depth_total": 0.0,
        "cycle_feed_known_count": 0,
        "cycle_feed_mean": 0.0,
        "dwell_seconds": 0.0,
        "plane_count": 0,
        "m_code_count": 0,
        "label_count": 0,
        "call_label_count": 0,
        "q_parameter_count": 0,
        "spindle_count": 0,
        "spindle_mean": 0.0,
        "spindle_m2": 0.0,
        "spindle_min": None,
        "spindle_max": None,
    }
    cycle_feature_fields = ("machining_cycle_definition_count", "machining_cycle_call_count", "cycle_203_call_count",
                            "cycle_207_call_count", "cycle_depth_known_count", "cycle_depth_total",
                            "cycle_feed_known_count", "cycle_feed_mean", "dwell_seconds")
    if rows is None and (path is None or not path.exists()):
        result.update(numeric_summary(result, "spindle"))
        result["spindle_observation_count"] = result.pop("spindle_count")
        result.pop("spindle_m2")
        for field in cycle_feature_fields:
            result[field] = ""
        return result
    with (path.open("r", newline="", encoding="utf-8-sig") if rows is None else nullcontext()) as fh:
        reader = csv.DictReader(fh) if rows is None else rows
        fields = set(reader.fieldnames or []) if rows is None else {"cycle_call"}
        for row in reader:
            result["event_count"] += 1
            event_type = (row.get("event_type") or "").upper()
            key = {
                "TOOL_CALL": "tool_call_count",
                "CYCLE": "cycle_count",
                "PLANE": "plane_count",
                "M_CODE": "m_code_count",
                "M_CODE_EMBEDDED": "m_code_count",
                "LABEL": "label_count",
                "CALL_LABEL": "call_label_count",
                "Q_PARAMETER": "q_parameter_count",
            }.get(event_type)
            if key:
                result[key] += 1
            cycle_no = str(row.get("cycle_no") or "")
            if event_type == "CYCLE" and cycle_no.isdigit() and int(cycle_no) >= 200 and cycle_no != "247":
                result["machining_cycle_definition_count"] += 1
            if row.get("cycle_call") in (1, "1"):
                result["machining_cycle_call_count"] += 1
                cycle_call_no = row.get("cycle_call_no")
                if cycle_call_no in ("203", "207"):
                    result[f"cycle_{cycle_call_no}_call_count"] += 1
                depth = to_float(row.get("cycle_depth"))
                if depth is not None:
                    result["cycle_depth_known_count"] += 1
                    result["cycle_depth_total"] += abs(depth)
                feed = to_float(row.get("cycle_feed_rate"))
                if feed is not None:
                    result["cycle_feed_known_count"] += 1
                    result["cycle_feed_mean"] += (feed - result["cycle_feed_mean"]) / result["cycle_feed_known_count"]
            dwell = to_float(row.get("dwell_seconds"))
            if dwell is not None:
                result["dwell_seconds"] += dwell
            if event_type not in ("PROGRAM_START", "PROGRAM_END", "PROGRAM_CALL"):
                update_numeric(result, "spindle", to_float(row.get("spindle_speed")))
    result.update(numeric_summary(result, "spindle"))
    result["spindle_observation_count"] = result.pop("spindle_count")
    result.pop("spindle_m2")
    if result["machining_cycle_call_count"] and not result["cycle_depth_known_count"]:
        result["cycle_depth_total"] = ""
    if not result["cycle_feed_known_count"]:
        result["cycle_feed_mean"] = ""
    if "cycle_call" not in fields:
        for field in cycle_feature_fields:
            result[field] = ""
    return result


def read_metadata(path):
    """Read the single metadata row for one NC program."""
    path = Path(path)
    if not path.exists():
        return {}
    with path.open("r", newline="", encoding="utf-8-sig") as fh:
        return next(csv.DictReader(fh), {})


def build_program_features(input_root, output_path, *, engineered_output=None):
    """Build basic features and optionally write engineered features in the same pass."""
    input_root = Path(input_root)
    output_path = Path(output_path)
    summarizers = (summarize_basic_blocks,)
    if engineered_output is not None:
        from build_nc_engineered_features import (
            build_engineered_row, count_tool_calls, summarize_engineered_blocks, write_engineered_outputs,
        )

        engineered_output = Path(engineered_output)
        output_paths = (
            output_path, engineered_output,
            engineered_output.with_name("nc_engineered_feature_missingness.csv"),
            engineered_output.with_name("nc_engineered_feature_missing_detail.csv"),
        )
        if len({path.resolve() for path in output_paths}) != len(output_paths):
            raise ValueError("Basic, engineered, and missing-value outputs must use different paths")
        summarizers += (summarize_engineered_blocks,)

    block_paths = sorted(input_root.rglob("*_nc_blocks.csv"))
    rows = []
    engineered_rows = []
    for block_path in block_paths:
        program_folder = block_path.parent
        prefix = block_path.name[: -len("_nc_blocks.csv")]
        expected_folder = prefix[:-2] if prefix.upper().endswith(".H") else prefix
        if program_folder.name.casefold() != expected_folder.casefold():
            continue
        event_path = program_folder / f"{prefix}_nc_events.csv"
        metadata_path = program_folder / f"{prefix}_file_metadata.csv"
        blocks, *derived = aggregate_block_rows(block_path, *summarizers)
        events = aggregate_events(event_path)
        metadata = read_metadata(metadata_path)
        relative_program = program_folder.relative_to(input_root)
        process_folder = "/".join(relative_program.parts[:-1])
        row = {
            "program_file": prefix,
            "program_id": f"{process_folder}/{prefix}",
            "process_folder": process_folder,
            "nc_line_count": metadata.get("line_count", ""),
            **blocks,
            **events,
            "header_feed": metadata.get("header_feed", ""),
            "header_z_feed": metadata.get("header_z_feed", ""),
            "allowance": metadata.get("allowance", ""),
            "parse_unknown_count": metadata.get("unknown_count", ""),
        }
        rows.append(row)
        if derived:
            engineered_rows.append(
                build_engineered_row(prefix, process_folder, derived[0], count_tool_calls(event_path))
            )
    if not rows:
        raise FileNotFoundError(f"No *_nc_blocks.csv found under {input_root}")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0])
    with output_path.open("w", newline="", encoding="utf-8-sig") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print(f"programs={len(rows)} output={output_path}")
    if engineered_output is not None:
        write_engineered_outputs(engineered_rows, engineered_output)


def main():
    """Parse command-line paths and build the program Feature CSV."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-root", type=Path, default=DEFAULT_INPUT_ROOT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--engineered-output", type=Path, help="같은 블록 읽기에서 파생 Feature CSV도 생성")
    args = parser.parse_args()
    build_program_features(args.input_root, args.output, engineered_output=args.engineered_output)


if __name__ == "__main__":
    main()
