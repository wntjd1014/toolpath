from __future__ import annotations

import argparse
import csv
import math
import sys
from pathlib import Path


CODE_ROOT = Path(__file__).resolve().parents[1]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from common.paths import ANALYSIS_ROOT, DATASET_NAME, MODEL_ROOT  # noqa: E402


DEFAULT_INPUT_ROOT = ANALYSIS_ROOT / "nc data"
DEFAULT_OUTPUT = MODEL_ROOT / "features" / f"program_features_{DATASET_NAME}.csv"


def to_float(value):
    """Convert a CSV value to float, returning None for blanks and F MAX."""
    try:
        text = str(value or "").strip()
        if not text or text.upper() == "F MAX":
            return None
        return float(text)
    except (TypeError, ValueError):
        return None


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
    path = Path(path)
    stats = {
        "motion_block_count": 0,
        "total_move_distance": 0.0,
        "rapid_distance": 0.0,
        "feed_distance": 0.0,
        "fmax_count": 0,
        "numeric_feed_count": 0,
        "feed_change_count": 0,
        "a_axis_move_count": 0,
        "c_axis_move_count": 0,
        "x_min": None, "x_max": None, "y_min": None, "y_max": None,
        "z_min": None, "z_max": None,
        "feed_count": 0, "feed_mean": 0.0, "feed_m2": 0.0, "feed_min": None, "feed_max": None,
    }
    feeds = set()
    previous_feed = None
    previous_axes = {"a": None, "c": None}
    with path.open("r", newline="", encoding="utf-8-sig") as fh:
        for row in csv.DictReader(fh):
            stats["motion_block_count"] += 1
            distance = to_float(row.get("move_distance")) or 0.0
            stats["total_move_distance"] += distance
            feed = (row.get("feed_rate") or "").strip()
            if feed.upper() == "F MAX":
                stats["fmax_count"] += 1
                stats["rapid_distance"] += distance
            else:
                stats["feed_distance"] += distance
                numeric_feed = to_float(feed)
                if numeric_feed is not None:
                    stats["numeric_feed_count"] += 1
                    update_numeric(stats, "feed", numeric_feed)
                    feeds.add(numeric_feed)
            if feed and feed != previous_feed:
                stats["feed_change_count"] += 1
                previous_feed = feed
            for axis in ("x", "y", "z"):
                value = to_float(row.get(axis))
                if value is not None:
                    stats[f"{axis}_min"] = value if stats[f"{axis}_min"] is None else min(stats[f"{axis}_min"], value)
                    stats[f"{axis}_max"] = value if stats[f"{axis}_max"] is None else max(stats[f"{axis}_max"], value)
            for axis in ("a", "c"):
                value = to_float(row.get(axis))
                previous = previous_axes[axis]
                if value is not None:
                    if previous is None or not math.isclose(value, previous, rel_tol=0, abs_tol=1e-9):
                        stats[f"{axis}_axis_move_count"] += 1
                    previous_axes[axis] = value
    stats["unique_numeric_feed_count"] = len(feeds)
    stats.update(numeric_summary(stats, "feed"))
    stats.pop("feed_count")
    stats.pop("feed_m2")
    stats["fmax_ratio"] = stats["fmax_count"] / stats["motion_block_count"] if stats["motion_block_count"] else 0.0
    stats["x_range"] = stats["x_max"] - stats["x_min"] if stats["x_min"] is not None else ""
    stats["y_range"] = stats["y_max"] - stats["y_min"] if stats["y_min"] is not None else ""
    stats["z_range"] = stats["z_max"] - stats["z_min"] if stats["z_min"] is not None else ""
    return stats


def aggregate_events(path):
    """Aggregate event counts and spindle values from NC events."""
    path = Path(path)
    result = {
        "event_count": 0,
        "tool_call_count": 0,
        "cycle_count": 0,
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
    if not path.exists():
        result.update(numeric_summary(result, "spindle"))
        result["spindle_observation_count"] = result.pop("spindle_count")
        result.pop("spindle_m2")
        return result
    with path.open("r", newline="", encoding="utf-8-sig") as fh:
        for row in csv.DictReader(fh):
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
            update_numeric(result, "spindle", to_float(row.get("spindle_speed")))
    result.update(numeric_summary(result, "spindle"))
    result["spindle_observation_count"] = result.pop("spindle_count")
    result.pop("spindle_m2")
    return result


def read_metadata(path):
    """Read the single metadata row for one NC program."""
    path = Path(path)
    if not path.exists():
        return {}
    with path.open("r", newline="", encoding="utf-8-sig") as fh:
        return next(csv.DictReader(fh), {})


def build_program_features(input_root, output_path):
    """Build one aggregated Feature row for every parsed NC program."""
    input_root = Path(input_root)
    output_path = Path(output_path)
    block_paths = sorted(input_root.rglob("*_nc_blocks.csv"))
    rows = []
    for block_path in block_paths:
        program_folder = block_path.parent
        prefix = block_path.name[: -len("_nc_blocks.csv")]
        expected_folder = prefix[:-2] if prefix.upper().endswith(".H") else prefix
        if program_folder.name.casefold() != expected_folder.casefold():
            continue
        event_path = program_folder / f"{prefix}_nc_events.csv"
        metadata_path = program_folder / f"{prefix}_file_metadata.csv"
        blocks = aggregate_blocks(block_path)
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
    if not rows:
        raise FileNotFoundError(f"No *_nc_blocks.csv found under {input_root}")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0])
    with output_path.open("w", newline="", encoding="utf-8-sig") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print(f"programs={len(rows)} output={output_path}")


def main():
    """Parse command-line paths and build the program Feature CSV."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-root", type=Path, default=DEFAULT_INPUT_ROOT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    build_program_features(args.input_root, args.output)


if __name__ == "__main__":
    main()
