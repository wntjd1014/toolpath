# 실행 명령 (CMD)
# v06 파생 변수 생성
# python -B "D:\toolpath\code\03_build\build_nc_engineered_features.py" --dataset 26M3210D_F03 --output "D:\toolpath\analysis\target_tests\v06\26M3210D_F03\feature_engineering\nc_engineered_features.csv"

r"""Build NC-derived engineered Features without changing Model 1 basic Features.

Examples:
    python D:\\toolpath\\code\\03_build\\build_nc_engineered_features.py --dataset 26M2270D_F03
    python build_nc_engineered_features.py --dataset 26M3210D_F03

Output:
    /toolpath/analysis/<dataset>/feature_engineering/nc_engineered_features.csv
    /toolpath/analysis/<dataset>/feature_engineering/nc_engineered_feature_missingness.csv
    /toolpath/analysis/<dataset>/feature_engineering/nc_engineered_feature_missing_detail.csv
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
from pathlib import Path


CODE_ROOT = Path(__file__).resolve().parents[1]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from common.paths import DATASET_NAME, get_dataset_paths  # noqa: E402
from common.nc_block_rows import aggregate_block_rows, to_float  # noqa: E402


# shortcut: calibrate these thresholds after reviewing more work orders and actual machining-time effects.
SHORT_MOVE_THRESHOLD = 1.0
HIGH_FEED_THRESHOLD = 10000.0
DIRECTION_CHANGE_COSINE = math.cos(math.radians(30.0))
OUTPUT_FIELDS = [
    "program_file",
    "program_id",
    "process_folder",
    "feed_transition_ratio",
    "fmax_distance_ratio",
    "short_move_count",
    "short_move_ratio",
    "direction_change_count",
    "direction_change_ratio",
    "high_feed_distance_ratio",
    "distance_per_tool",
    "distance_per_command",
    "command_density",
    "spindle_feed_ratio",
    "spindle_feed_interaction",
]
FEATURE_FIELDS = OUTPUT_FIELDS[3:]
MISSINGNESS_FIELDS = ["feature", "program_count", "missing_count", "missing_ratio_percent"]
MISSING_DETAIL_FIELDS = ["program_file", "program_id", "process_folder", "feature", "original_value"]


def effective_feed(row: dict[str, str], default_feed: str) -> str:
    """Read the effective Feed setting from one parsed NC movement block."""
    for field in ("feed_rate_effective", "effective_feed_rate"):
        value = row.get(field)
        if value not in (None, ""):
            return str(value).strip()
    return default_feed


def effective_spindle(row: dict[str, str]) -> float | None:
    """Read the effective spindle speed from one parsed NC movement block."""
    value = row.get("spindle_speed_effective")
    return to_float(row.get("spindle_speed") if value in (None, "") else value)


def direction_from_row(row: dict[str, str], distance: float | None = None) -> tuple[tuple[float, float, float], float] | None:
    """Return normalized XYZ direction and distance for one nonzero movement block."""
    raw_delta = tuple(row.get(f"delta_{axis}") for axis in ("x", "y", "z"))
    delta = tuple(to_float(value) for value in raw_delta)
    if any(value is None for value in delta):
        return None
    # 직접 파싱한 computed 블록만 동일 좌표로 계산된 이동거리를 재사용한다.
    if row.get("move_distance_status") == "computed" and distance is not None and distance >= 0 and all(isinstance(value, (int, float)) and not isinstance(value, bool) for value in raw_delta):
        length = distance
    else:
        length = math.sqrt(sum(value * value for value in delta))
    return (tuple(value / length for value in delta), length) if length > 0 else None


def aggregate_blocks(path: Path) -> dict[str, float | int | str]:
    """Create program-level NC-derived Features from movement blocks."""
    return aggregate_block_rows(path, summarize_engineered_blocks)[0]


def summarize_engineered_blocks(_fields):
    """Accumulate derived features from decoded NC blocks and yield the final row."""
    stats: dict[str, float | int] = {
        "known_xyz_count": 0,
        "unresolved_xyz_count": 0,
        "total_move_distance": 0.0,
        "feed_change_count": 0,
        "feed_transition_count": 0,
        "fmax_distance": 0.0,
        "short_move_count": 0,
        "xyz_move_count": 0,
        "direction_change_count": 0,
        "direction_transition_count": 0,
        "high_feed_distance": 0.0,
        "spindle_feed_ratio_weighted_sum": 0.0,
        "spindle_feed_interaction_weighted_sum": 0.0,
        "spindle_feed_weight": 0.0,
    }
    previous_feed: str | None = None
    previous_direction: tuple[float, float, float] | None = None
    previous_frame: tuple[str | None, str | None] | None = None

    while (block := (yield)) is not None:
        row, distance, basic_feed, basic_numeric_feed = block
        if row.get("move_distance_status") != "rotary_only":
            stats["unresolved_xyz_count" if distance is None else "known_xyz_count"] += 1
        if distance is not None:
            stats["total_move_distance"] += distance

        feed = effective_feed(row, basic_feed)
        if feed and previous_feed is not None:
            stats["feed_transition_count"] += 1
            if feed != previous_feed:
                stats["feed_change_count"] += 1
        if feed:
            previous_feed = feed

        if feed.upper() == "F MAX":
            if distance is not None:
                stats["fmax_distance"] += distance
        elif distance is not None:
            numeric_feed = basic_numeric_feed if feed == basic_feed else to_float(feed)
            if numeric_feed is not None and numeric_feed >= HIGH_FEED_THRESHOLD:
                stats["high_feed_distance"] += distance
            if numeric_feed is not None and numeric_feed > 0 and distance > 0:
                spindle = effective_spindle(row)
                if spindle is not None and spindle > 0:
                    stats["spindle_feed_ratio_weighted_sum"] += (spindle / numeric_feed) * distance
                    stats["spindle_feed_interaction_weighted_sum"] += spindle * numeric_feed * distance
                    stats["spindle_feed_weight"] += distance

        frame = (row.get("coordinate_frame"), row.get("coordinate_frame_id"))
        if frame != previous_frame or row.get("move_distance_status") == "unresolved_position":
            previous_direction = None
        previous_frame = frame
        direction_data = direction_from_row(row, distance)
        if direction_data is not None:
            direction, direction_length = direction_data
            stats["xyz_move_count"] += 1
            if direction_length <= SHORT_MOVE_THRESHOLD:
                stats["short_move_count"] += 1
            if previous_direction is not None:
                stats["direction_transition_count"] += 1
                cosine = sum(left * right for left, right in zip(previous_direction, direction))
                if cosine < DIRECTION_CHANGE_COSINE:
                    stats["direction_change_count"] += 1
            previous_direction = direction
        if row.get("cycle_call") in (1, "1"):
            previous_direction = None

    total_distance = float(stats["total_move_distance"])
    feed_transitions = int(stats["feed_transition_count"])
    xyz_moves = int(stats["xyz_move_count"])
    direction_transitions = int(stats["direction_transition_count"])
    spindle_weight = float(stats["spindle_feed_weight"])
    known_xyz_count = int(stats["known_xyz_count"])
    distance_observed = bool(known_xyz_count or not stats["unresolved_xyz_count"])
    yield {
        "_total_move_distance": total_distance if distance_observed else "",
        "feed_transition_ratio": int(stats["feed_change_count"]) / feed_transitions if feed_transitions else 0.0,
        "fmax_distance_ratio": float(stats["fmax_distance"]) / total_distance if total_distance else "",
        "short_move_count": int(stats["short_move_count"]),
        "short_move_ratio": int(stats["short_move_count"]) / xyz_moves if xyz_moves else 0.0,
        "direction_change_count": int(stats["direction_change_count"]),
        "direction_change_ratio": int(stats["direction_change_count"]) / direction_transitions if direction_transitions else 0.0,
        "high_feed_distance_ratio": float(stats["high_feed_distance"]) / total_distance if total_distance else "",
        # Average only known XYZ commands, without imputing missing movements as zero.
        "distance_per_command": total_distance / known_xyz_count if known_xyz_count else "",
        "command_density": known_xyz_count / total_distance if total_distance else "",
        "spindle_feed_ratio": float(stats["spindle_feed_ratio_weighted_sum"]) / spindle_weight if spindle_weight else "",
        "spindle_feed_interaction": float(stats["spindle_feed_interaction_weighted_sum"]) / spindle_weight if spindle_weight else "",
    }


def count_tool_calls(event_path: Path) -> int:
    """Count TOOL CALL commands in one parsed NC event file."""
    if not event_path.is_file():
        return 0
    with event_path.open("r", encoding="utf-8-sig", newline="") as file:
        return sum((row.get("event_type") or "").strip().upper() == "TOOL_CALL" for row in csv.DictReader(file))


def build_rows(input_root: Path) -> list[dict[str, float | int | str]]:
    """Build one engineered-Feature row for every parsed NC program."""
    rows = []
    for block_path in sorted(input_root.rglob("*_nc_blocks.csv")):
        program_folder = block_path.parent
        program_file = block_path.name[: -len("_nc_blocks.csv")]
        expected_folder = program_file[:-2] if program_file.upper().endswith(".H") else program_file
        if program_folder.name.casefold() != expected_folder.casefold():
            continue
        relative_program = program_folder.relative_to(input_root)
        process_folder = "/".join(relative_program.parts[:-1])
        tool_count = count_tool_calls(program_folder / f"{program_file}_nc_events.csv")
        values = aggregate_blocks(block_path)
        rows.append(build_engineered_row(program_file, process_folder, values, tool_count))
    if not rows:
        raise FileNotFoundError(f"No *_nc_blocks.csv found under: {input_root}")
    return rows


def build_engineered_row(program_file, process_folder, values, tool_count):
    """Build the engineered feature row from the block summary and tool count."""
    total_move_distance = values.pop("_total_move_distance")
    return {
        "program_file": program_file,
        "program_id": f"{process_folder}/{program_file}",
        "process_folder": process_folder,
        **values,
        "distance_per_tool": float(total_move_distance) / max(tool_count, 1) if total_move_distance != "" else "",
    }


def is_blank(value: object) -> bool:
    """Return whether a generated Feature value is blank rather than numeric zero."""
    return value is None or not str(value).strip()


def build_missingness(rows: list[dict[str, float | int | str]]) -> tuple[list[dict[str, float | int]], list[dict[str, str]]]:
    """Summarize and list blank generated Feature cells by program and Feature."""
    summary = []
    detail = []
    for feature in FEATURE_FIELDS:
        missing_rows = [row for row in rows if is_blank(row.get(feature))]
        summary.append(
            {
                "feature": feature,
                "program_count": len(rows),
                "missing_count": len(missing_rows),
                "missing_ratio_percent": round(len(missing_rows) / len(rows) * 100, 2) if rows else 0.0,
            }
        )
        detail.extend(
            {
                "program_file": str(row["program_file"]),
                "program_id": str(row["program_id"]),
                "process_folder": str(row["process_folder"]),
                "feature": feature,
                "original_value": "",
            }
            for row in missing_rows
        )
    return summary, detail


def write_csv(path: Path, fieldnames: list[str], rows: list[dict]) -> None:
    """Write rows as a UTF-8 CSV with an explicit field order."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_engineered_outputs(rows, output_path, missingness_path=None, missing_detail_path=None):
    """Write the engineered-feature table and its two missing-value reports."""
    missingness_path = missingness_path or output_path.with_name("nc_engineered_feature_missingness.csv")
    missing_detail_path = missing_detail_path or output_path.with_name("nc_engineered_feature_missing_detail.csv")
    missingness_rows, missing_detail_rows = build_missingness(rows)
    write_csv(output_path, OUTPUT_FIELDS, rows)
    write_csv(missingness_path, MISSINGNESS_FIELDS, missingness_rows)
    write_csv(missing_detail_path, MISSING_DETAIL_FIELDS, missing_detail_rows)
    print(f"programs={len(rows)}")
    print(f"missing_feature_cells={len(missing_detail_rows)}")
    print(f"output={output_path}")
    print(f"missingness={missingness_path}")
    print(f"missing_detail={missing_detail_path}")


def main() -> None:
    """Parse paths and generate the separate NC-engineered Feature CSV."""
    parser = argparse.ArgumentParser(description="Build NC-derived engineered Features for Model 2.")
    parser.add_argument("--dataset", default=DATASET_NAME, help="작업번호. 예: 26M2270D_F03")
    parser.add_argument("--input-root", type=Path, help="파싱된 NC 데이터 루트")
    parser.add_argument("--output", type=Path, help="Feature CSV 출력 경로")
    parser.add_argument("--missingness-output", type=Path, help="Feature별 공란 통계 CSV 출력 경로")
    parser.add_argument("--missing-detail-output", type=Path, help="공란 Feature 상세 CSV 출력 경로")
    args = parser.parse_args()

    paths = get_dataset_paths(args.dataset)
    input_root = args.input_root or paths.parsed_nc_root
    output_path = args.output or paths.feature_engineering_root / "nc_engineered_features.csv"
    rows = build_rows(input_root)
    print(f"input={input_root}")
    write_engineered_outputs(rows, output_path, args.missingness_output, args.missing_detail_output)


if __name__ == "__main__":
    main()
