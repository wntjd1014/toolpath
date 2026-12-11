"""Predict operating minutes directly from a normalized NC folder with Model 2.

--nc-root points to one work order's 'nc data' folder with process subfolders.
Provide a trusted fitted Model 2 and a new output CSV path.
Pass --model1 to include predictions from a trusted fitted Model 1.
"""

import argparse
import csv
import math
import pickle
import sys
from pathlib import Path

CODE_ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [
    str(CODE_ROOT), str(CODE_ROOT / "01_nc"), str(CODE_ROOT / "03_build"),
    str(CODE_ROOT / "05_model" / "model1"), str(CODE_ROOT / "05_model" / "model2"),
]

import numpy as np

from build_nc_engineered_features import build_engineered_row, summarize_engineered_blocks
from build_program_features import aggregate_events, summarize_basic_blocks
from common.model2_training import TIME_FEATURE
from common.nc_block_rows import to_float
from common.program_ids import normalize_program_id
from nc_parse_structured import parse_lines
from train_model1 import UNKNOWN_PROCESS, normalize_process_name, predict, transform_matrix
from train_model2_linear_residual import predict_model


def summarize_program(path, process):
    """Compute the existing Model 1 and Model 2 inputs in one NC scan."""
    basic = summarize_basic_blocks({"a_commanded", "c_commanded", "move_distance_status", "coordinate_frame_id"})
    engineered = summarize_engineered_blocks(set())
    next(basic)
    next(engineered)
    events = []
    feed_minutes = 0.0
    eligible_blocks = timed_blocks = 0

    def accept_block(row):
        """Update both summaries and the nominal numeric-feed time."""
        nonlocal feed_minutes, eligible_blocks, timed_blocks
        distance = to_float(row["move_distance"])
        feed = str(row["feed_rate"]).strip()
        numeric_feed = to_float(row["feed_rate"])
        block = row, distance, feed, numeric_feed
        basic.send(block)
        engineered.send(block)
        if row["move_distance_status"] != "rotary_only" and feed != "F MAX" and (distance is None or distance > 0):
            eligible_blocks += 1
            if distance is not None and numeric_feed is not None and numeric_feed > 0:
                feed_minutes += distance / numeric_feed
                timed_blocks += 1

    with path.open(encoding="latin-1", errors="replace") as source:
        metadata = parse_lines(source, source_path=path, on_block=accept_block, on_event=events.append)
    event_counts = aggregate_events(rows=events)
    derived = build_engineered_row(path.name, process, engineered.send(None), event_counts["tool_call_count"])
    return {
        **derived,
        **basic.send(None),
        **event_counts,
        "nc_line_count": metadata["line_count"],
        "header_feed": metadata["header_feed"],
        "header_z_feed": metadata["header_z_feed"],
        "allowance": metadata["allowance"],
        "parse_unknown_count": metadata["unknown_count"],
        TIME_FEATURE: feed_minutes,
        "feed_time_coverage": timed_blocks / eligible_blocks if eligible_blocks else "",
    }


def model_vector(row, features):
    """Apply the saved column order and training-time process encoding."""
    categories = {name.split("=", 1)[1] for name in features if name.startswith("process_folder=")}
    process = normalize_process_name(row["process_folder"])
    if process not in categories:
        process = UNKNOWN_PROCESS
    missing = [name for name in features if name not in row and not name.startswith("process_folder=")]
    if missing:
        raise ValueError(f"{row['program_id']}: unsupported model features: {missing}")
    return [
        float(name.split("=", 1)[1] == process) if name.startswith("process_folder=") else to_float(row[name])
        for name in features
    ]


def predict_program(row, model1, model2):
    """Predict operating minutes with Model 2 and, if supplied, Model 1."""
    model1_minutes = None
    if model1 is not None:
        matrix1 = [model_vector(row, model1["feature_names"])]
        scaled = transform_matrix(matrix1, model1["preprocessor"])
        model1_minutes = (
            predict(scaled, model1["coefficients"])[0]
            if model1["model_type"] == "ridge" else float(model1["model"].predict(scaled)[0])
        )
        if not math.isfinite(model1_minutes):
            raise ValueError(f"{row['program_id']}: non-finite Model 1 prediction")
    features = model2["features"]
    matrix2 = [model_vector(row, features)]
    rapid = to_float(row["rapid_distance"])
    if rapid is None or rapid < 0 or any(
        matrix2[0][i] is None or matrix2[0][i] < 0 for i in model2["size_columns"]
    ):
        raise ValueError(f"{row['program_id']}: missing or invalid Model 2 motion statistics")
    _, _, _, model2_minutes = predict_model(
        model2, matrix2, np.array([row[TIME_FEATURE]]), np.array([rapid]),
    )
    if not math.isfinite(model2_minutes[0]):
        raise ValueError(f"{row['program_id']}: non-finite Model 2 prediction")
    return model1_minutes, float(model2_minutes[0])


def main():
    """Read new programs and save one prediction row per program."""
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("nc-root", "model2", "output"):
        parser.add_argument(f"--{flag}", type=Path, required=True)
    parser.add_argument("--model1", type=Path, help="Optional fitted Model 1 file")
    parser.add_argument("--work-order", required=True)
    args = parser.parse_args()
    if args.output.suffix.lower() != ".csv" or args.output.exists():
        parser.error("--output must be a new .csv file")
    programs = sorted(path for path in args.nc_root.rglob("*") if path.is_file() and path.suffix.upper() == ".H")
    if not programs:
        parser.error("No .H files found under --nc-root")
    model1 = None
    if args.model1 is not None:
        with args.model1.open("rb") as source:
            model1 = pickle.load(source)
        if model1.get("target_column") != "run_minutes_total":
            parser.error("Model 1 must predict run_minutes_total")
        if model1.get("model_type") not in {"ridge", "elasticnet", "extra_trees"}:
            parser.error("Expected a standard Model 1")
    with args.model2.open("rb") as source:
        model2 = pickle.load(source)
    if model2.get("target_column") != "run_minutes_total":
        parser.error("Model 2 must predict run_minutes_total")
    if model2.get("time_feature") != TIME_FEATURE:
        parser.error("Expected a linear-residual Model 2")

    ids = [normalize_program_id(path.relative_to(args.nc_root).as_posix()) for path in programs]
    if len(set(ids)) != len(ids):
        parser.error("Duplicate normalized program IDs under --nc-root")
    predictions = []
    for path in programs:
        relative = path.relative_to(args.nc_root)
        process = "/".join(relative.parts[:-1])
        row = summarize_program(path, process)
        model1_minutes, model2_minutes = predict_program(row, model1, model2)
        predictions.append({
            "work_order": args.work_order,
            "program_id": relative.as_posix(),
            "program_file": path.name,
            **({"model1_run_minutes": model1_minutes} if args.model1 is not None else {}),
            "model2_run_minutes": model2_minutes,
            TIME_FEATURE: row[TIME_FEATURE],
            "feed_time_coverage": row["feed_time_coverage"],
            "parse_unknown_count": row["parse_unknown_count"],
            "distance_known_ratio": row["distance_known_ratio"],
        })
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8-sig", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=list(predictions[0]))
        writer.writeheader()
        writer.writerows(predictions)
    print(f"programs={len(predictions)} output={args.output}")


if __name__ == "__main__":
    main()
