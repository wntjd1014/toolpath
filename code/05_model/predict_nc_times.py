"""Predict operating minutes directly from a normalized NC folder with Model 2.

--nc-root points to one work order's 'nc data' folder with process subfolders.
Provide a trusted fitted Model 2 and a new output CSV path.
Pass --model1 to include predictions from a trusted fitted Model 1.
Pass --parse-mode csv to write and reread detailed parsing CSVs in temporary storage.
Pass --workers N to read and summarize NC files in parallel (default: 1).
"""

import argparse
import csv
import math
import pickle
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from tempfile import TemporaryDirectory
from pathlib import Path

CODE_ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [
    str(CODE_ROOT), str(CODE_ROOT / "01_nc"), str(CODE_ROOT / "03_build"),
    str(CODE_ROOT / "05_model" / "model1"), str(CODE_ROOT / "05_model" / "model2"),
]

import numpy as np

from build_nc_engineered_features import build_engineered_row, summarize_engineered_blocks
from build_program_features import aggregate_events, summarize_basic_blocks
from common.model2_training import TIME_FEATURE, aggregate_feed_time, cached_feed_time_minutes
from common.nc_block_rows import aggregate_block_rows, to_float
from common.program_ids import normalize_program_id
from nc_parse_structured import parse_lines
from train_model1 import UNKNOWN_PROCESS, normalize_process_name, predict, transform_matrix
from train_model2_linear_residual import predict_model


def summarize_program(path, process, *, timings=None):
    """Compute the existing Model 1 and Model 2 inputs in one NC scan."""
    basic = summarize_basic_blocks({"a_commanded", "c_commanded", "move_distance_status", "coordinate_frame_id"})
    engineered = summarize_engineered_blocks(set())
    next(basic)
    next(engineered)
    events = []
    feed_minutes = 0.0
    eligible_blocks = timed_blocks = 0
    basic_seconds = engineered_seconds = callback_seconds = 0.0

    def accept_block(row):
        """Update both summaries and the nominal numeric-feed time."""
        nonlocal feed_minutes, eligible_blocks, timed_blocks, basic_seconds, engineered_seconds, callback_seconds
        callback_started = time.perf_counter() if timings is not None else 0.0
        distance = to_float(row["move_distance"])
        feed = str(row["feed_rate"]).strip()
        numeric_feed = to_float(row["feed_rate"])
        block = row, distance, feed, numeric_feed
        stage_started = time.perf_counter() if timings is not None else 0.0
        basic.send(block)
        if timings is not None:
            basic_seconds += time.perf_counter() - stage_started
            stage_started = time.perf_counter()
        engineered.send(block)
        if timings is not None:
            engineered_seconds += time.perf_counter() - stage_started
        if row["move_distance_status"] != "rotary_only" and feed != "F MAX" and (distance is None or distance > 0):
            eligible_blocks += 1
            if distance is not None and numeric_feed is not None and numeric_feed > 0:
                feed_minutes += distance / numeric_feed
                timed_blocks += 1
        if timings is not None:
            callback_seconds += time.perf_counter() - callback_started

    parse_started = time.perf_counter() if timings is not None else 0.0
    with path.open(encoding="latin-1", errors="replace") as source:
        metadata = parse_lines(source, source_path=path, on_block=accept_block, on_event=events.append)
    if timings is not None:
        timings["nc_parse_io_seconds"] = time.perf_counter() - parse_started - callback_seconds
    stage_started = time.perf_counter() if timings is not None else 0.0
    basic_result = basic.send(None)
    if timings is not None:
        basic_seconds += time.perf_counter() - stage_started
        stage_started = time.perf_counter()
    engineered_result = engineered.send(None)
    if timings is not None:
        engineered_seconds += time.perf_counter() - stage_started
        timings["basic_features_seconds"] = basic_seconds
        timings["engineered_features_seconds"] = engineered_seconds
    return assemble_program_row(
        path, process, metadata, basic_result, engineered_result, aggregate_events(rows=events),
        feed_minutes, timed_blocks / eligible_blocks if eligible_blocks else "",
    )


def summarize_program_from_csv(path, process):
    """Write detailed parsing CSVs and calculate features using the existing CSV readers."""
    with TemporaryDirectory(prefix="toolpath_parse_") as folder:
        output_dir = Path(folder)
        with path.open(encoding="latin-1", errors="replace") as source:
            metadata = parse_lines(source, source_path=path, output_dir=output_dir)
        blocks = output_dir / f"{path.name}_nc_blocks.csv"
        basic, engineered = aggregate_block_rows(blocks, summarize_basic_blocks, summarize_engineered_blocks)
        events = aggregate_events(output_dir / f"{path.name}_nc_events.csv")
        feed = aggregate_feed_time(blocks)
    return assemble_program_row(
        path, process, metadata, basic, engineered, events,
        cached_feed_time_minutes(feed), feed["feed_time_coverage"],
    )


def assemble_program_row(path, process, metadata, basic, engineered, events, feed_minutes, coverage):
    """Combine program-level features into the shared model input format."""
    derived = build_engineered_row(path.name, process, engineered, events["tool_call_count"])
    return {
        **derived,
        **basic,
        **events,
        "nc_line_count": metadata["line_count"],
        "header_feed": metadata["header_feed"],
        "header_z_feed": metadata["header_z_feed"],
        "allowance": metadata["allowance"],
        "parse_unknown_count": metadata["unknown_count"],
        TIME_FEATURE: feed_minutes,
        "feed_time_coverage": coverage,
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
    parser.add_argument("--parse-mode", choices=("direct", "csv"), default="direct")
    parser.add_argument("--workers", type=int, default=1, help="CPU processes for reading and summarizing NC files")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be at least 1")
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

    relative_paths = [path.relative_to(args.nc_root) for path in programs]
    ids = [normalize_program_id(path.as_posix()) for path in relative_paths]
    if len(set(ids)) != len(ids):
        parser.error("Duplicate normalized program IDs under --nc-root")
    summarize = summarize_program_from_csv if args.parse_mode == "csv" else summarize_program
    processes = ["/".join(path.parts[:-1]) for path in relative_paths]
    workers = min(args.workers, len(programs))
    if workers == 1:
        rows = map(summarize, programs, processes)
    else:
        with ProcessPoolExecutor(max_workers=workers) as executor:
            rows = list(executor.map(summarize, programs, processes))

    predictions = []
    for relative, row in zip(relative_paths, rows, strict=True):
        model1_minutes, model2_minutes = predict_program(row, model1, model2)
        predictions.append({
            "work_order": args.work_order,
            "program_id": relative.as_posix(),
            "program_file": relative.name,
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
