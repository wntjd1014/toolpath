# CMD
# python -B "D:\toolpath\code\99_archive\model_experiments\compare_model2_motion_feed_time.py"

"""Compare nominal time shares for short moves and direction changes on blend_262."""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

from compare_model2_feed_time import read_csv, write_csv
import train_model2_feed_time_blend as blend
from common.model2_training import baseline_folds

BUILD_CODE = Path(__file__).resolve().parents[2] / "03_build"
if str(BUILD_CODE) not in sys.path:
    sys.path.insert(0, str(BUILD_CODE))

from build_nc_engineered_features import DIRECTION_CHANGE_COSINE, SHORT_MOVE_THRESHOLD  # noqa: E402

BASELINE = blend.OUTPUT
REFERENCE = blend.residual.REFERENCE
OUTPUT = BASELINE.with_name("blend_262_motion_feed_time_01")
SHORT = "short_move_feed_time_ratio"
TURN = "direction_change_feed_time_ratio"
FEATURES = (SHORT, TURN)
NOMINAL = blend.residual.TIME_FEATURE
PROGRAM_KEY = blend.residual.program_key
COORDINATES = ("delta_x", "delta_y", "delta_z")
FRAME_FIELDS = ("coordinate_frame", "coordinate_frame_id")
STR_FIELDS = (*FRAME_FIELDS, "move_distance_status", "feed_rate_effective")
PARSER_TYPES = {
    **{name: "category" for name in STR_FIELDS},
    **{name: "float64" for name in (*COORDINATES, "move_distance", "cycle_call")},
}
CHUNK_SIZE = 250_000
FEATURE_FIELDS = (
    "work_order", "program_id", *FEATURES, "short_move_feed_minutes",
    "direction_change_feed_minutes", NOMINAL, "timed_block_count",
    "motion_block_count", "source_path", "source_size_bytes", "source_mtime_ns",
)
VARIANTS = {
    "short_moves": (SHORT,),
    "direction_changes": (TURN,),
    "both": FEATURES,
}


def label_at(series, index):
    """Return a stable text value across chunks with different category codes."""
    value = series.iat[index]
    return value if pd.notna(value) else None


def category_mask(series, label):
    """Mark a category without treating missing values as that category."""
    if label not in series.cat.categories:
        return np.zeros(len(series), dtype=bool)
    return series.cat.codes.to_numpy() == series.cat.categories.get_loc(label)


def direction_changes(chunk, vectors, lengths, last_frame, last_cycle, last_direction):
    """Mark the current block at turns using the existing coordinate and cycle reset rules."""
    first_frame = tuple(label_at(chunk[name], 0) for name in FRAME_FIELDS)
    end_frame = tuple(label_at(chunk[name], -1) for name in FRAME_FIELDS)
    cycles = chunk["cycle_call"].to_numpy() == 1
    reset = category_mask(chunk["move_distance_status"], "unresolved_position")
    reset[0] |= first_frame != last_frame or last_cycle
    reset[1:] |= cycles[:-1]
    for name in FRAME_FIELDS:
        codes = chunk[name].cat.codes.to_numpy()
        reset[1:] |= codes[1:] != codes[:-1]
    span = np.cumsum(reset)
    indices = np.flatnonzero(np.isfinite(lengths) & (lengths > 0))
    changed = np.zeros(len(chunk), dtype=bool)
    if indices.size:
        directions = vectors[indices] / lengths[indices, None]
        cosine = np.einsum("ij,ij->i", directions[:-1], directions[1:])
        changed[indices[1:]] = (span[indices[:-1]] == span[indices[1:]]) & (cosine < DIRECTION_CHANGE_COSINE)
        if last_direction is not None and span[indices[0]] == 0:
            changed[indices[0]] = np.dot(last_direction, directions[0]) < DIRECTION_CHANGE_COSINE
        last_direction = directions[-1].copy() if span[indices[-1]] == span[-1] else None
    elif span[-1]:
        last_direction = None
    if cycles[-1]:
        last_direction = None
    return changed, end_frame, bool(cycles[-1]), last_direction


def summarize_blocks(path, chunk_size=CHUNK_SIZE):
    """Aggregate existing numeric-feed time over all, short, and turning blocks."""
    total = short_time = turn_time = 0.0
    timed_count = move_count = 0
    frame, cycle, direction = None, False, None
    chunks = pd.read_csv(
        path, encoding="utf-8-sig", usecols=PARSER_TYPES.keys(),
        dtype=PARSER_TYPES, chunksize=chunk_size,
    )
    for chunk in chunks:
        if chunk.empty:
            continue
        move_count += len(chunk)
        distances = chunk["move_distance"].to_numpy()
        feed = chunk["feed_rate_effective"].cat
        feed_lookup = np.r_[np.nan, pd.to_numeric(feed.categories, errors="coerce")]
        rates = feed_lookup[feed.codes.to_numpy(dtype=np.int32) + 1]
        timed = (
            np.isfinite(distances) & (distances > 0)
            & np.isfinite(rates) & (rates > 0)
            & ~category_mask(chunk["move_distance_status"], "rotary_only")
        )
        per_block = np.divide(distances, rates, out=np.zeros(len(chunk)), where=timed)
        vectors = chunk[list(COORDINATES)].to_numpy()
        lengths = np.sqrt(np.einsum("ij,ij->i", vectors, vectors))
        turn, frame, cycle, direction = direction_changes(
            chunk, vectors, lengths, frame, cycle, direction,
        )
        short = (lengths > 0) & (lengths <= SHORT_MOVE_THRESHOLD)
        timed_count += int(timed.sum())
        total += float(per_block.sum())
        short_time += float(per_block[short].sum())
        turn_time += float(per_block[turn].sum())
    return {
        SHORT: short_time / total if total else "",
        TURN: turn_time / total if total else "",
        "short_move_feed_minutes": short_time,
        "direction_change_feed_minutes": turn_time,
        NOMINAL: total,
        "timed_block_count": timed_count,
        "motion_block_count": move_count,
    }


def check_source(row):
    """Ensure the parsed input still matches the existing feed-time baseline."""
    path = Path(row["source_path"])
    stat = path.stat()
    if (stat.st_size, stat.st_mtime_ns) != (int(row["source_size_bytes"]), int(row["source_mtime_ns"])):
        raise ValueError(f"Parsed input changed since the baseline: {path}")
    return path


def validate_time(row, computed):
    """Check that new aggregation uses the same block and time population as the baseline."""
    if (
        int(computed["timed_block_count"]) != int(row["timed_block_count"])
        or int(computed["motion_block_count"]) != int(row["motion_block_count"])
        or not math.isclose(float(computed[NOMINAL]), float(row[NOMINAL] or 0), rel_tol=1e-10, abs_tol=1e-9)
    ):
        raise ValueError(f"Calculated block counts or feed time differ from the baseline: {row['program_id']}")


def compute(row):
    """Read and verify one NC program before adding it to the experiment cache."""
    path = check_source(row)
    computed = summarize_blocks(path)
    check_source(row)
    validate_time(row, computed)
    return {
        **{field: row[field] for field in ("work_order", "program_id", "source_path", "source_size_bytes", "source_mtime_ns")},
        **computed,
    }


def get_features(output, workers):
    """Reuse validated feature rows and checkpoint finished NC scans."""
    base = blend.residual.read_program_index(REFERENCE / "feed_time_features.csv")
    cache_path = output / "motion_feed_time_features.csv"
    stamp_fields = ("source_path", "source_size_bytes", "source_mtime_ns")
    cache = {}
    if cache_path.is_file():
        for key, row in blend.residual.read_program_index(cache_path).items():
            original = base[key]
            if all(row[field] == original[field] for field in stamp_fields):
                check_source(original)
                validate_time(original, row)
                cache[key] = row

    pending = sorted((row for key, row in base.items() if key not in cache),
                     key=lambda row: int(row["source_size_bytes"]), reverse=True)
    if not pending:
        return cache
    started = time.monotonic()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        progress = {pool.submit(compute, row): row for row in pending}
        try:
            for future in as_completed(progress):
                row = future.result()
                cache[PROGRAM_KEY(row)] = row
                elapsed = time.monotonic() - started
                if len(cache) % 5 == 0 or len(cache) == len(base):
                    print(f"features={len(cache)}/{len(base)} elapsed_seconds={elapsed:.0f}", flush=True)
                    write_csv(cache_path, FEATURE_FIELDS, [cache[k] for k in sorted(cache)])
        finally:
            if cache:
                write_csv(cache_path, FEATURE_FIELDS, [cache[k] for k in sorted(cache)])
    return cache


def evaluate(output, cache):
    """Evaluate the three additions using the stored baseline fold assignment."""
    config, metadata, actual, feed, rapid, _, matrices = blend.load_inputs()
    keys = [PROGRAM_KEY(row) for row in metadata]
    if len(keys) != len(set(keys)) or set(keys) != set(cache):
        raise ValueError("Experiment features and baseline rows differ")
    base_predictions = read_csv(BASELINE / "cv_predictions.csv")
    base_metrics = read_csv(BASELINE / "metrics.csv")
    splits = baseline_folds(base_predictions, metadata, config, actual)
    before = {(r["process_mode"], r["validation"]): r for r in base_metrics}
    scores = [{"variant": "baseline", **r, "wape_change_pp": 0.0} for r in base_metrics]
    predictions = [{"variant": "baseline", **r} for r in base_predictions]
    affected = {
        PROGRAM_KEY(row) for row in metadata
        if row["work_order"] == "26M4230D_F03" and row["process_folder"].replace(" ", "") == "3\uCD95\uC815\uC0AD"
    }
    for process, (names, matrix) in matrices.items():
        for variant, feature_names in VARIANTS.items():
            additions = [
                [float(cache[key][name]) if cache[key][name] != "" else None for name in feature_names]
                for key in keys
            ]
            extended = [row + new for row, new in zip(matrix, additions, strict=True)]
            metrics, estimates = blend.cross_validate(
                process, extended, len(names) + len(feature_names), metadata, actual, feed, rapid, splits, config,
            )
            for score in metrics:
                baseline = before[process, score["validation"]]
                delta = score["wape_percent"] - float(baseline["wape_percent"])
                scores.append({"variant": variant, **score, "wape_change_pp": delta})
            predictions.extend({"variant": variant, **row} for row in estimates)
            print(f"validated={process}/{variant}", flush=True)

    diagnostics = []
    for variant in ("baseline", *VARIANTS):
        for process in matrices:
            subset = [
                r for r in predictions if r["variant"] == variant and r["process_mode"] == process
                and r["validation"] == "group-kfold" and PROGRAM_KEY(r) in affected
            ]
            assert len(subset) == len(affected)
            actual_minutes = sum(float(r["actual_minutes"]) for r in subset)
            diagnostics.append({
                "variant": variant, "process_mode": process, "work_order": "26M4230D_F03",
                "process_folder": "3\uCD95\uC815\uC0AD", "programs": len(subset), "actual_minutes": actual_minutes,
                "wape_percent": 100 * sum(float(r["absolute_error_minutes"]) for r in subset) / actual_minutes,
                "signed_error_minutes": sum(float(r["error_minutes"]) for r in subset),
            })

    write_csv(output / "metrics.csv", list(scores[0]), scores)
    write_csv(output / "cv_predictions.csv", list(predictions[0]), predictions)
    write_csv(output / "work_order_diagnostics.csv", list(diagnostics[0]), diagnostics)
    (output / "config.json").write_text(json.dumps({
        "baseline": str(BASELINE), "feed_time_reference": str(REFERENCE),
        "rows": len(keys), "variants": VARIANTS, "short_move_mm": SHORT_MOVE_THRESHOLD,
        "direction_change_cosine": DIRECTION_CHANGE_COSINE, "fold_source": "baseline cv_predictions.csv",
        "zero_time_share": "missing; use the baseline fold-local imputation policy",
    }, indent=2), encoding="utf-8")


def main():
    """Generate reusable experimental features and compare all four validation setups."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be at least one")
    output = args.output.resolve()
    if output in {BASELINE.resolve(), REFERENCE.resolve()}:
        parser.error("Use a separate experiment output folder")
    output.mkdir(parents=True, exist_ok=True)
    cache = get_features(output, args.workers)
    evaluate(output, cache)
    print(f"output={output}", flush=True)


if __name__ == "__main__":
    main()
