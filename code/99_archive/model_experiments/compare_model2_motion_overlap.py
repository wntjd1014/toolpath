# CMD
# python -B "D:\toolpath\code\99_archive\model_experiments\compare_model2_motion_overlap.py"

"""짧은 이동과 큰 방향 전환이 겹친 예상 이송시간 비중을 Model 2에서 검증한다."""

import argparse
import math
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

import compare_model2_motion_feed_time as motion

blend = motion.blend
OUTPUT = Path(__file__).resolve().with_name("model2_motion_overlap_01")
FEATURE = "short_turn_overlap_feed_time_ratio"
OVERLAP_MINUTES = "short_turn_overlap_feed_minutes"
STAMP = ("source_path", "source_size_bytes", "source_mtime_ns")
FEATURE_FIELDS = ("work_order", "program_id", FEATURE, OVERLAP_MINUTES, motion.NOMINAL, *STAMP)


def compute_overlap(row):
    """기존 NC 블록 기준을 적용해 두 조건의 교집합 시간과 비중을 집계한다."""
    path = motion.check_source(row)
    frame, cycle, direction = None, False, None
    total = overlap = 0.0
    timed_count = block_count = 0
    chunks = pd.read_csv(
        path, encoding="utf-8-sig", usecols=motion.PARSER_TYPES.keys(),
        dtype=motion.PARSER_TYPES, chunksize=motion.CHUNK_SIZE,
    )
    for chunk in chunks:
        if chunk.empty:
            continue
        distances = chunk["move_distance"].to_numpy()
        feed = chunk["feed_rate_effective"].cat
        lookup = np.r_[np.nan, pd.to_numeric(feed.categories, errors="coerce")]
        rates = lookup[feed.codes.to_numpy(dtype=np.int32) + 1]
        timed = (
            np.isfinite(distances) & (distances > 0)
            & np.isfinite(rates) & (rates > 0)
            & ~motion.category_mask(chunk["move_distance_status"], "rotary_only")
        )
        minutes = np.divide(distances, rates, out=np.zeros(len(chunk)), where=timed)
        vectors = chunk[list(motion.COORDINATES)].to_numpy()
        lengths = np.sqrt(np.einsum("ij,ij->i", vectors, vectors))
        turns, frame, cycle, direction = motion.direction_changes(
            chunk, vectors, lengths, frame, cycle, direction,
        )
        short = (lengths > 0) & (lengths <= motion.SHORT_MOVE_THRESHOLD)
        overlap += float(minutes[short & turns].sum())
        total += float(minutes.sum())
        timed_count += int(timed.sum())
        block_count += len(chunk)

    motion.check_source(row)
    motion.validate_time(row, {
        motion.NOMINAL: total, "timed_block_count": timed_count, "motion_block_count": block_count,
    })
    upper = min(float(row["short_move_feed_minutes"]), float(row["direction_change_feed_minutes"]))
    if not 0 <= overlap <= upper + 1e-9:
        raise ValueError(f"Overlap is outside the existing time totals: {row['program_id']}")
    return {
        **{name: row[name] for name in ("work_order", "program_id", *STAMP)},
        FEATURE: overlap / total if total else "",
        OVERLAP_MINUTES: overlap,
        motion.NOMINAL: total,
    }


def load_overlap(prior, output, workers):
    """중단 후 재실행할 때 이미 검증한 프로그램 집계를 재사용한다."""
    cache_path = output / "overlap_features.csv"
    cache = {}
    if cache_path.is_file():
        for key, row in blend.residual.read_program_index(cache_path).items():
            original = prior.get(key)
            if original and all(row[field] == original[field] for field in STAMP):
                motion.check_source(original)
                cache[key] = row
    pending = sorted(
        (row for key, row in prior.items() if key not in cache),
        key=lambda row: int(row["source_size_bytes"]), reverse=True,
    )
    started = time.monotonic()
    if pending:
        print(f"features={len(cache)}/{len(prior)} workers={workers}", flush=True)
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(compute_overlap, row) for row in pending]
            try:
                for future in as_completed(futures):
                    row = future.result()
                    cache[motion.PROGRAM_KEY(row)] = row
                    if len(cache) % 10 == 0 or len(cache) == len(prior):
                        motion.write_csv(cache_path, FEATURE_FIELDS, [cache[key] for key in sorted(cache)])
                        elapsed = time.monotonic() - started
                        print(f"features={len(cache)}/{len(prior)} elapsed_seconds={elapsed:.0f}", flush=True)
            finally:
                if cache:
                    motion.write_csv(cache_path, FEATURE_FIELDS, [cache[key] for key in sorted(cache)])
    return cache


def evaluate(prior, overlap, output):
    """기존 두 파생변수 모델과 교집합을 추가한 모델을 같은 분할에서 비교한다."""
    config, metadata, actual, feed, rapid, _, matrices = blend.load_inputs()
    keys = [motion.PROGRAM_KEY(row) for row in metadata]
    if len(keys) != 262 or len(set(keys)) != len(keys) or set(keys) != set(prior) or set(keys) != set(overlap):
        raise ValueError("Expected the same 262 program keys in every input")
    previous = [
        row for row in motion.read_csv(motion.OUTPUT / "cv_predictions.csv") if row["variant"] == "both"
    ]
    splits = motion.baseline_folds(previous, metadata, config, actual)
    previous_metrics = {
        (row["process_mode"], row["validation"]): row
        for row in motion.read_csv(motion.OUTPUT / "metrics.csv") if row["variant"] == "both"
    }
    scores, predictions = [], []
    for process, (names, matrix) in matrices.items():
        baseline_wape = {}
        for variant, features in (
            ("both", motion.FEATURES), ("both_plus_overlap", (*motion.FEATURES, FEATURE)),
        ):
            extra = [
                [float(value) if value != "" else None for value in (
                    (overlap if name == FEATURE else prior)[key][name] for name in features
                )] for key in keys
            ]
            extended = [row + values for row, values in zip(matrix, extra, strict=True)]
            metrics, estimates = blend.cross_validate(
                process, extended, len(names) + len(features),
                metadata, actual, feed, rapid, splits, config,
            )
            for score in metrics:
                mode = score["validation"]
                wape = score["wape_percent"]
                if variant == "both":
                    expected = float(previous_metrics[process, mode]["wape_percent"])
                    if not math.isclose(wape, expected, rel_tol=1e-9, abs_tol=1e-9):
                        print(f"prior_wape={expected:.9f} reproduced_wape={wape:.9f} {process}/{mode}", flush=True)
                    baseline_wape[mode] = wape
                scores.append({"variant": variant, **score, "wape_change_pp": wape - baseline_wape[mode]})
            predictions.extend({"variant": variant, **row} for row in estimates)
            print(f"validated={process}/{variant}", flush=True)

    motion.write_csv(output / "metrics.csv", list(scores[0]), scores)
    motion.write_csv(output / "cv_predictions.csv", list(predictions[0]), predictions)


def main():
    """실험 폴더에 파생변수, 교차검증 지표, 프로그램별 예측을 저장한다."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be at least 1")

    prior = blend.residual.read_program_index(motion.OUTPUT / "motion_feed_time_features.csv")
    if len(prior) != 262:
        raise ValueError("Expected the previous 262-program motion feature cache")
    OUTPUT.mkdir(exist_ok=True)
    overlap = load_overlap(prior, OUTPUT, args.workers)
    evaluate(prior, overlap, OUTPUT)
    print(f"output={OUTPUT}", flush=True)


if __name__ == "__main__":
    main()
