# CMD
# python -B "D:\toolpath\code\99_archive\model_experiments\compare_model2_feed_time.py"

r"""Compare four ExtraTrees input sets using the v06 baseline cross-validation.

Run from the project root: python -B code/99_archive/model_experiments/compare_model2_feed_time.py
Parsed blocks are read once per program. A source change invalidates its cached row.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor


CODE_ROOT = Path(__file__).resolve().parents[2]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from common.paths import ANALYSIS_BASE_ROOT, TARGET_TESTS_ROOT, WORK_ROOT  # noqa: E402
from common.model2_training import program_key, read_csv, write_csv  # noqa: E402


MODELS_ROOT = TARGET_TESTS_ROOT / "v06" / "model2" / "models"
REFERENCE = MODELS_ROOT / "kfold_262" / "nc_engineered" / "without_process"
OUTPUT = MODELS_ROOT / "feed_time_262"
PRIOR_FEED_CACHE = MODELS_ROOT / "feed_time_263" / "feed_time_features.csv"
TIME_FEATURE = "program_feed_time_minutes"
DROP = {"nc_line_count", "distance_known_count"}
CACHE_FIELDS = [
    "work_order", "program_id", TIME_FEATURE, "feed_time_coverage",
    "timed_block_count", "eligible_block_count", "motion_block_count", "numeric_feed_distance",
    "source_path", "source_size_bytes", "source_mtime_ns",
]

sys.path.insert(0, str(CODE_ROOT / "05_model" / "model1"))
from train_model1 import (  # noqa: E402
    build_feature_matrix,
    fit_preprocessor,
    load_training_datasets,
    make_validation_folds,
    regression_metrics,
    transform_matrix,
)


def block_sources(work_orders):
    """Index the parsed movement CSVs by work order and program ID."""
    paths = {}
    for work_order in sorted(work_orders):
        folder = ANALYSIS_BASE_ROOT / work_order / "nc data"
        for path in folder.rglob("*_nc_blocks.csv"):
            program = path.name.removesuffix("_nc_blocks.csv")
            if path.parent.name.casefold() != Path(program).stem.casefold():
                continue
            program_id = (path.parent.parent.relative_to(folder) / program).as_posix()
            key = program_key({"work_order": work_order, "program_id": program_id})
            if key in paths:
                raise ValueError(f"Duplicate parsed program: {key}")
            paths[key] = path
    return paths


def aggregate_feed_time(source):
    """Sum distance divided by applied feed for numeric-feed XYZ movement blocks."""
    block_count = eligible_count = timed_count = 0
    minutes = numeric_distance = 0.0
    fields = ["move_distance", "move_distance_status", "feed_rate_effective"]
    for chunk in pd.read_csv(source, encoding="utf-8-sig", usecols=fields, dtype=str, chunksize=150_000):
        feed_text = chunk["feed_rate_effective"].str.strip()
        feed = pd.to_numeric(feed_text, errors="coerce").to_numpy(dtype=float)
        distance = pd.to_numeric(chunk["move_distance"], errors="coerce").to_numpy(dtype=float)
        xyz = chunk["move_distance_status"].ne("rotary_only").to_numpy(dtype=bool)
        rapid = feed_text.str.upper().eq("F MAX").to_numpy(dtype=bool)
        distance_known = np.isfinite(distance)
        feed_known = np.isfinite(feed)
        eligible = xyz & ~rapid & (~distance_known | (distance > 0))
        timed = eligible & distance_known & feed_known & (feed > 0)

        block_count += len(chunk)
        eligible_count += int(eligible.sum())
        timed_count += int(timed.sum())
        minutes += float((distance[timed] / feed[timed]).sum())
        numeric_distance += float(distance[distance_known & feed_known].sum())

    return {
        TIME_FEATURE: minutes if timed_count else "",
        "feed_time_coverage": timed_count / eligible_count if eligible_count else "",
        "timed_block_count": timed_count,
        "eligible_block_count": eligible_count,
        "motion_block_count": block_count,
        "numeric_feed_distance": numeric_distance,
    }


def load_feed_times(metadata, features, matrix):
    """Calculate missing cache rows and check parsed blocks against the input snapshot."""
    cache_path = OUTPUT / "feed_time_features.csv"
    cache = {program_key(row): row for row in read_csv(cache_path)} if cache_path.exists() else {}
    keys = [program_key(row) for row in metadata]
    if len(keys) != len(set(keys)) or set(cache) - set(keys):
        raise ValueError("Duplicate training IDs or unexpected cache rows")
    if PRIOR_FEED_CACHE.is_file():
        keys_set = set(keys)
        for row in read_csv(PRIOR_FEED_CACHE):
            key = program_key(row)
            if key in keys_set:
                cache.setdefault(key, row)
    sources = block_sources({key[0] for key in keys})
    missing = set(keys) - set(sources)
    if missing:
        raise FileNotFoundError(f"Missing parsed blocks: {sorted(missing)}")

    blocks_column = features.index("motion_block_count")
    distance_column = features.index("feed_distance")
    calculated = 0
    for index, (key, meta, values) in enumerate(zip(keys, metadata, matrix), 1):
        source = sources[key]
        info = source.stat()
        stamp = {
            "source_path": str(source),
            "source_size_bytes": info.st_size,
            "source_mtime_ns": info.st_mtime_ns,
        }
        entry = cache.get(key)
        reused = entry is not None and all(str(entry[field]) == str(value) for field, value in stamp.items())
        if not reused:
            entry = {
                "work_order": meta["work_order"],
                "program_id": meta["program_id"],
                **aggregate_feed_time(source),
                **stamp,
            }
            current = source.stat()
            if (current.st_size, current.st_mtime_ns) != (info.st_size, info.st_mtime_ns):
                raise RuntimeError(f"Parsed file changed during calculation: {source}")
        if int(entry["motion_block_count"]) != values[blocks_column]:
            raise ValueError(f"Parsed block count differs from the reference training data: {key}")
        if values[distance_column] is not None and not math.isclose(
            float(entry["numeric_feed_distance"]), values[distance_column], rel_tol=1e-8, abs_tol=1e-6
        ):
            raise ValueError(f"Numeric feed distance differs from the reference training data: {key}")
        if not reused:
            cache[key] = entry
            write_csv(cache_path, CACHE_FIELDS, (cache[k] for k in keys if k in cache))
            calculated += 1
        if index % 10 == 0 or index == len(keys):
            print(f"feed_time={index}/{len(keys)} calculated={calculated}", flush=True)

    write_csv(cache_path, CACHE_FIELDS, (cache[key] for key in keys))
    return [float(cache[key][TIME_FEATURE]) if cache[key][TIME_FEATURE] != "" else None for key in keys]


def predict_variants(config, features, matrix, targets, metadata, reference, feed_times):
    """Compare input sets using identical split, preprocessor, and ExtraTrees settings."""
    base_columns = list(range(len(features)))
    reduced = [i for i, feature in enumerate(features) if feature not in DROP]
    time_column = len(features)
    variants = {
        "baseline": base_columns,
        "reduced": reduced,
        "feed_time": [*base_columns, time_column],
        "reduced_feed_time": [*reduced, time_column],
    }
    feature_names = [*features, TIME_FEATURE]
    extended = [[*row, value] for row, value in zip(matrix, feed_times)]
    cv_labels = []
    predictions = []
    metrics = []
    splits = make_validation_folds(metadata, config["folds"], config["seed"], config["cv_mode"])
    for fold, validation in enumerate(splits, 1):
        for index in validation:
            key = program_key(metadata[index])
            row = reference[key]
            if int(row["fold"]) != fold or float(row["actual_minutes"]) != targets[index]:
                raise ValueError(f"Original split or target differs for {key}")
            cv_labels.append((fold, index))

    for variant, columns in variants.items():
        inputs = [[row[i] for i in columns] for row in extended]
        actual = []
        predicted = []
        for fold, validation in enumerate(splits, 1):
            training = sorted(set(range(len(targets))) - set(validation))
            train_x = [inputs[i] for i in training]
            preprocessor = fit_preprocessor(train_x)
            model = ExtraTreesRegressor(
                n_estimators=config["extra_trees_estimators"],
                min_samples_leaf=config["extra_trees_min_samples_leaf"],
                max_features=1.0,
                random_state=config["seed"],
                n_jobs=1,
            ).fit(transform_matrix(train_x, preprocessor), [targets[i] for i in training])
            estimates = model.predict(transform_matrix([inputs[i] for i in validation], preprocessor))
            for index, estimate in zip(validation, estimates):
                row = metadata[index]
                target = targets[index]
                error = float(estimate) - target
                if variant == "baseline" and not math.isclose(
                    float(estimate), float(reference[program_key(row)]["extra_trees_minutes"]),
                    rel_tol=1e-10, abs_tol=1e-8,
                ):
                    raise ValueError(f"Baseline prediction did not reproduce for {program_key(row)}")
                actual.append(target)
                predicted.append(float(estimate))
                predictions.append({
                    "variant": variant, "work_order": row["work_order"], "program_id": row["program_id"],
                    "fold": fold, "actual_minutes": target, "predicted_minutes": float(estimate),
                    "error_minutes": error, "absolute_error_minutes": abs(error),
                })
        if len(predicted) != len(cv_labels):
            raise ValueError(f"Incomplete validation predictions: {variant}")
        scores = regression_metrics(actual, predicted)
        metrics.append({
            "variant": variant, "rows": len(actual), "features": len(columns), "folds": len(splits),
            "mae_minutes": scores.pop("mae"), "rmse_minutes": scores.pop("rmse"), **scores,
        })
        print(f"{variant}: WAPE={scores['wape_percent']:.4f}%", flush=True)

    return metrics, predictions, {variant: [feature_names[i] for i in cols] for variant, cols in variants.items()}


def main():
    """Build or reuse feed-time values, then save the four-variant comparison."""
    config_path = REFERENCE / "config.json"
    config = json.loads(config_path.read_text(encoding="utf-8-sig"))
    if config["include_process"] or config["missing_feature_policy"] != "median":
        raise ValueError("Expected the reference with no process feature and median imputation")
    datasets = [WORK_ROOT / p for p in config["datasets"]]
    fields, rows = load_training_datasets(datasets, config["target_column"])
    features, matrix, targets, metadata = build_feature_matrix(rows, fields, config["target_column"], False)
    reference_rows = read_csv(REFERENCE / "cv_predictions.csv")
    reference = {program_key(row): row for row in reference_rows}
    if (
        features != config["features"]
        or len(metadata) != config["rows"]
        or len(reference) != len(reference_rows)
        or set(reference) != {program_key(row) for row in metadata}
    ):
        raise ValueError("Inputs differ from the saved reference run")

    OUTPUT.mkdir(parents=True, exist_ok=True)
    feed_times = load_feed_times(metadata, features, matrix)
    if not any(value is not None for value in feed_times):
        raise ValueError("No program has a usable feed-time value")
    metrics, predictions, variants = predict_variants(config, features, matrix, targets, metadata, reference, feed_times)
    write_csv(OUTPUT / "metrics.csv", list(metrics[0]), metrics)
    write_csv(OUTPUT / "cv_predictions.csv", list(predictions[0]), predictions)
    (OUTPUT / "config.json").write_text(json.dumps({
        "reference_config": str(config_path), "datasets": [str(p) for p in datasets],
        "target_column": config["target_column"], "rows": len(targets), "cv_mode": config["cv_mode"],
        "folds": config["folds"], "seed": config["seed"], "model": "extra_trees",
        "n_estimators": config["extra_trees_estimators"], "min_samples_leaf": config["extra_trees_min_samples_leaf"],
        "missing_feature_policy": config["missing_feature_policy"],
        "feed_time_missing_programs": feed_times.count(None), "variants": variants,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"output={OUTPUT}")


if __name__ == "__main__":
    main()
