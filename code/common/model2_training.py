"""Prepare Model 2 inputs and share scoring helpers with archived experiments."""

from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from common.paths import ANALYSIS_DIR_NAME, MODEL2_DATASET_PREFIX, WORK_ROOT, get_model_paths, require_training_datasets
from common.program_ids import normalize_program_id

MODEL1_CODE = Path(__file__).resolve().parents[1] / "05_model" / "model1"
if str(MODEL1_CODE) not in sys.path:
    sys.path.insert(0, str(MODEL1_CODE))

from train_model1 import (  # noqa: E402
    build_feature_matrix,
    load_training_datasets,
    make_validation_folds,
    regression_metrics,
)

TIME_FEATURE = "program_feed_time_minutes"
REFERENCE_VARIANT = "reduced_feed_time"
VALIDATION_MODES = ("kfold", "group-kfold")
RAPID_DISTANCE_SCALE_MM = 100_000.0
LINEAR_MODEL_NAME = "linear_residual_extra_trees"
PIPELINE_TARGET = "run_minutes_total"
PIPELINE_FOLDS = 5
PIPELINE_SEED = 42
PIPELINE_FEATURES = (
    "motion_block_count", "total_move_distance", "rapid_distance", "feed_distance",
    "distance_unresolved_count", "fmax_count", "numeric_feed_count", "feed_change_count",
    "a_axis_move_count", "c_axis_move_count", "a_axis_command_count", "c_axis_command_count",
    "a_axis_unresolved_count", "c_axis_unresolved_count", "workpiece_frame_count",
    "x_local_range_max", "y_local_range_max", "z_local_range_max",
    "feed_mean", "feed_min", "feed_max", "distance_known_ratio",
    "unique_numeric_feed_count", "feed_std", "fmax_ratio", "event_count", "tool_call_count",
    "cycle_count", "machining_cycle_definition_count", "machining_cycle_call_count",
    "cycle_203_call_count", "cycle_207_call_count", "cycle_depth_known_count", "cycle_depth_total",
    "cycle_feed_known_count", "cycle_feed_mean", "dwell_seconds", "plane_count", "m_code_count",
    "label_count", "call_label_count", "q_parameter_count", "spindle_mean", "spindle_min",
    "spindle_max", "spindle_std", "spindle_observation_count", "header_feed", "header_z_feed",
    "allowance", "parse_unknown_count", "feed_transition_ratio", "fmax_distance_ratio",
    "short_move_count", "short_move_ratio", "direction_change_count", "direction_change_ratio",
    "high_feed_distance_ratio", "distance_per_tool", "distance_per_command", "command_density",
    "spindle_feed_ratio", "spindle_feed_interaction",
)
FEED_CACHE_FIELDS = [
    "work_order", "program_id", TIME_FEATURE, "feed_time_coverage", "timed_block_count",
    "eligible_block_count", "motion_block_count", "numeric_feed_distance", "source_path",
    "source_size_bytes", "source_mtime_ns",
]


def models_root_for(work_root):
    """Return the v06 experiment folder containing the training references."""
    return Path(work_root) / ANALYSIS_DIR_NAME / "target_tests" / "v06" / "model2" / "models"


def linear_run_root_for(work_root: Path) -> Path:
    """Return the main Model 2 folder for numbered linear-residual runs."""
    return get_model_paths(work_root / ANALYSIS_DIR_NAME, "model2").root


def reviewed_model2_root(analysis_root: Path) -> Path:
    """Return the Model 2 inputs separated from the archived comparison datasets."""
    return get_model_paths(analysis_root, "model2").datasets_root


MODELS_ROOT = models_root_for(WORK_ROOT)
FEED_TIME_REFERENCE = MODELS_ROOT / "feed_time_262"


def read_csv(path):
    """Read a small CSV without coercing program IDs or renaming columns."""
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def write_csv(path, fields, rows):
    """Replace a result only after its complete CSV has been written."""
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def program_key(row):
    """작업번호와 프로그램 ID를 같은 형식으로 비교한다."""
    return row["work_order"].strip().upper(), row["program_id"].strip().replace("\\", "/").casefold()


def read_program_index(path, variant=None):
    """CSV를 작업번호와 프로그램 ID로 연결할 수 있도록 읽는다."""
    index = {}
    with path.open(encoding="utf-8-sig", newline="") as file:
        for row in csv.DictReader(file):
            if variant is not None and row["variant"] != variant:
                continue
            key = program_key(row)
            if key in index:
                raise ValueError(f"Duplicate program: {path}: {key}")
            index[key] = row
    return index


def cached_feed_time_minutes(row):
    """Use zero as the numeric-feed component when no blocks could be timed."""
    raw = str(row[TIME_FEATURE]).strip()
    if not raw and int(row["timed_block_count"]) == 0:
        return 0.0
    return float(raw)


def parsed_block_sources(analysis_root: Path, work_orders):
    """Index the current parsed movement CSVs by work order and NC path."""
    sources = {}
    for work_order in sorted(work_orders):
        parsed = analysis_root / work_order / "nc data"
        for path in parsed.rglob("*_nc_blocks.csv"):
            program = path.name.removesuffix("_nc_blocks.csv")
            if path.parent.name.casefold() != Path(program).stem.casefold():
                continue
            program_id = (path.parent.parent.relative_to(parsed) / program).as_posix()
            key = work_order.upper(), normalize_program_id(program_id)
            if key in sources:
                raise ValueError(f"Duplicate parsed program: {key}")
            sources[key] = path
    return sources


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


def load_pipeline_feed_times(analysis_root, cache_path, keys, block_counts, feed_distances):
    """Reuse current NC calculations and confirm their block counts and distances."""
    sources = parsed_block_sources(analysis_root, {job for job, _ in keys})
    missing = set(keys) - sources.keys()
    if missing:
        raise FileNotFoundError(f"Missing parsed NC blocks: {sorted(missing)}")
    cache = read_program_index(cache_path) if cache_path.is_file() else {}
    feed_times = []
    updated = 0
    for index, (key, block_count, feed_distance) in enumerate(zip(keys, block_counts, feed_distances, strict=True), 1):
        source = sources[key]
        info = source.stat()
        stamp = {"source_path": str(source), "source_size_bytes": info.st_size, "source_mtime_ns": info.st_mtime_ns}
        entry = cache.get(key)
        if entry is None or any(str(entry.get(field)) != str(value) for field, value in stamp.items()):
            entry = {"work_order": key[0], "program_id": key[1], **aggregate_feed_time(source), **stamp}
            current = source.stat()
            if (current.st_size, current.st_mtime_ns) != (info.st_size, info.st_mtime_ns):
                raise RuntimeError(f"Parsed file changed during feed-time calculation: {source}")
            cache[key] = entry
            updated += 1
        if int(entry["motion_block_count"]) != block_count or (
            feed_distance is not None
            and not math.isclose(float(entry["numeric_feed_distance"]), feed_distance, rel_tol=1e-8, abs_tol=1e-6)
        ):
            raise ValueError(f"Parsed blocks disagree with training features: {key}")
        minutes = cached_feed_time_minutes(entry)
        if not math.isfinite(minutes) or minutes < 0:
            raise ValueError(f"Invalid feed time: {key}")
        feed_times.append(minutes)
        if index % 10 == 0 or index == len(keys):
            print(f"feed_time={index}/{len(keys)} calculated={updated}", flush=True)
    if updated:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        write_csv(cache_path, FEED_CACHE_FIELDS, (cache[key] for key in sorted(cache)))
    return np.asarray(feed_times)


def load_pipeline_inputs(datasets, analysis_root):
    """Build current Model 2 inputs and both row- and work-order-based folds."""
    analysis_root = Path(analysis_root).resolve()
    datasets = require_training_datasets(
        datasets if datasets is not None else sorted(reviewed_model2_root(analysis_root).glob(f"{MODEL2_DATASET_PREFIX}*.csv"))
    )
    fields, rows = load_training_datasets(datasets, PIPELINE_TARGET)
    cache_path = reviewed_model2_root(analysis_root) / "feed_time_features.csv"
    return prepare_training_inputs(fields, rows, analysis_root, datasets, cache_path)


def prepare_training_inputs(fields, rows, analysis_root, datasets, cache_path, *, feed_minutes=None):
    """Validate program rows and build the shared matrices and validation folds."""
    source_features, source_matrix, targets, metadata = build_feature_matrix(rows, fields, PIPELINE_TARGET, True)
    actual = np.asarray(targets, dtype=float)
    if len(actual) != len(rows) or len(actual) < 2 or not np.all(np.isfinite(actual) & (actual > 0)):
        raise ValueError("Model 2 requires at least two rows and positive finite targets for every row")
    columns = {name: i for i, name in enumerate(source_features)}
    missing = set(PIPELINE_FEATURES) - columns.keys()
    if missing:
        raise ValueError(f"Missing Model 2 features: {sorted(missing)}")
    keys = [(row["work_order"].strip().upper(), normalize_program_id(row["program_id"])) for row in metadata]
    if len(keys) != len(set(keys)) or any(not job or not program_id for job, program_id in keys):
        raise ValueError("Model 2 requires unique work_order/program_id pairs")
    size_features = ("motion_block_count", "total_move_distance", "rapid_distance")
    size = np.asarray([[row[columns[name]] for name in size_features] for row in source_matrix], dtype=float)
    if not np.all(np.isfinite(size) & (size >= 0)):
        raise ValueError("Model 2 requires finite, nonnegative block counts, move distances and rapid distances")
    if feed_minutes is None:
        feed = load_pipeline_feed_times(
            analysis_root, cache_path, keys, size[:, 0], [row[columns["feed_distance"]] for row in source_matrix],
        )
    else:
        feed = np.asarray(feed_minutes, dtype=float)
        if feed.shape != actual.shape or not np.all(np.isfinite(feed) & (feed >= 0)):
            raise ValueError("Expected one finite, nonnegative feed time per training row")
    process_features = [name for name in source_features if name.startswith("process_folder=")]
    matrices = {}
    for mode, extra in (("without_process", []), ("with_process", process_features)):
        names = [*PIPELINE_FEATURES, *extra]
        indices = [columns[name] for name in names]
        matrices[mode] = (
            [*names, TIME_FEATURE],
            [[row[i] for i in indices] + [float(minutes)] for row, minutes in zip(source_matrix, feed)],
        )
    splits = {"kfold": make_validation_folds(metadata, PIPELINE_FOLDS, PIPELINE_SEED, "kfold")}
    work_orders = {job for job, _ in keys}
    if len(work_orders) > 1:
        grouped_metadata = [{**row, "work_order": job} for row, (job, _) in zip(metadata, keys, strict=True)]
        splits["group-kfold"] = make_validation_folds(grouped_metadata, PIPELINE_FOLDS, PIPELINE_SEED, "group-kfold")
    else:
        print("GroupKFold 생략: 작업번호가 2개 이상 필요합니다.", flush=True)
    config = {
        "datasets": [str(path) for path in datasets], "analysis_root": str(analysis_root),
        "feed_time_cache": str(cache_path) if cache_path is not None else None,
        "target_column": PIPELINE_TARGET, "rows": len(actual),
        "cv_mode": "kfold", "folds": len(splits["kfold"]), "seed": PIPELINE_SEED,
        "validation_folds": {mode: len(folds) for mode, folds in splits.items()},
        "n_estimators": 300, "min_samples_leaf": 2, "missing_feature_policy": "median",
    }
    return config, metadata, actual, feed, size[:, 2], splits, matrices


def score_row(name, actual, predicted, n_features, n_folds):
    """프로그램 단위 교차검증 지표를 분과 백분율로 정리한다."""
    scores = regression_metrics(actual.tolist(), predicted.tolist())
    return {
        "model": name, "rows": len(actual), "features": n_features, "folds": n_folds,
        "mae_minutes": scores.pop("mae"), "rmse_minutes": scores.pop("rmse"), **scores,
    }


def load_inputs(reference_dir=FEED_TIME_REFERENCE):
    """공정 인코딩을 포함한 원본 입력과 저장된 예상 이송시간을 연결한다."""
    config = json.loads((reference_dir / "config.json").read_text(encoding="utf-8-sig"))
    if config["missing_feature_policy"] != "median":
        raise ValueError("Expected median imputation in the reference experiment")
    target = config["target_column"]
    fields, rows = load_training_datasets([Path(path) for path in config["datasets"]], target)
    source_features, source_matrix, targets, metadata = build_feature_matrix(rows, fields, target, True)
    numeric_features = config["variants"][REFERENCE_VARIANT]
    if numeric_features[-1] != TIME_FEATURE or TIME_FEATURE in numeric_features[:-1]:
        raise ValueError("Unexpected feed-time column position in the reference input list")
    process_features = [name for name in source_features if name.startswith("process_folder=")]
    if not process_features:
        raise ValueError("No one-hot process columns found")
    keys = [program_key(row) for row in metadata]
    cache = read_program_index(reference_dir / "feed_time_features.csv")
    reference = read_program_index(reference_dir / "cv_predictions.csv", REFERENCE_VARIANT)
    if len(keys) != config["rows"] or len(keys) != len(set(keys)) or set(keys) != set(cache) or set(keys) != set(reference):
        raise ValueError("Programs differ between the training data, feed-time cache, and reference predictions")

    actual = np.asarray(targets, dtype=float)
    feed_time = np.asarray([cached_feed_time_minutes(cache[key]) for key in keys])
    rapid_column = source_features.index("rapid_distance")
    rapid_distance = np.asarray([row[rapid_column] for row in source_matrix], dtype=float)
    if not np.all(np.isfinite(feed_time) & (feed_time >= 0) & np.isfinite(rapid_distance) & (rapid_distance >= 0)):
        raise ValueError("Expected finite, nonnegative feed time and rapid distance")

    splits = {
        mode: make_validation_folds(metadata, config["folds"], config["seed"], mode)
        for mode in VALIDATION_MODES
    }
    for fold, validation in enumerate(splits["kfold"], 1):
        for i in validation:
            saved = reference[keys[i]]
            if actual[i] != float(saved["actual_minutes"]) or fold != int(saved["fold"]):
                raise ValueError(f"Saved target or fold differs for {keys[i]}")

    matrices = {}
    for process_mode, extra in (("without_process", []), ("with_process", process_features)):
        names = [*numeric_features[:-1], *extra]
        columns = [source_features.index(name) for name in names]
        matrix = [[row[i] for i in columns] + [float(value)] for row, value in zip(source_matrix, feed_time)]
        matrices[process_mode] = ([*names, TIME_FEATURE], matrix)
    return config, metadata, actual, feed_time, rapid_distance, splits, matrices


def baseline_folds(saved, metadata, config, actual):
    """Use persisted baseline folds and assert alignment of program IDs and targets."""
    keys = [program_key(row) for row in metadata]
    splits = {}
    for mode in VALIDATION_MODES:
        rows = [row for row in saved if row["validation"] == mode]
        count = max(int(row["fold"]) for row in rows)
        assert {row["process_mode"] for row in rows} == {"with_process", "without_process"}
        per_process = {}
        for process in ("without_process", "with_process"):
            process_rows = [row for row in rows if row["process_mode"] == process]
            index = {program_key(row): row for row in process_rows}
            if len(index) != len(process_rows) or set(index) != set(keys):
                raise ValueError(f"Missing or duplicate validation programs for {process}/{mode}")
            folds = [[] for _ in range(count)]
            for i, key in enumerate(keys):
                row = index[key]
                assert float(row["actual_minutes"]) == actual[i]
                folds[int(row["fold"]) - 1].append(i)
            per_process[process] = folds
        assert per_process["without_process"] == per_process["with_process"]
        expected = make_validation_folds(metadata, config["folds"], config["seed"], mode)
        assert [set(fold) for fold in expected] == [set(fold) for fold in per_process["without_process"]]
        splits[mode] = per_process["without_process"]
    return splits
