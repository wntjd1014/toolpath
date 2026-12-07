"""Load the reviewed Model 2 cohort, its saved folds, and shared scoring helpers."""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

from common.paths import ANALYSIS_DIR_NAME, WORK_ROOT, get_model_paths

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
LINEAR_RUN_FOLDER = "linear_residual_262"


def models_root_for(work_root):
    """Return the v06 experiment folder containing the training references."""
    return Path(work_root) / ANALYSIS_DIR_NAME / "target_tests" / "v06" / "model2" / "models"


def linear_run_root_for(work_root: Path) -> Path:
    """Return the main Model 2 folder for numbered linear-residual runs."""
    return get_model_paths(work_root / ANALYSIS_DIR_NAME, "model2").models_root / LINEAR_RUN_FOLDER


MODELS_ROOT = models_root_for(WORK_ROOT)
FEED_TIME_REFERENCE = MODELS_ROOT / "feed_time_262"
BLEND_FOLD_SOURCE = MODELS_ROOT / "blend_262" / "cv_predictions.csv"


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
    raw = row[TIME_FEATURE].strip()
    if not raw and row["timed_block_count"] == "0":
        return 0.0
    return float(raw)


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
