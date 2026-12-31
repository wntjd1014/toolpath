"""Train the machining-time model from raw NC and a program-level feature cache."""

import argparse
import hashlib
import math
import os
import sys
import time
from tempfile import NamedTemporaryFile
from pathlib import Path

CODE_ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(CODE_ROOT / path) for path in ("", "03_build", "05_model", "05_model/model2")]

from build_model2_training_dataset import read_reviewed_targets
from common import model2_training as training
from common.paths import ANALYSIS_DIR_NAME, WORK_ROOT, get_dataset_paths, get_reviewed_target_path
from common.program_ids import index_nc_files, normalize_program_id
from predict_nc_times import summarize_program
from train_model import train_and_save
from train_model1 import make_folds, to_float


FEATURE_FIELDS = (*training.PIPELINE_FEATURES, training.TIME_FEATURE)
CACHE_FIELDS = ("work_order", "program_id", "source_hash", *FEATURE_FIELDS)
CACHE_VERSION = b"nc-program-features-v1\0"


def training_paths(work_root, analysis_root=None, cache_path=None):
    """Resolve the same training data locations for the command line and web."""
    root = Path(work_root).expanduser().resolve()
    analysis = Path(analysis_root or os.environ.get("TOOLPATH_ANALYSIS_ROOT") or root / ANALYSIS_DIR_NAME).expanduser()
    analysis = (root / analysis).resolve()
    cache = Path(cache_path or os.environ.get("TOOLPATH_FEATURE_CACHE") or analysis / "cache" / "nc_program_features.csv").expanduser()
    return analysis, (root / cache).resolve()


def source_hash(path):
    """Fingerprint the NC contents and the feature calculation version."""
    digest = hashlib.sha256(CACHE_VERSION)
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def reference_rows(path):
    """Recover the exact training-row order from the saved ordinary K-fold results."""
    folds = {}
    for row in training.read_csv(path):
        if (row["process_mode"], row["validation"]) == ("with_process", "kfold"):
            key = row["work_order"].strip().upper(), normalize_program_id(row["program_id"])
            minutes = float(row["actual_minutes"])
            feed = float(row[training.TIME_FEATURE])
            if not all(key) or not math.isfinite(minutes) or minutes <= 0 or not math.isfinite(feed) or feed < 0:
                raise ValueError(f"Invalid reference target: {key}")
            folds.setdefault(int(row["fold"]), []).append((key, minutes, feed))
    count = sum(map(len, folds.values()))
    positions = make_folds(count, training.PIPELINE_FOLDS, training.PIPELINE_SEED) if count else []
    if not positions or set(folds) != set(range(1, len(positions) + 1)):
        raise ValueError(f"Invalid reference K-fold results: {path}")
    ordered = [None] * count
    for fold, indices in enumerate(positions, 1):
        for index, entry in zip(indices, folds[fold], strict=True):
            ordered[index] = entry
    if len({key for key, _, _ in ordered}) != count:
        raise ValueError(f"Duplicate programs in reference K-fold results: {path}")
    return ordered


def prepare_reference_run(analysis_root, work_orders, reference, datasets):
    """Train with the original feature rows and feed times recorded by the reference run."""
    fields, rows = training.load_training_datasets(datasets, training.PIPELINE_TARGET)
    entries = reference_rows(reference)
    if {key[0] for key, _, _ in entries} != set(work_orders):
        raise ValueError("Work orders differ from the reference run")
    for row, (key, minutes, _) in zip(rows, entries, strict=True):
        actual_key = row["_work_order"].strip().upper(), normalize_program_id(row["program_id"])
        if key != actual_key or to_float(row.get(training.PIPELINE_TARGET)) != minutes:
            raise ValueError(f"Saved training row differs from the reference: {key}")
    prepared = training.prepare_training_inputs(
        fields, rows, analysis_root, datasets, None, feed_minutes=[feed for _, _, feed in entries],
    )
    prepared[0]["reference_run"] = str(reference)
    return prepared


def program_features(path, key, cache, *, timings=None):
    """Reuse valid cached features or calculate them directly from the NC."""
    started = time.perf_counter()
    fingerprint = source_hash(path)
    if timings is not None:
        timings["hash_before_seconds"] = time.perf_counter() - started
    row = cache.get(key)
    if row is not None and row["source_hash"] == fingerprint:
        return row, False
    process = "/".join(key[1].split("/")[:-1])
    started = time.perf_counter()
    features = summarize_program(path, process, timings=timings)
    if timings is not None:
        timings["parse_features_seconds"] = time.perf_counter() - started
    started = time.perf_counter()
    verified_hash = source_hash(path)
    if timings is not None:
        timings["hash_after_seconds"] = time.perf_counter() - started
    if verified_hash != fingerprint:
        raise ValueError(f"NC file changed during parsing: {path}")
    missing = set(FEATURE_FIELDS) - features.keys()
    if missing:
        raise ValueError(f"Missing NC features in {path}: {sorted(missing)}")
    row = dict(zip(CACHE_FIELDS, (*key, fingerprint, *(features[field] for field in FEATURE_FIELDS)), strict=True))
    return row, True


def validate_features(path, row):
    """Check required machining statistics before a cached program reaches training."""
    missing = set(FEATURE_FIELDS) - row.keys()
    if missing:
        raise ValueError(f"Missing cached features for {path}: {sorted(missing)}")
    for field in ("motion_block_count", "total_move_distance", "rapid_distance", training.TIME_FEATURE):
        number = to_float(row.get(field))
        if number is None or number < 0 or (field == "motion_block_count" and (number < 1 or not number.is_integer())):
            raise ValueError(f"Invalid {field} in NC features: {path}")


def save_cache(path, updates):
    """Merge refreshed rows under a short writer lock and publish a complete CSV."""
    path.parent.mkdir(parents=True, exist_ok=True)
    lock = path.with_name(path.name + ".lock")
    with lock.open("x"):
        pass
    try:
        merged = training.read_program_index(path) if path.exists() else {}
        merged.update(updates)
        with NamedTemporaryFile(dir=path.parent, delete=False) as handle:
            temporary = Path(handle.name)
        try:
            training.write_csv(temporary, CACHE_FIELDS, (merged[key] for key in sorted(merged)))
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)
    finally:
        lock.unlink()


def prepare_cached_run(work_root, analysis_root, work_orders, cache_path, *, confirmed_targets=None,
                       saved_baseline=None, baseline_keys=(), packaged_baseline=None):
    """Join confirmed runtimes and features in stable work order and program ID order."""
    target_paths = [get_reviewed_target_path(analysis_root, job) for job in work_orders] if confirmed_targets is None else []
    targets = confirmed_targets if confirmed_targets is not None else {
        (job, key): minutes for job, path in zip(work_orders, target_paths, strict=True)
        for key, minutes in read_reviewed_targets(path, job).items()
    }
    packaged = packaged_baseline or {}
    keys = sorted(targets)
    pending_keys = [key for key in keys if key not in packaged]
    roots, programs = {}, {}
    for job in sorted({key[0] for key in pending_keys}):
        nc_root = get_dataset_paths(job, work_root=work_root).nc_root
        if not nc_root.is_dir() and saved_baseline is None:
            raise FileNotFoundError(f"NC folder not found: {nc_root}")
        roots[job] = nc_root
        programs.update({(job, key): path for key, path in index_nc_files(nc_root).items()})
    duplicates = [key for key in pending_keys if key in programs and programs[key] is None]
    if duplicates:
        raise ValueError(f"중복된 원본 NC 프로그램: {duplicates}")
    cache = training.read_program_index(cache_path) if cache_path.exists() else {}
    fallback = dict(saved_baseline or {})
    for key in baseline_keys:
        cached = cache.get(key)
        if key not in packaged and key not in programs and key not in fallback and cached:
            validate_features(key[1], cached)
            folder, _, name = key[1].rpartition("/")
            fallback[key] = ({
                **{field:cached[field] for field in training.PIPELINE_FEATURES},
                "work_order":key[0], "_work_order":key[0], "program_id":key[1],
                "process_folder":folder, "program_file":name, training.PIPELINE_TARGET:targets[key],
            }, float(cached[training.TIME_FEATURE]))
    missing = [key for key in pending_keys if key not in programs and key not in fallback]
    if missing:
        raise ValueError(f"원본 NC 또는 기존 학습 특성 누락 {len(missing)}건. 원본: "
                         f"{work_root / 'data'}/<작업번호>/nc data. 캐시: {cache_path}. 예: {missing[:10]}")

    updates, rows, feed = {}, [], []
    for index, key in enumerate(keys, 1):
        job, _ = key
        if key in packaged or key not in programs:
            row, feed_minutes = packaged[key] if key in packaged else fallback[key]
            rows.append({**row, training.PIPELINE_TARGET: targets[key]})
            feed.append(feed_minutes)
            continue
        path = programs[key]
        relative = path.relative_to(roots[job])
        features, refreshed = program_features(path, key, cache)
        validate_features(path, features)
        if refreshed:
            updates[key] = features
        rows.append({
            "work_order": job, "_work_order": job, "program_id": relative.as_posix(),
            "program_file": relative.name, "process_folder": "/".join(relative.parts[:-1]),
            training.PIPELINE_TARGET: targets[key],
            **{field: features[field] for field in training.PIPELINE_FEATURES},
        })
        feed.append(float(features[training.TIME_FEATURE]))
        if index % 10 == 0 or index == len(keys):
            print(f"NC features={index}/{len(keys)} parsed={len(updates)}", flush=True)
    if updates:
        save_cache(cache_path, updates)
    return training.prepare_training_inputs(
        list(rows[0]) if rows else [], rows, analysis_root, target_paths, cache_path, feed_minutes=feed,
    )


def main():
    """Build a numbered or explicitly named model run using the NC feature cache."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-root", type=Path, default=WORK_ROOT)
    parser.add_argument("--analysis-root", type=Path)
    parser.add_argument("--work-orders", nargs="+", required=True)
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--reference-cv", type=Path, help="Existing cv_predictions.csv for run reproduction")
    parser.add_argument("--reference-datasets", type=Path, nargs="+", help="Original training CSVs in run order")
    parser.add_argument("--output", type=Path, help="New model run directory. Defaults to analysis/model2/run_N.")
    args = parser.parse_args()
    work_orders = [job.strip().upper() for job in args.work_orders]
    if len(set(work_orders)) != len(work_orders) or any(
        not job.isascii() or not job.replace("_", "").replace("-", "").isalnum()
        for job in work_orders
    ):
        parser.error("--work-orders must contain unique work order names")
    work_root = args.work_root.resolve()
    analysis_root, cache_path = training_paths(
        work_root, args.analysis_root.resolve() if args.analysis_root else None, args.cache.resolve() if args.cache else None,
    )
    output = args.output.resolve() if args.output else None
    reference = args.reference_cv.resolve() if args.reference_cv else None
    if bool(reference) != bool(args.reference_datasets):
        parser.error("--reference-cv and --reference-datasets must be supplied together")
    if output is not None and output.exists():
        parser.error(f"--output already exists: {output}")
    if cache_path.suffix.casefold() != ".csv":
        parser.error("--cache must be a CSV path")
    if cache_path == reference or cache_path in {get_reviewed_target_path(analysis_root, job) for job in work_orders}:
        parser.error("--cache must be different from the reference and target CSVs")
    try:
        if reference:
            inputs = prepare_reference_run(analysis_root, work_orders, reference, args.reference_datasets)
        else:
            inputs = prepare_cached_run(work_root, analysis_root, work_orders, cache_path)
        train_and_save(output, *inputs)
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
