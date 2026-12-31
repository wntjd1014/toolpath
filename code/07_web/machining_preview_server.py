"""Serve the machining preview and predict run time for uploaded NC files."""

import argparse
import csv
import hashlib
import io
import json
import math
import msvcrt
import os
import pickle
import re
import shutil
import sys
import time
from functools import lru_cache
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock
from urllib.parse import parse_qs, quote, unquote
from uuid import uuid4

import numpy as np


HOST = "127.0.0.1"
PORT = 8002
WORK_ROOT = Path(os.environ.get(
    "TOOLPATH_WORK_ROOT", Path(__file__).resolve().parents[2]
)).expanduser().resolve()
HTML_PATH = Path(__file__).with_name("machining-time-preview.html")
MAX_UPLOAD_BYTES = 256 * 1024 * 1024
UPLOAD_LOCK = Lock()
TIMING_LOCK = Lock()
PREDICTION_NO_CACHE = False
INVALID_PATH_CHARS = re.compile(r'[\x00-\x1f:*?"<>|]')
WINDOWS_DEVICE_NAME = re.compile(r"(?:CON|PRN|AUX|NUL|CONIN\$|CONOUT\$|(?:COM|LPT)[1-9¹²³])", re.I)

for directory in ("code", "code/01_nc", "code/03_build", "code/05_model", "code/05_model/model2"):
    sys.path.insert(0, str(WORK_ROOT / directory))

from build_program_features import build_program_features
from common.model2_training import TIME_FEATURE, aggregate_feed_time, cached_feed_time_minutes, read_program_index
from common.nc_block_rows import to_float
from common.program_ids import index_nc_files, normalize_program_id
from nc_parse_structured import parse_folder
from common.pipeline import prepare_cached_run, program_features, reference_rows, save_cache, training_paths, validate_features
from common import model2_training as training
from predict_nc_times import predict_program
from train_model1 import UNKNOWN_PROCESS, normalize_process_name
from train_model2_linear_residual import predict_model
from train_model import train_and_save
from actual_runtime import ACTUAL_FILES, TARGET_FIELDS, actual_paths, build_actual_target, find_actual_folders
from preview_jobs import (EXPIRY_SECONDS, JOBS, LOCK as JOB_LOCK, WORKER, append_prediction, create_job,
                          restore_prediction_job, save_prediction_job, snapshot)
from prediction_history import IDENTIFIER, history_folder, latest_results, read_history, save_prediction, saved_models

# A release keeps its code and model locally and shares the deployment root's operation data.
OPERATION_BASE = WORK_ROOT.parent.parent if WORK_ROOT.parent.name.casefold() == "releases" else WORK_ROOT
OPERATION_ROOT = Path(os.environ.get("TOOLPATH_OPERATION_ROOT") or OPERATION_BASE / "toolpath_operation").expanduser().resolve()
TRAINING_ANALYSIS_ROOT, FEATURE_CACHE_PATH = training_paths(
    OPERATION_ROOT, analysis_root=os.environ.get("TOOLPATH_ANALYSIS_ROOT") or OPERATION_ROOT
)
MODEL_REGISTRY_ROOT = Path(os.environ.get("TOOLPATH_WEB_MODEL_ROOT") or
                           TRAINING_ANALYSIS_ROOT / "web_models").expanduser().resolve()
DEFAULT_MODEL_FILE = WORK_ROOT / "default_model.txt"
DEFAULT_MODEL_VERSION = os.environ.get("TOOLPATH_DEFAULT_MODEL_VERSION")
if DEFAULT_MODEL_VERSION is None:
    DEFAULT_MODEL_VERSION = (
        DEFAULT_MODEL_FILE.read_text(encoding="utf-8-sig").strip()
        if DEFAULT_MODEL_FILE.is_file() else "run_5"
    )
if not re.fullmatch(IDENTIFIER, DEFAULT_MODEL_VERSION):
    raise ValueError("TOOLPATH_DEFAULT_MODEL_VERSION에 유효한 모델 버전을 지정하세요.")
MODEL_PATH = MODEL_REGISTRY_ROOT / "defaults" / DEFAULT_MODEL_VERSION / "linear_residual_extra_trees_with_process.pkl"
MODEL_FILES = {MODEL_PATH.name, MODEL_PATH.name.replace("_with_process", "_without_process"),
               "metrics.csv", "cv_predictions.csv", "model2_performance_metrics.json"}
REGISTERED_MODEL_TYPES = {
    "numpy": {"dtype", "ndarray"},
    "numpy._core.multiarray": {"scalar", "_reconstruct"},
    "numpy.core.multiarray": {"scalar", "_reconstruct"},
    "numpy._core.numeric": {"_frombuffer"},
    "numpy.core.numeric": {"_frombuffer"},
    "sklearn.preprocessing._data": {"StandardScaler"},
    "sklearn.linear_model._huber": {"HuberRegressor"},
    "sklearn.ensemble._forest": {"ExtraTreesRegressor"},
    "sklearn.tree._classes": {"ExtraTreeRegressor"},
    "sklearn.tree._tree": {"Tree"},
}


class RegisteredModelUnpickler(pickle.Unpickler):
    """Allow only NumPy and scikit-learn types used by registered Model 2 files."""

    def find_class(self, module, name):
        """Reject globals outside the supported model format."""
        if name not in REGISTERED_MODEL_TYPES.get(module, ()):
            raise ValueError(f"등록 모델에서 지원하지 않는 형식입니다. ({module}.{name})")
        return super().find_class(module, name)


def registered_model(folder):
    """Read and validate a submitted run's metadata and training inventory."""
    report = json.loads((folder / "model2_performance_metrics.json").read_text(encoding="utf-8-sig"))
    if not isinstance(report.get("metadata"), dict) or not isinstance(report.get("metrics"), dict):
        raise ValueError("모델 성능 JSON 형식이 올바르지 않습니다.")
    if "training" not in report or (folder / "config.json").is_file():
        config = json.loads((folder / "config.json").read_text(encoding="utf-8-sig"))
        if not isinstance(config, dict) or "features" not in config:
            raise ValueError("config.json에 학습 특성 정보가 없습니다.")
    if report["metadata"].get("target_column") != "run_minutes_total":
        raise ValueError("분 단위 가공시간을 예측하는 모델만 등록할 수 있습니다.")
    if not (folder / MODEL_PATH.name).is_file():
        raise ValueError("공정 포함 모델 파일이 없습니다.")
    with (folder / "metrics.csv").open(encoding="utf-8-sig", newline="") as source:
        metrics = [row for row in csv.DictReader(source)
                   if (row["process_mode"], row["validation"]) == ("with_process", "kfold")]
    if len(metrics) != 1:
        raise ValueError("공정 포함 모델의 일반 K-fold 지표가 하나 필요합니다.")
    with (folder / "cv_predictions.csv").open(encoding="utf-8-sig", newline="") as source:
        baseline = {}
        for row in csv.DictReader(source):
            if (row["process_mode"], row["validation"]) != ("with_process", "kfold"):
                continue
            key = row["work_order"].strip().upper(), normalize_program_id(row["program_id"])
            minutes = to_float(row["actual_minutes"])
            if not re.fullmatch(r"[A-Z0-9][A-Z0-9_-]{0,79}", key[0]) or not key[1] or key in baseline or minutes is None or minutes <= 0:
                raise ValueError("기준 모델의 학습 목록에 중복 또는 유효하지 않은 실측값이 있습니다.")
            baseline[key] = minutes
    score = metrics[0]
    if not baseline or len(baseline) != int(score["rows"]):
        raise ValueError("검증 지표와 학습 목록의 행 수가 일치하지 않습니다.")
    programs = {}
    for work, program in baseline:
        programs.setdefault(work, []).append(program)
    return {"id":folder.name, "rows":len(baseline), "programs":programs,
            "folds":int(score["folds"]), "mae":to_float(score["mae_minutes"]),
            "wape":to_float(score["wape_percent"])}, baseline


def register_uploaded_model(job, source):
    """Publish one complete model folder without loading its pickle files."""
    root = MODEL_REGISTRY_ROOT / "registered"
    root.mkdir(parents=True, exist_ok=True)
    destination = root / job["work_order"]
    if destination.exists():
        raise ValueError("같은 이름의 모델이 이미 등록돼 있습니다.")
    with TemporaryDirectory(prefix=".upload-", dir=root) as temporary:
        folder = Path(temporary) / destination.name
        folder.mkdir()
        for row in job["files"]:
            shutil.copyfile(source / row["path"], folder / row["path"])
        info, _ = registered_model(folder)
        folder.rename(destination)
    return info


def resolve_upload(files, work_hint=""):
    """Find the work order and unambiguous original program paths for an upload."""
    matches = []
    for job in (OPERATION_ROOT / "data").glob("*"):
        nc_root = job / "nc data"
        if work_hint and job.name.casefold() != work_hint.casefold():
            continue
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,79}", job.name) or not nc_root.is_dir():
            continue
        inventory = index_nc_files(nc_root)
        by_suffix = {}
        for key, source in inventory.items():
            if source is not None:
                parts = key.split("/")
                for offset in range(len(parts)):
                    suffix = "/".join(parts[offset:])
                    by_suffix.setdefault(suffix, []).append(source)
        resolved = []
        for path, size in files:
            exact = inventory.get(path)
            candidates = ([exact] if exact is not None else []) if path in inventory else by_suffix.get(path, [])
            matching = [source for source in candidates if source.stat().st_size == size]
            if not matching:
                break
            resolved.append(matching[0].relative_to(nc_root).as_posix() if len(matching) == 1 else "")
        else:
            matches.append((job.name, resolved))
            if len(matches) > 1:
                break
    return matches[0] if len(matches) == 1 else ("", [])


def infer_work_order(files):
    """Return the work number when a manifest identifies one job."""
    return resolve_upload(files)[0]


def nc_path(encoded_path):
    """Validate an encoded relative path and preserve its process folders."""
    parts = unquote(encoded_path, errors="strict").replace("\\", "/").split("/")
    if any(
        not part or part.endswith((".", " ")) or INVALID_PATH_CHARS.search(part)
        or WINDOWS_DEVICE_NAME.fullmatch(part.partition(".")[0].rstrip(" "))
        for part in parts
    ):
        raise ValueError("유효한 공정 상대 경로를 입력해 주세요.")
    path = Path(*parts)
    if path.suffix.casefold() != ".h":
        raise ValueError(".H 파일만 지원합니다.")
    return path


def server_nc_path(work, relative=""):
    """Resolve a path inside one configured original NC directory."""
    if not re.fullmatch(IDENTIFIER, work):
        raise ValueError("작업번호의 NC 원본 폴더를 확인하세요.")
    if relative and any(part in {"", ".", ".."} or INVALID_PATH_CHARS.search(part)
                        for part in relative.split("/")):
        raise ValueError("NC 원본 폴더 안의 경로만 선택할 수 있습니다.")
    data = (OPERATION_ROOT / "data").resolve()
    original = data / work / "nc data"
    root = original.resolve()
    if root != original or not root.is_dir():
        raise ValueError("작업번호의 NC 원본 폴더를 확인하세요.")
    path = (root / relative).resolve()
    if not path.is_relative_to(root):
        raise ValueError("NC 원본 폴더 안의 경로만 선택할 수 있습니다.")
    return root, path


def save_upload(stream, length, destination):
    """Copy exactly one declared file body to disk in bounded chunks."""
    with destination.open("wb") as file:
        while length:
            chunk = stream.read(min(length, 1024 * 1024))
            if not chunk:
                raise ValueError("파일 전송이 중간에 끊겼습니다.")
            file.write(chunk)
            length -= len(chunk)


def preprocess_upload(stream, length, path):
    """Save one upload temporarily, then compute the existing Model 2 inputs."""
    with TemporaryDirectory(prefix="machining-preview-") as temporary:
        root = Path(temporary)
        source_root, parsed_root = root / "input", root / "parsed"
        source = source_root / path
        source.parent.mkdir(parents=True)
        save_upload(stream, length, source)

        if parse_folder(source_root, parsed_root):
            raise ValueError("NC 파일을 파싱하지 못했습니다.")

        basic_csv = root / "features.csv"
        engineered_csv = root / "engineered.csv"
        build_program_features(parsed_root, basic_csv, engineered_output=engineered_csv)
        with basic_csv.open(encoding="utf-8-sig", newline="") as file:
            basic = next(csv.DictReader(file))
        if int(basic["motion_block_count"]) == 0:
            raise ValueError("NC 파일에서 해석 가능한 이동 블록을 찾지 못했습니다.")

        with engineered_csv.open(encoding="utf-8-sig", newline="") as file:
            engineered = next(csv.DictReader(file))
        blocks = parsed_root / path.parent / path.stem / f"{path.name}_nc_blocks.csv"
        feed_time = aggregate_feed_time(blocks)
        feed_time[TIME_FEATURE] = cached_feed_time_minutes(feed_time)
        return {"status": "preprocessed", "relative_path": path.as_posix(),
                "basic_features": basic, "engineered_features": engineered, "feed_time": feed_time}


@lru_cache(maxsize=4)
def load_model(path=None, digest=None):
    """Load a Model 2 artifact, restricting types for uploaded models."""
    with (path or MODEL_PATH).open("rb") as file:
        if digest is not None:
            if hashlib.file_digest(file, "sha256").hexdigest() != digest:
                raise ValueError("예측 모델이 변경되었습니다. 이전 모델을 복원하거나 새 예측을 시작하세요.")
            file.seek(0)
        if path is not None and path.is_relative_to((MODEL_REGISTRY_ROOT / "registered").resolve()):
            return RegisteredModelUnpickler(file).load()
        return pickle.load(file)


def prediction_model_path(model_id):
    """Resolve a registered or trained prediction model from its public ID."""
    if model_id == "":
        return MODEL_PATH
    match = re.fullmatch(rf"(registered|candidates)/({IDENTIFIER})", model_id) if isinstance(model_id, str) else None
    if not match:
        raise ValueError("운영·등록·추가 학습 모델 중에서 선택하세요.")
    root = (MODEL_REGISTRY_ROOT / match[1]).resolve()
    path = root / match[2] / MODEL_PATH.name
    if path.resolve() != path or not path.is_file():
        raise ValueError("선택한 예측 모델을 서버에서 찾지 못했습니다.")
    return path


def encode_process(fields, feature_names):
    """Encode the upload's process with the training normalization and categories."""
    columns = {
        name: name.removeprefix("process_folder=")
        for name in feature_names if name.startswith("process_folder=")
    }
    process = normalize_process_name(fields.get("process_folder"))
    if process not in columns.values():
        process = UNKNOWN_PROCESS
    return {name: "1" if label == process else "0" for name, label in columns.items()}


def model_kfold_metrics(model):
    """Read ordinary K-fold metrics for the loaded model's process mode."""
    mode = "with_process" if any(name.startswith("process_folder=") for name in model["features"]) else "without_process"
    try:
        with MODEL_PATH.with_name("metrics.csv").open(encoding="utf-8-sig", newline="") as source:
            rows = [row for row in csv.DictReader(source)
                    if row.get("process_mode") == mode and row.get("validation") == "kfold"
                    and row.get("model") == "linear_residual_extra_trees"
                    and row.get("rows") == str(model["rows"])
                    and row.get("features") == str(len(model["features"]))]
        return {f"kfold_{key}": to_float(rows[0].get(key))
                for key in ("wape_percent", "mae_minutes", "folds")} if len(rows) == 1 else {}
    except (OSError, UnicodeError, csv.Error):
        return {}


def predict_upload(stream, length, path):
    """Preserve feature details in the response to the legacy single-file endpoint."""
    model = load_model()
    result = preprocess_upload(stream, length, path)
    feed = result["feed_time"][TIME_FEATURE]
    fields = {**result["basic_features"], **result["engineered_features"], TIME_FEATURE: str(feed)}
    fields.update(encode_process(fields, model["features"]))
    matrix = [[to_float(fields[name]) for name in model["features"]]]
    rapid = to_float(fields["rapid_distance"])
    if rapid is None or rapid < 0:
        raise ValueError("급속 이동거리를 계산할 수 없습니다.")
    _, _, _, minutes = predict_model(model, matrix, np.array([feed]), np.array([rapid]))
    seconds = float(minutes[0]) * 60
    if not math.isfinite(seconds):
        raise ValueError("유효한 예측 시간을 계산하지 못했습니다.")
    return {**result, "status": "predicted", "predicted_seconds": seconds}


def predict_staged_program(source, relative_path, work_order, cache, model, *, progress=None, timings=None, no_cache=False):
    """Predict one staged NC program using the training pipeline's feature cache."""
    started = time.perf_counter()
    timings = timings if timings is not None else {}
    timings["cache_status"] = "disabled" if no_cache else "unknown"
    program_id = normalize_program_id(relative_path)
    key = work_order.strip().upper(), program_id
    features, refreshed = program_features(source, key, {} if no_cache else cache, timings=timings)
    if not no_cache:
        timings["cache_status"] = "miss" if refreshed else "hit"
    validate_features(relative_path, features)
    if progress:
        progress("가공시간 계산")
    row = {**features, "process_folder": program_id.rpartition("/")[0],
           TIME_FEATURE: float(features[TIME_FEATURE])}
    stage_started = time.perf_counter()
    _, minutes = predict_program(row, None, model)
    timings["model_predict_seconds"] = time.perf_counter() - stage_started
    if refreshed and not no_cache:
        stage_started = time.perf_counter()
        save_cache(FEATURE_CACHE_PATH, {key: features})
        timings["cache_save_seconds"] = time.perf_counter() - stage_started
        cache[key] = features
    timings["total_seconds"] = time.perf_counter() - started
    print(f"[prediction_timing] work_order={work_order!r} program={relative_path!r} "
          f"cache={timings['cache_status']} "
          + " ".join(f"{name}={seconds:.4f}" for name, seconds in timings.items() if name.endswith('_seconds')),
          flush=True)
    return minutes * 60


def save_prediction_timing(row):
    """Append one timing record while coordinating concurrent Windows processes."""
    path = OPERATION_ROOT / "logs" / "prediction_timing.csv"
    fields = ["recorded_at", "run_id", "work_order", "program_path", "file_size_bytes",
              "model_version", "cache_status", "hash_before_seconds", "nc_parse_io_seconds",
              "basic_features_seconds", "engineered_features_seconds", "parse_features_seconds",
              "hash_after_seconds", "model_predict_seconds", "cache_save_seconds", "total_seconds",
              "status", "error_message"]
    path.parent.mkdir(parents=True, exist_ok=True)
    with TIMING_LOCK, (path.parent / "prediction_timing.lock").open("a+b") as lock_file:
        lock_file.seek(0)
        msvcrt.locking(lock_file.fileno(), msvcrt.LK_LOCK, 1)
        try:
            write_header = not path.exists() or path.stat().st_size == 0
            with path.open("a", encoding="utf-8-sig", newline="") as output:
                writer = csv.DictWriter(output, fieldnames=fields, extrasaction="ignore")
                if write_header:
                    writer.writeheader()
                writer.writerow(row)
        finally:
            lock_file.seek(0)
            msvcrt.locking(lock_file.fileno(), msvcrt.LK_UNLCK, 1)


def saved_training_features(analysis, reference, baseline):
    """Restore missing baseline NC features from a complete, matching saved training cohort."""
    entries = reference_rows(reference)
    if baseline != {key: minutes for key, minutes, _ in entries}:
        return {}
    jobs = sorted({work for work, _ in baseline})
    project_datasets = training.reviewed_model2_root(WORK_ROOT / "analysis")
    operation_datasets = training.reviewed_model2_root(analysis)
    files = []
    for work in jobs:
        name = f"{training.MODEL2_DATASET_PREFIX}{work}.csv"
        local_path = operation_datasets / name
        files.append(local_path if local_path.is_file() else project_datasets / name)
    if not all(path.is_file() for path in files):
        return {}
    fields, rows = training.load_training_datasets(files, training.PIPELINE_TARGET)
    if not set(training.PIPELINE_FEATURES) <= set(fields):
        return {}
    lookup = {}
    for row in rows:
        key = row["_work_order"].strip().upper(), normalize_program_id(row["program_id"])
        if key in lookup:
            return {}
        lookup[key] = row
    if any(key not in lookup or to_float(lookup[key][training.PIPELINE_TARGET]) != minutes
           for key, minutes in baseline.items()):
        return {}
    return {key:(lookup[key], feed) for key, _, feed in entries}


def packaged_training_features(analysis, reference, baseline):
    """Read and validate existing training rows from the work-order package."""
    entries = reference_rows(reference)
    if baseline != {key:minutes for key, minutes, _ in entries}:
        raise ValueError("기준 모델의 학습 목록이 일치하지 않습니다.")
    snapshot_path = reference.with_name("training_data.csv")
    if snapshot_path.is_file():
        _, rows = training.load_training_datasets([snapshot_path], training.PIPELINE_TARGET)
        snapshot_rows = {}
        for row in rows:
            key = row["_work_order"].strip().upper(), normalize_program_id(row["program_id"])
            if key in snapshot_rows:
                raise ValueError(f"{snapshot_path}: 프로그램 ID가 중복됩니다. {key}")
            validate_features(snapshot_path, row)
            snapshot_rows[key] = row
        if snapshot_rows.keys() != baseline.keys():
            raise ValueError(f"{snapshot_path}: 기준 모델의 학습 목록과 일치하지 않습니다.")
        packaged = {}
        for key, minutes, feed in entries:
            row = snapshot_rows[key]
            if to_float(row[training.PIPELINE_TARGET]) != minutes or to_float(row[TIME_FEATURE]) != feed:
                raise ValueError(f"{snapshot_path}: 기준 모델의 실측 시간 또는 이송 시간이 다릅니다. {key}")
            packaged[key] = (row, feed)
        return packaged, [snapshot_path]
    result, sources = {}, []
    for work in sorted({key[0] for key in baseline}):
        path = analysis / "work_orders" / work / "training_data.csv"
        if not path.is_file():
            continue
        fields, rows = training.load_training_datasets([path], training.PIPELINE_TARGET)
        required = {"work_order", "program_id", "program_file", "process_folder",
                    training.PIPELINE_TARGET, TIME_FEATURE, *training.PIPELINE_FEATURES}
        missing = required - set(fields)
        if missing:
            raise ValueError(f"{path}: 필수 열 누락 {sorted(missing)}")
        exact, aliases = {}, {}
        for row in rows:
            program = normalize_program_id(row["program_id"])
            if row["work_order"].strip().upper() != work or not program or program in exact:
                raise ValueError(f"{path}: 작업번호가 다르거나 프로그램 ID가 중복됩니다. {program}")
            exact[program] = row
            aliases.setdefault(program.removeprefix("force/"), []).append(row)
        previous_count = len(result)
        for key, minutes, feed in entries:
            if key[0] != work:
                continue
            program = key[1]
            matches = [exact[program]] if program in exact else aliases.get(program.removeprefix("force/"), [])
            if not matches:
                continue
            if len(matches) != 1:
                raise ValueError(f"{path}: 기준 모델의 프로그램을 하나로 확인할 수 없습니다. {program}")
            row = matches[0]
            actual = to_float(row[training.PIPELINE_TARGET])
            cached_feed = to_float(row[TIME_FEATURE])
            if actual != minutes or cached_feed is None or not math.isclose(cached_feed, feed, rel_tol=1e-9, abs_tol=1e-8):
                continue
            folder, _, name = program.rpartition("/")
            row = {**row, "_work_order":work, "program_id":program, "program_file":name, "process_folder":folder}
            validate_features(path, row)
            result[key] = (row, cached_feed)
        if len(result) > previous_count:
            sources.append(path)
    return result, sources


TRAINING_FEATURE_FIELDS = ("work_order", "program_id", "program_file", "process_folder",
                           *training.PIPELINE_FEATURES, TIME_FEATURE)
TRAINING_DATA_FIELDS = (*TRAINING_FEATURE_FIELDS, training.PIPELINE_TARGET)


def trained_rows(metadata, actual, feed, matrix):
    """Capture the inputs and targets used by the completed training run."""
    fields, values = matrix
    feature_indices = {field: fields.index(field) for field in training.PIPELINE_FEATURES}
    return [
        {**row, "work_order":row["work_order"].strip().upper(),
         "program_id":normalize_program_id(row["program_id"]), TIME_FEATURE:float(feed_minutes),
         **{field:features[index] for field, index in feature_indices.items()},
         training.PIPELINE_TARGET:float(minutes)}
        for row, minutes, feed_minutes, features in zip(metadata, actual, feed, values, strict=True)
    ]


def stage_work_order_training_data(staged, folder, work, trained, applied):
    """Prepare three consistent work-order CSVs for publication."""
    data_fields = TRAINING_DATA_FIELDS
    rows = {}
    existing = folder / "training_data.csv"
    if existing.is_file():
        existing_fields, existing_rows = training.load_training_datasets([existing], training.PIPELINE_TARGET)
        missing = set(data_fields) - set(existing_fields)
        if missing:
            raise ValueError(f"{existing}: 필수 열 누락 {sorted(missing)}")
        data_fields = tuple(dict.fromkeys((*existing_fields, *data_fields)))
        for row in existing_rows:
            program = normalize_program_id(row["program_id"])
            if row["work_order"].strip().upper() != work or not program or program in rows:
                raise ValueError(f"{existing}: 작업번호가 다르거나 프로그램 ID가 중복됩니다. {program}")
            rows[program] = row

    trained = {row["program_id"]: row for row in trained if row["work_order"] == work}
    for program, row in trained.items():
        if existing.is_file() and (work, program) not in applied:
            continue
        alias = program.removeprefix("force/") if program.startswith("force/") else f"force/{program}"
        if program not in rows and alias not in trained and applied.get((work, program), {}).get("actual_program_id") == alias:
            rows[program] = rows.pop(alias, {})
        rows[program] = {**rows.get(program, {}), **row}

    files = {"nc_program_features.csv":TRAINING_FEATURE_FIELDS, "program_target.csv":TARGET_FIELDS,
             "training_data.csv":data_fields}
    staged.mkdir()
    for name, columns in files.items():
        training.write_csv(staged / name, columns,
                           ({field:rows[key].get(field, "") for field in columns} for key in sorted(rows)))
    return list(files)


def compare_validation(reference, metrics):
    """Align validation summaries by process and split, retaining cohort sizes."""
    with reference.with_name("metrics.csv").open(encoding="utf-8-sig", newline="") as source:
        baseline = {(row["process_mode"], row["validation"]):row for row in csv.DictReader(source)}
    comparisons = []
    for row in metrics:
        previous = baseline.get((row["process_mode"], row["validation"]))
        if previous is None:
            continue
        comparisons.append({"before":previous, "after":row})
    return comparisons


def saved_actual_path(work):
    """Resolve the durable comparison result for a work order."""
    folder = history_folder(TRAINING_ANALYSIS_ROOT, work).parent
    path = folder / "actual_comparison.json"
    if not path.resolve().is_relative_to(folder.resolve()):
        raise ValueError("실측 저장 경로가 올바르지 않습니다.")
    return path


def save_actual_result(result):
    """Publish all confirmed targets and review reasons together."""
    path = saved_actual_path(result["work_order"])
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".actual-", dir=path.parent) as temporary:
        staged = Path(temporary) / path.name
        staged.write_text(json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8")
        staged.replace(path)


def load_actual_result(work):
    """Read the comparison data without depending on a running job."""
    return json.loads(saved_actual_path(work).read_text(encoding="utf-8"))


TIME_INPUT_FIELDS = {
    "operator_estimates": ("program_id", "minutes", "updated_at"),
    "manual_actuals": ("program_id", "minutes", "reason", "input_source", "status", "selected_source", "updated_at"),
}


def time_input_path(work, kind):
    """Resolve a work order's time entry file."""
    root = saved_actual_path(work).parent
    path = root / f"{kind}.csv"
    if not path.resolve().is_relative_to(root.resolve()):
        raise ValueError("시간 입력 저장 경로가 올바르지 않습니다.")
    return path


def time_input_rows(work, kind):
    """Load the current time entries keyed by program ID."""
    path = time_input_path(work, kind)
    return {row["program_id"]: row for row in training.read_csv(path)} if path.is_file() else {}


def actual_with_manual_entries(work, result, entries):
    """Build the comparison and training targets from the selected actual times."""
    if not entries and result is None:
        return None
    if result is None:
        result = {"work_order": work.upper(), "targets": [], "reviews": [],
                  "nc_program_ids": [], "filename": f"program_target_{work.upper()}.csv"}
    result = dict(result)
    if entries and not isinstance(result.get("existing_training_ids"), list):
        try:
            reference = reference_rows(MODEL_PATH.with_name("cv_predictions.csv"))
            if len(reference) != load_model()["rows"]:
                raise ValueError("Model training keys do not match the loaded model")
            result["existing_training_ids"] = [key[1] for key, _, _ in reference if key[0] == work.upper()]
        except (OSError, ValueError, KeyError, csv.Error):
            result["existing_training_ids"] = None
    targets = {normalize_program_id(row["program_id"]): {**row, "actual_source": "log"} for row in result["targets"]}
    log_targets = list(targets.values())
    for program, entry in entries.items():
        if entry["status"] != "confirmed" or entry["selected_source"] != "manual":
            continue
        targets[program] = {"work_order": work.upper(), "program_id": program, "program_file": program.rsplit("/", 1)[-1],
                            "run_minutes_total": float(entry["minutes"]), "actual_source": "manual"}
    result.update(targets=list(targets.values()), log_targets=log_targets, manual_actuals=list(entries.values()))
    output = io.StringIO(newline="")
    writer = csv.DictWriter(output, fieldnames=(*TARGET_FIELDS, "actual_source"), extrasaction="ignore")
    writer.writeheader()
    writer.writerows(result["targets"])
    result["csv"] = output.getvalue()
    return result


def work_time_inputs(work):
    """Return saved estimates and the current effective actual comparison."""
    try:
        result = load_actual_result(work)
    except FileNotFoundError:
        result = None
    return {"operator_estimates": list(time_input_rows(work, "operator_estimates").values()),
            "actual": actual_with_manual_entries(work, result, time_input_rows(work, "manual_actuals"))}


def training_target_changes(work, ids, baseline, live_result):
    """Compare saved actuals with baseline targets and append requested new programs."""
    changes = {}
    for item_work in sorted({work, *(key[0] for key in baseline)}):
        try:
            result = load_actual_result(item_work)
        except FileNotFoundError:
            result = live_result if item_work == work else None
        entries = time_input_rows(item_work, "manual_actuals")
        confirmed = {normalize_program_id(row["program_id"]): (row["run_minutes_total"], "log")
                     for row in (result or {}).get("targets", [])}
        for program, entry in entries.items():
            if entry["status"] == "confirmed" and entry["selected_source"] == "manual":
                confirmed[program] = (entry["minutes"], "manual")
        aliases = {}
        for program in confirmed:
            aliases.setdefault(program.removeprefix("force/"), []).append(program)
        existing = {program: minutes for (job, program), minutes in baseline.items() if job == item_work}
        existing_aliases = {}
        for program in existing:
            existing_aliases.setdefault(program.removeprefix("force/"), []).append(program)
        pairs = []
        for program, before in existing.items():
            alias = program.removeprefix("force/")
            matches = aliases.get(alias, [])
            if program in confirmed:
                pairs.append((program, program, before))
            elif len(matches) == 1 and len(existing_aliases[alias]) == 1:
                pairs.append((program, matches[0], before))
        if item_work == work:
            for program in sorted(ids):
                alias = program.removeprefix("force/")
                if program in existing or (alias in existing_aliases and len(aliases.get(alias, ())) == 1):
                    continue
                if program not in confirmed:
                    raise ValueError(f"확정된 실측값이 없습니다. {program}")
                pairs.append((program, program, None))
        for program, actual_program, before in pairs:
            value, source = confirmed[actual_program]
            after = float(value)
            if not math.isfinite(after) or after <= 0:
                raise ValueError(f"확정 실측 시간이 올바르지 않습니다. {item_work}/{actual_program}")
            if before is not None and math.isclose(before, after, rel_tol=0, abs_tol=1e-8):
                continue
            entry = entries.get(actual_program, {})
            reason = entry.get("reason", "") if entry.get("status") == "confirmed" else ""
            changes[item_work, program] = {"work_order":item_work, "program_id":program, "actual_program_id":actual_program,
                                           "before_minutes":before, "after_minutes":after,
                                           "source":source, "reason":reason}
    return dict(sorted(changes.items()))


def training_history_folder(work):
    """Resolve the work order's persistent training history."""
    folder = history_folder(TRAINING_ANALYSIS_ROOT, work).parent
    path = folder / "training_runs"
    if not path.resolve().is_relative_to(folder.resolve()):
        raise ValueError("학습 이력 저장 경로가 올바르지 않습니다.")
    return path


def save_training_status(job):
    """Atomically publish the state needed to restore a training run."""
    folder = training_history_folder(job["work_order"])
    folder.mkdir(parents=True, exist_ok=True)
    fields = ("id", "work_order", "state", "created", "started", "finished", "error", "model_id", "candidate_version")
    record = {field: job.get(field) for field in fields}
    pending = folder / (job["id"] + ".json")
    version = record["candidate_version"]
    destination = folder / (version + ".json") if job["state"] == "done" and version else pending
    if destination != pending and destination.exists():
        existing = json.loads(destination.read_text(encoding="utf-8"))
        if existing["id"] != job["id"]:
            raise ValueError(f"같은 모델 버전의 학습 이력이 이미 있습니다: {destination.name}")
    with TemporaryDirectory(prefix=".run-", dir=folder) as temporary:
        path = Path(temporary) / destination.name
        path.write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        path.replace(destination)
    if destination != pending:
        pending.unlink(missing_ok=True)


def training_history_records(base, paths):
    """Read completed and legacy histories once per run ID."""
    records = {}
    for path in paths:
        if not re.fullmatch(r"[a-f0-9]{32}|model_jobs_\d+_programs_\d+_run_\d+", path.stem):
            continue
        if not path.resolve().is_relative_to(base):
            continue
        try:
            record = read_training_status(path)
        except FileNotFoundError:
            continue
        key = (record["work_order"], record["id"])
        if key not in records or path.stem == record.get("candidate_version"):
            records[key] = (path, record)
    return records


def read_training_status(path, *, include_result=False):
    """Restore a live, completed, or interrupted run from its saved ID."""
    if path.resolve() != path:
        raise ValueError("학습 이력 파일 경로가 올바르지 않습니다.")
    record = json.loads(path.read_text(encoding="utf-8"))
    with JOB_LOCK:
        job = JOBS.get(record["id"])
        if job and job["kind"] == "training" and job["work_order"] == record["work_order"]:
            record.update({key:job[key] for key in ("state", "started", "finished", "error")})
    version = record.get("candidate_version")
    needs_result = (include_result and record["state"] == "done") or (not job and record["state"] in {"queued", "running"})
    if needs_result and version and re.fullmatch(IDENTIFIER, version):
        folder = MODEL_REGISTRY_ROOT / "candidates" / version
        try:
            result = json.loads((folder / "training_result.json").read_text(encoding="utf-8"))
            if result.get("run_id") == record["id"] and result.get("work_order") == record["work_order"]:
                record["state"] = "done"
                if include_result:
                    record["result"] = result
                return record
        except FileNotFoundError:
            pass
    if record["state"] in {"queued", "running"} and not job:
        record.update(state="interrupted", error="서버 재시작으로 학습이 중단됐습니다. 다시 실행할 수 있습니다.")
    return record


def train_job(job, changes, baseline, reference):
    """Fit a separate candidate on the saved targets plus selected reviewed rows."""
    analysis = TRAINING_ANALYSIS_ROOT
    with JOB_LOCK:
        job.update(state="running", started=time.time(), current="특성 확인 및 모델 학습")
    try:
        applied = {(row["work_order"], row["program_id"]): row for row in changes}
        targets = {key: row["after_minutes"] for key, row in applied.items()}
        confirmed = {**baseline, **targets}
        jobs = sorted({work for work, _ in confirmed})
        packaged, sources = packaged_training_features(analysis, reference, baseline)
        fallback = saved_training_features(analysis, reference, baseline) if len(packaged) < len(baseline) else {}
        inputs = prepare_cached_run(OPERATION_ROOT, analysis, jobs, FEATURE_CACHE_PATH, confirmed_targets=confirmed,
                                    saved_baseline=fallback, baseline_keys=confirmed, packaged_baseline=packaged)
        inputs[0]["datasets"] = [str(path) for path in sources]
        inputs[0]["reference_run"] = str(reference)
        inputs[0]["additional_targets"] = [{"work_order": work, "program_id": pid, "run_minutes_total": minutes}
                                           for (work, pid), minutes in sorted(targets.items())]
        _, metadata, actual, feed, _, _, matrices = inputs
        work = job["work_order"].strip().upper()
        data_folder = history_folder(analysis, work).parent
        output = candidate_output(metadata)
        with JOB_LOCK:
            job["candidate_version"] = output.name
            save_training_status(job)
        output.parent.mkdir(parents=True, exist_ok=True)
        work_root = data_folder.parent
        work_root.mkdir(parents=True, exist_ok=True)
        with (TemporaryDirectory(prefix=".training-", dir=output.parent) as temporary,
              TemporaryDirectory(prefix=".training-data-", dir=work_root) as work_temporary):
            staged = Path(temporary) / output.name
            train_and_save(staged, *inputs)
            cohort = trained_rows(metadata, actual, feed, matrices["with_process"])
            if {(row["work_order"], row["program_id"]): row[training.PIPELINE_TARGET] for row in cohort} != confirmed:
                raise ValueError("저장할 학습 데이터의 실측 시간이 검토한 값과 일치하지 않습니다.")
            training.write_csv(staged / "training_data.csv", TRAINING_DATA_FIELDS,
                               ({field:row[field] for field in TRAINING_DATA_FIELDS} for row in cohort))
            training.write_csv(staged / "target_changes.csv", tuple(changes[0]), changes)
            metrics = training.read_csv(staged / "metrics.csv")
            comparison = compare_validation(reference, metrics)
            registered_model(staged)
            result = {"version":output.name, "output":str(output), "rows":len(metadata), "data_folder":str(data_folder),
                      "work_order":work, "run_id":job["id"], "metrics":metrics, "comparison":comparison}
            (staged / "training_result.json").write_text(
                json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
            )
            replacements = []
            for changed_work in sorted({key[0] for key in applied}):
                folder = history_folder(analysis, changed_work).parent
                work_stage = Path(work_temporary) / changed_work
                for name in stage_work_order_training_data(work_stage, folder, changed_work, cohort, applied):
                    destination = folder / name
                    backup = work_stage / (name + ".backup")
                    if destination.is_file():
                        shutil.copy2(destination, backup)
                    replacements.append((work_stage / name, destination, backup))
            published = []
            try:
                for source, destination, backup in replacements:
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    source.replace(destination)
                    published.append((destination, backup))
                staged.rename(output)
            except OSError:
                for destination, backup in reversed(published):
                    if backup.exists():
                        backup.replace(destination)
                    else:
                        destination.unlink(missing_ok=True)
                raise
        with JOB_LOCK:
            job.update(state="done", result=result, succeeded=1, processed=1)
    except Exception as exc:
        print(f"Training failed: {exc!r}", file=sys.stderr, flush=True)
        with JOB_LOCK:
            job.update(state="failed", error=str(exc) if isinstance(exc, ValueError) else "학습에 실패했습니다. 서버 로그를 확인하세요.")
    finally:
        with JOB_LOCK:
            job.update(current="", finished=time.time(), updated=time.time())
            temp, job["temp"] = job["temp"], None
            try:
                save_training_status(job)
            except (OSError, ValueError) as exc:
                print(f"Training history write failed: {exc!r}", file=sys.stderr, flush=True)
        if temp:
            temp.cleanup()


def candidate_output(metadata):
    """Name the next candidate run using the final training cohort."""
    root = MODEL_REGISTRY_ROOT / "candidates"
    versions = [path.name for path in root.glob("model_jobs_*_programs_*_run_*") if path.is_dir()]
    versions.extend(path.stem for path in TRAINING_ANALYSIS_ROOT.glob("work_orders/*/training_runs/model_jobs_*.json"))
    numbers = [
        int(match[1]) for version in versions
        if (match := re.fullmatch(r"model_jobs_\d+_programs_\d+_run_(\d+)", version))
    ]
    jobs = {row["work_order"].strip().upper() for row in metadata}
    return root / f"model_jobs_{len(jobs)}_programs_{len(metadata)}_run_{max(numbers, default=0)+1}"


def model_digest(path):
    """Identify the model bytes used at the start of a resumable run."""
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def read_prediction_job(folder):
    """Rebuild run progress from the manifest and complete history lines."""
    info = json.loads((folder / "job.json").read_text(encoding="utf-8"))
    history = history_folder(TRAINING_ANALYSIS_ROOT, info["work_order"], info["model_version"])
    records = read_history(history) if (history / "prediction_history.jsonl").is_file() else []
    return restore_prediction_job(folder, records)


def restore_prediction_jobs(staging_root):
    """Find unfinished runs for this server port without scheduling them."""
    for folder in staging_root.glob("*"):
        if not re.fullmatch(r"[a-f0-9]{32}", folder.name) or folder.resolve() != folder or not folder.is_dir():
            continue
        manifest = folder / "job.json"
        if not manifest.is_file():
            if time.time() - folder.stat().st_mtime > EXPIRY_SECONDS:
                shutil.rmtree(folder)
            continue
        try:
            job = read_prediction_job(folder)
            if job["state"] == "done" and (all(row["state"] == "included" for row in job["files"])
                                           or time.time() - job["updated"] > EXPIRY_SECONDS):
                job["temp"].cleanup()
            else:
                JOBS[job["id"]] = job
        except (OSError, ValueError, KeyError, TypeError, IndexError) as error:
            print(f"Could not restore prediction job {folder.name}: {error}", file=sys.stderr, flush=True)


def run_job(job, indices):
    """Process staged inputs serially and publish recoverable results."""
    with UPLOAD_LOCK:
        with JOB_LOCK:
            job.update(state="running", started=time.time(), error="")
        root = Path(job["temp"].name)
        try:
            if job["kind"] == "model":
                result = register_uploaded_model(job, root)
                with JOB_LOCK:
                    job.update(result=result, processed=1, succeeded=1)
            elif job["kind"] == "actual":
                def report(stage, processed, total):
                    """Publish the current step and measured counts for this job."""
                    with JOB_LOCK:
                        previous = job["progress"]
                        started = previous["started"] if previous and previous["stage"] == stage else time.time()
                        job["progress"] = {"stage":stage, "processed":processed, "total":total, "started":started}

                if job.get("actual_folder"):
                    candidates = find_actual_folders(OPERATION_ROOT, job["work_order"])
                    match = next((row for row in candidates if row["id"] == job["actual_folder"] and
                                  not row["missing"] and not row["empty"]), None)
                    if match is None:
                        raise ValueError("선택한 서버 실측 폴더의 필수 CSV를 다시 확인하세요.")
                    for index, name in enumerate(ACTUAL_FILES):
                        report("서버 실측 파일 준비", index, len(ACTUAL_FILES))
                        shutil.copyfile(Path(match["path"]) / name, root / name)
                result = build_actual_target(OPERATION_ROOT, job["work_order"], root, progress=report,
                                             code_root=WORK_ROOT / "code")
                try:
                    with MODEL_PATH.with_name("cv_predictions.csv").open(encoding="utf-8-sig", newline="") as source:
                        rows = [row for row in csv.DictReader(source)
                                if row["process_mode"] == "with_process" and row["validation"] == "kfold"]
                    if len(rows) != load_model()["rows"]:
                        raise ValueError("Model training keys do not match the loaded model")
                    result["existing_training_ids"] = [
                        normalize_program_id(row["program_id"]) for row in rows
                        if row["work_order"].casefold() == job["work_order"].casefold()
                    ]
                except (OSError, ValueError, KeyError, csv.Error):
                    result["existing_training_ids"] = None
                with JOB_LOCK:
                    save_actual_result(result)
                    job.update(result=result, processed=1, succeeded=1)
            else:
                model_path = prediction_model_path(job.get("model_id", ""))
                model_version = model_path.parent.name
                if model_version != job["model_version"] or model_digest(model_path) != job["model_digest"]:
                    raise ValueError("예측 모델이 변경되었습니다. 이전 모델을 복원하거나 새 예측을 시작하세요.")
                model = load_model(model_path, job["model_digest"])
                cache = read_program_index(FEATURE_CACHE_PATH) if not PREDICTION_NO_CACHE and FEATURE_CACHE_PATH.exists() else {}
                run_id = job["run_id"]
                for index in indices:
                    row = job["files"][index]
                    started = time.time()
                    timing_started = time.perf_counter()
                    timings = {"cache_status": "disabled" if PREDICTION_NO_CACHE else "unknown"}
                    timing_status = "failed"
                    timing_error = ""
                    with JOB_LOCK:
                        job.update(current=row["path"], file_started=started, progress={"stage":"NC 특성 확인"})
                    try:
                        def report_prediction(stage):
                            """Publish the phase of the current NC file."""
                            with JOB_LOCK:
                                job["progress"] = {"stage":stage}

                        seconds = predict_staged_program(root / str(index), row["path"], job["work_order"], cache, model,
                                                         progress=report_prediction, timings=timings,
                                                         no_cache=PREDICTION_NO_CACHE)
                    except Exception as exc:
                        timing_error = f"{type(exc).__name__}: {exc}"
                        print(f"Queued prediction failed for {row['path']}: {exc!r}", file=sys.stderr, flush=True)
                        reason = str(exc) if isinstance(exc, ValueError) else "NC 전처리 또는 모델 실행 오류. 서버 로그를 확인하세요."
                        if isinstance(exc, KeyError):
                            reason = f"모델 입력 항목 누락 ({exc})"
                        save_prediction(TRAINING_ANALYSIS_ROOT, job["work_order"], model_version,
                                        run_id, row["path"], None, reason)
                        with JOB_LOCK:
                            row.update(state="failed", reason=reason)
                    else:
                        timing_status = "success"
                        save_prediction(TRAINING_ANALYSIS_ROOT, job["work_order"], model_version,
                                        run_id, row["path"], seconds, None)
                        with JOB_LOCK:
                            row.update(state="included", seconds=seconds, reason="")
                            job["succeeded"] += 1
                            job["success_bytes"] += row["size"]
                            job["success_seconds"] += time.time() - started
                    finally:
                        timings.setdefault("total_seconds", time.perf_counter() - timing_started)
                        try:
                            save_prediction_timing({
                                **timings, "recorded_at": datetime.now().astimezone().isoformat(),
                                "run_id": run_id, "work_order": job["work_order"],
                                "program_path": row["path"], "file_size_bytes": row["size"],
                                "model_version": model_version, "status": timing_status,
                                "error_message": timing_error,
                            })
                        except (OSError, csv.Error) as exc:
                            print(f"Prediction timing CSV write failed: {exc!r}", file=sys.stderr, flush=True)
                    with JOB_LOCK:
                        job["processed"] += 1
                        job["remaining_bytes"] -= row["size"]
        except Exception as exc:
            print(f"Queued job failed: {exc!r}", file=sys.stderr, flush=True)
            with JOB_LOCK:
                job["error"] = str(exc) if isinstance(exc, ValueError) else "전처리에 실패했습니다. 서버 로그를 확인하세요."
                if job["kind"] == "prediction":
                    try:
                        recovered = read_prediction_job(root)
                        job.update(files=recovered["files"], processed=recovered["processed"],
                                   succeeded=recovered["succeeded"], remaining_bytes=recovered["remaining_bytes"])
                    except (OSError, ValueError, KeyError, TypeError, IndexError):
                        pass
        finally:
            with JOB_LOCK:
                now = time.time()
                state = "done"
                if job["error"]:
                    state = "failed"
                    if job["kind"] == "prediction":
                        state = "interrupted" if job["processed"] < job["count"] else "done"
                job.update(state=state, current="", finished=now, updated=now)
                job.pop("append_start", None)
                if job["kind"] in {"actual", "model"} or all(row["state"] == "included" for row in job["files"]):
                    temp, job["temp"] = job["temp"], None
                else:
                    temp = None
            if temp:
                temp.cleanup()


class PreviewHandler(BaseHTTPRequestHandler):
    """Serve the preview and predict one upload per request."""

    def do_GET(self):
        """Serve the preview page or report the model used for prediction."""
        route = self.path.partition("?")[0]
        if route == "/api/nc-browser":
            self.browse_nc()
            return
        time_lookup = re.fullmatch(rf"/api/time-inputs/({IDENTIFIER})", route)
        if time_lookup:
            try:
                with JOB_LOCK:
                    result = work_time_inputs(time_lookup[1])
                self.send_json(200, result)
            except (OSError, ValueError, KeyError, csv.Error) as error:
                self.log_error("Time input lookup failed: %r", error)
                self.send_json(500, {"error": "저장된 시간 입력을 읽지 못했습니다."})
            return
        training_lookup = re.fullmatch(rf"/api/training-history(?:/({IDENTIFIER})/([a-f0-9]{{32}}))?", route)
        if training_lookup:
            work, run_id = training_lookup.groups()
            try:
                with JOB_LOCK:
                    if work:
                        folder = training_history_folder(work)
                        records = training_history_records(folder, folder.glob("*.json"))
                        match = records.get((work.upper(), run_id))
                        if match is None:
                            raise FileNotFoundError(run_id)
                        payload = read_training_status(match[0], include_result=True)
                    else:
                        base = (TRAINING_ANALYSIS_ROOT / "work_orders").resolve()
                        records = training_history_records(base, base.glob("*/training_runs/*.json"))
                        runs = [record for _, record in records.values()]
                        payload = {"runs": sorted(runs, key=lambda row: (row["created"], row["id"]), reverse=True)}
                self.send_json(200, payload)
            except FileNotFoundError:
                self.send_json(404, {"error":"저장된 학습 실행을 찾을 수 없습니다."})
            except (OSError, ValueError, KeyError) as exc:
                self.log_error("Training history lookup failed: %r", exc)
                self.send_json(500, {"error":"학습 이력을 읽지 못했습니다."})
            return
        archive = re.fullmatch(rf"/api/saved-predictions(?:/({IDENTIFIER})(?:/({IDENTIFIER}))?)?", route)
        if archive:
            work, model = archive.groups()
            try:
                if model:
                    folder = history_folder(TRAINING_ANALYSIS_ROOT, work, model)
                    history = read_history(folder)
                    result = {"predictions":latest_results(history), "history":list(reversed(history))}
                elif work:
                    result = {"models":saved_models(TRAINING_ANALYSIS_ROOT, work)}
                else:
                    base = TRAINING_ANALYSIS_ROOT / "work_orders"
                    work_orders, prediction_work_orders = [], []
                    for path in sorted(base.glob("*")):
                        if not re.fullmatch(IDENTIFIER, path.name) or not path.resolve().is_relative_to(base.resolve()):
                            continue
                        if saved_models(TRAINING_ANALYSIS_ROOT, path.name):
                            prediction_work_orders.append(path.name)
                            work_orders.append(path.name)
                        elif saved_actual_path(path.name).is_file() or any(
                            time_input_path(path.name, kind).is_file() for kind in TIME_INPUT_FIELDS
                        ):
                            work_orders.append(path.name)
                    with JOB_LOCK:
                        interrupted = [{"id":job["id"], "work_order":job["work_order"], "model_id":job["model_id"],
                                        "model_version":job["model_version"], "processed":job["processed"],
                                        "count":job["count"], "updated":job["updated"]}
                                       for job in JOBS.values() if job["state"] == "interrupted"]
                    result = {"work_orders":work_orders, "prediction_work_orders":prediction_work_orders,
                              "interrupted_predictions":interrupted}
                self.send_json(200, result)
            except FileNotFoundError:
                self.send_json(404, {"error":"저장된 예측 결과가 없습니다."})
            except (ValueError, OSError) as error:
                self.log_error("Saved prediction lookup failed: %r", error)
                self.send_json(500, {"error":"저장된 예측 결과를 읽지 못했습니다."})
            return
        stored_actual = re.fullmatch(rf"/api/saved-actual/({IDENTIFIER})", route)
        if stored_actual:
            try:
                self.send_json(200, load_actual_result(stored_actual[1]))
            except FileNotFoundError:
                self.send_json(404, {"error":"저장된 실측 결과가 없습니다."})
            except (OSError, ValueError) as error:
                self.log_error("Saved actual lookup failed: %r", error)
                self.send_json(500, {"error":"저장된 실측 결과를 읽지 못했습니다."})
            return
        lookup_actual = re.fullmatch(r"/api/actual-folders/([A-Za-z0-9][A-Za-z0-9_-]{0,79})", route)
        if lookup_actual:
            try:
                folders = find_actual_folders(OPERATION_ROOT, lookup_actual[1])
                self.send_json(200, {"folders":folders})
            except (ValueError, OSError) as error:
                self.send_json(422, {"error":str(error)})
            return
        download = re.fullmatch(
            r"/api/model-files/(active|(?:registered|candidates)/[A-Za-z0-9][A-Za-z0-9_-]{0,79})/"
            r"(model2_performance_metrics\.json|metrics\.csv)", route,
        )
        if download:
            model, name = download.groups()
            folder = MODEL_PATH.parent if model == "active" else MODEL_REGISTRY_ROOT / model
            path = folder / name
            root = MODEL_PATH.parent if model == "active" else MODEL_REGISTRY_ROOT
            try:
                if not path.resolve().is_relative_to(root.resolve()):
                    raise FileNotFoundError(name)
                body = path.read_bytes()
            except OSError:
                self.send_error(404, "Model result file not found")
                return
            content_type = "application/json" if name.endswith(".json") else "text/csv"
            self.send_body(200, content_type, body, attachment=f"{folder.name}_{name}")
            return
        if route == "/api/training-models":
            models = []
            for kind in ("registered", "candidates"):
                for folder in sorted((MODEL_REGISTRY_ROOT / kind).glob("*")):
                    if folder.name.startswith(".") or not folder.is_dir():
                        continue
                    try:
                        info, _ = registered_model(folder)
                    except (OSError, ValueError, KeyError, TypeError, AttributeError):
                        continue
                    models.append({**info, "kind":kind})
            self.send_json(200, {"models":models, "root":str(MODEL_REGISTRY_ROOT),
                                 "default_model_folder":str(MODEL_PATH.parent),
                                 "nc_root":str(OPERATION_ROOT / "data"), "analysis_root":str(TRAINING_ANALYSIS_ROOT),
                                 "feature_cache":str(FEATURE_CACHE_PATH)})
            return
        lookup = re.fullmatch(r"/api/jobs/([a-f0-9]{32})", route)
        if lookup:
            with JOB_LOCK:
                job = JOBS.get(lookup[1])
                data = snapshot(job) if job else None
            if data:
                self.send_json(200, data)
            else:
                self.send_json(404, {"error": "서버 작업 기록을 찾지 못했습니다."})
            return
        if route == "/api/model":
            try:
                model = load_model()
                info = {
                    "model_name": "Model 2",
                    "version": MODEL_PATH.parent.name,
                    "algorithm": "선형 보정 + ExtraTrees",
                    "include_process": any(name.startswith("process_folder=") for name in model["features"]),
                    "target": model["target_column"],
                    "training_rows": model["rows"],
                    **model_kfold_metrics(model),
                }
            except Exception as exc:
                self.log_error("Model metadata unavailable: %r", exc)
                self.send_json(503, {"error": "예측 모델을 불러오지 못했습니다."})
                return
            self.send_json(200, info)
            return
        if route != "/":
            self.send_error(404)
            return

        try:
            page = HTML_PATH.read_bytes()
        except OSError:
            self.send_error(500, "Could not read the preview HTML")
            return

        self.send_body(200, "text/html; charset=utf-8", page)

    def do_POST(self):
        """Read an NC file body and return the Model 2 prediction as JSON."""
        route = self.path.partition("?")[0]
        original = re.fullmatch(r"/api/jobs/([a-f0-9]{32})/source/([0-9]{1,4})", route)
        if original:
            self.handle_job_action(original[1], original[2], server_source=True)
            return
        time_update = re.fullmatch(rf"/api/time-inputs/({IDENTIFIER})", route)
        if time_update:
            self.save_time_input(time_update[1])
            return
        if route == "/api/work-order":
            self.identify_work_order()
            return
        if route in {"/api/training", "/api/training/review"}:
            self.start_training(review=route.endswith("/review"))
            return
        if route == "/api/actual-folders/start":
            self.start_server_actual()
            return
        if route == "/api/jobs":
            self.create_browser_job()
            return
        append = re.fullmatch(r"/api/jobs/([a-f0-9]{32})/append", route)
        if append:
            self.create_browser_job(append[1])
            return
        action = re.fullmatch(r"/api/jobs/([a-f0-9]{32})/(start|retry|resume|[0-9]{1,4})", route)
        if action:
            self.handle_job_action(*action.groups())
            return
        if route == "/api/actual":
            self.receive_actual()
            return
        if route != "/api/predict":
            self.send_error(404)
            return

        if self.headers.get_content_type() != "application/octet-stream":
            self.send_json(415, {"error": "요청 본문에 .H 파일을 바이너리로 보내 주세요."})
            return
        try:
            path = nc_path(self.headers.get("X-NC-Path", ""))
            length = int(self.headers.get("Content-Length", "0"))
            if length <= 0:
                raise ValueError("비어 있는 파일은 처리할 수 없습니다.")
        except ValueError as exc:
            self.send_json(400, {"error": str(exc)})
            return
        if length > MAX_UPLOAD_BYTES:
            self.send_json(413, {"error": "파일 크기 제한은 256 MiB입니다."})
            return

        # The existing parser changes module-level source and output paths.
        if not UPLOAD_LOCK.acquire(blocking=False):
            self.send_json(503, {"error": "다른 파일을 처리 중입니다. 완료 후 다시 시도해 주세요."})
            return
        try:
            self.connection.settimeout(30)
            result = predict_upload(self.rfile, length, path)
        except TimeoutError:
            self.send_json(408, {"error": "파일 전송 시간이 초과됐습니다."})
        except ValueError as exc:
            self.send_json(422, {"error": str(exc)})
        except Exception as exc:
            self.log_error("NC prediction failed: %r", exc)
            self.send_json(500, {"error": "NC 전처리 또는 모델 예측 중 오류가 발생했습니다."})
        else:
            self.send_json(200, result)
        finally:
            UPLOAD_LOCK.release()

    def identify_work_order(self):
        """Check relative NC paths and sizes without receiving NC contents."""
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= 1024 * 1024:
                raise ValueError("작업 목록 크기가 올바르지 않습니다.")
            self.connection.settimeout(30)
            data = json.loads(self.rfile.read(length))
            files = data["files"] if isinstance(data, dict) else data
            hint = data.get("work_order", "") if isinstance(data, dict) else ""
            if not isinstance(files, list) or not 0 < len(files) <= 2000:
                raise ValueError("파일 목록을 확인하세요.")
            manifest = []
            for row in files:
                path, size = row["path"], row["size"]
                if type(size) is not int or size <= 0:
                    raise ValueError("파일 크기를 확인하세요.")
                manifest.append((normalize_program_id(nc_path(quote(path)).as_posix()), size))
            work, paths = resolve_upload(manifest, hint)
        except (ValueError, TypeError, KeyError) as exc:
            self.send_json(400, {"error": str(exc)})
            return
        except OSError:
            self.send_json(503, {"error": "서버의 작업번호를 조회하지 못했습니다."})
            return
        self.send_json(200, {"work_order": work, "paths": paths})

    def save_time_input(self, work):
        """Validate and save one estimate or actual time."""
        manual_path = None
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= 8192:
                raise ValueError("시간 입력 요청 크기가 올바르지 않습니다.")
            self.connection.settimeout(15)
            data = json.loads(self.rfile.read(length))
            kind = data["kind"]
            fields = TIME_INPUT_FIELDS[kind]
            program = normalize_program_id(nc_path(quote(data["program_id"])).as_posix())
            minutes = to_float(data["minutes"])
            if minutes is None or minutes <= 0 or not math.isfinite(minutes * 60):
                raise ValueError("시간은 0보다 큰 분 단위 숫자로 입력하세요.")
            entry = {"program_id": program, "minutes": minutes, "updated_at": datetime.now(timezone.utc).isoformat()}
            with JOB_LOCK:
                if kind == "manual_actuals":
                    reason = data.get("reason", "").strip()
                    input_source = data.get("input_source", "").strip()
                    selection = data["selection"]
                    if len(reason) > 500 or len(input_source) > 200:
                        raise ValueError("입력 사유는 500자, 출처는 200자까지 입력할 수 있습니다.")
                    if selection not in {"draft", "manual", "log"}:
                        raise ValueError("실측 확정 상태를 확인하세요.")
                    if selection == "log":
                        try:
                            logged = load_actual_result(work)["targets"]
                        except FileNotFoundError:
                            logged = []
                        if not any(normalize_program_id(row["program_id"]) == program for row in logged):
                            raise ValueError("이 프로그램에 확정할 로그 실측이 없습니다.")
                    entry.update(reason=reason, input_source=input_source,
                                 status="draft" if selection == "draft" else "confirmed",
                                 selected_source="" if selection == "draft" else selection)
                path = time_input_path(work, kind)
                if kind == "manual_actuals":
                    manual_path = path
                rows = time_input_rows(work, kind)
                rows[program] = entry
                path.parent.mkdir(parents=True, exist_ok=True)
                with TemporaryDirectory(prefix=".time-input-", dir=path.parent) as temporary:
                    staged = Path(temporary) / path.name
                    training.write_csv(staged, fields, rows.values())
                    staged.replace(path)
                result = work_time_inputs(work)
            self.send_json(200, result)
        except (KeyError, TypeError, AttributeError, ValueError) as error:
            self.send_json(400, {"error": str(error)})
        except TimeoutError:
            self.send_json(408, {"error": "시간 입력 전송 시간이 초과됐습니다."})
        except (OSError, csv.Error) as error:
            self.log_error("Time input save failed: %r", error)
            if manual_path is not None and isinstance(error, OSError):
                winerror = getattr(error, "winerror", None)
                if winerror in {32, 33}:
                    self.send_json(409, {"error": f"{manual_path.name} 파일이 열려 있습니다. Excel 등에서 닫은 뒤 다시 저장하세요.\n경로 {manual_path}"})
                    return
                if isinstance(error, PermissionError) and manual_path.is_file():
                    self.send_json(403, {"error": f"{manual_path.name} 파일에 저장할 수 없습니다. Excel에서 열려 있으면 닫아 주세요.\n경로 {manual_path}"})
                    return
            self.send_json(500, {"error": "시간 입력을 저장하지 못했습니다."})

    def start_training(self, *, review):
        """Review target changes and queue only the changes approved by the operator."""
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= 1024 * 1024:
                raise ValueError("학습 요청 크기가 올바르지 않습니다.")
            self.connection.settimeout(30)
            data = json.loads(self.rfile.read(length))
            ids = data["program_ids"]
            model_id = data.get("baseline_model", "")
            if model_id:
                if not re.fullmatch(r"(?:registered|candidates)/[A-Za-z0-9][A-Za-z0-9_-]{0,79}", model_id):
                    raise ValueError("기준 모델을 확인하세요.")
                folder = MODEL_REGISTRY_ROOT / model_id
                _, baseline = registered_model(folder)
                reference = folder / "cv_predictions.csv"
            else:
                reference = MODEL_PATH.with_name("cv_predictions.csv")
                baseline = {key: minutes for key, minutes, _ in reference_rows(reference)}
                if len(baseline) != load_model()["rows"]:
                    raise ValueError("운영 모델의 학습 목록을 확인할 수 없습니다.")
            if not isinstance(ids, list) or any(not isinstance(item, str) for item in ids):
                raise ValueError("학습 후보를 선택하세요.")
            work = data["work_order"].strip().upper()
            training_history_folder(work)
            with JOB_LOCK:
                actual = JOBS.get(data.get("actual_job_id"))
                live_result = None
                if actual and actual["kind"] == "actual" and actual["state"] == "done":
                    if actual["work_order"].upper() != work:
                        raise ValueError("실측 결과의 작업번호가 일치하지 않습니다.")
                    live_result = actual["result"]
                changes = training_target_changes(work, {normalize_program_id(item) for item in ids}, baseline, live_result)
                review_data = [work, str(reference), sorted(baseline.items()), list(changes.values())]
                token = hashlib.sha256(json.dumps(review_data, ensure_ascii=False).encode("utf-8")).hexdigest()
                if review:
                    self.send_json(200, {"token":token, "changes":list(changes.values())})
                    return
                if data.get("review_token") != token:
                    self.send_json(409, {"error":"검토 후 실측값 또는 기준 모델이 변경되었습니다. 학습 데이터를 다시 검토하세요."})
                    return
                selected = data["selected_changes"]
                if not isinstance(selected, list) or not selected or any(
                    not isinstance(key, list) or len(key) != 2 or any(not isinstance(part, str) for part in key)
                    for key in selected
                ):
                    raise ValueError("반영할 프로그램을 선택하세요.")
                keys = {tuple(key) for key in selected}
                if not keys <= changes.keys():
                    raise ValueError("검토 목록에 있는 프로그램만 선택하세요.")
                if any(job["kind"] == "training" and job["work_order"] == work and job["state"] in {"queued", "running"}
                       for job in JOBS.values()):
                    self.send_json(409, {"error":"이 작업번호의 추가 학습이 이미 진행 중입니다."})
                    return
                job = create_job(work, "training", [], model_id=model_id)
                if job is None:
                    self.send_json(503, {"error": "서버 작업 보관 한도에 도달했습니다."})
                    return
                job.update(state="queued", count=1, created=time.time())
                try:
                    save_training_status(job)
                except (OSError, ValueError):
                    JOBS.pop(job["id"])
                    job["temp"].cleanup()
                    self.send_json(500, {"error":"학습 실행 기록을 저장하지 못했습니다."})
                    return
                WORKER.submit(train_job, job, [changes[key] for key in sorted(keys)], baseline, reference)
                self.send_json(202, snapshot(job))
        except (ValueError, TypeError, KeyError, AttributeError, csv.Error) as exc:
            self.send_json(400, {"error": str(exc)})
        except TimeoutError:
            self.send_json(408, {"error": "학습 요청 시간이 초과됐습니다."})
        except OSError:
            self.send_json(422, {"error": "기준 모델의 저장 파일을 읽을 수 없습니다."})

    def start_server_actual(self):
        """Queue preprocessing for a selected complete server log bundle."""
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= 65536:
                raise ValueError("실측 폴더 요청 크기가 올바르지 않습니다.")
            self.connection.settimeout(30)
            data = json.loads(self.rfile.read(length))
            work, folder_id = data["work_order"], data["folder_id"]
            match = next((row for row in find_actual_folders(OPERATION_ROOT, work)
                          if row["id"] == folder_id and not row["missing"] and not row["empty"]), None)
            if match is None:
                raise ValueError("필수 CSV 3개가 있는 서버 실측 폴더를 선택하세요.")
            files = [{"path":name, "size":(Path(match["path"]) / name).stat().st_size, "state":"pending"}
                     for name in ACTUAL_FILES]
            with JOB_LOCK:
                job = create_job(work, "actual", files)
                if job is None:
                    self.send_json(503, {"error":"서버 작업 보관 한도에 도달했습니다."})
                    return
                job.update(state="queued", count=1, actual_folder=folder_id)
                WORKER.submit(run_job, job, [])
                self.send_json(202, snapshot(job))
        except TimeoutError:
            self.send_json(408, {"error":"실측 폴더 요청 시간이 초과됐습니다."})
        except (ValueError, TypeError, KeyError, OSError) as error:
            self.send_json(422, {"error":str(error)})

    def create_browser_job(self, append_to=None):
        """Validate a small manifest before reserving a queued job."""
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= 1024 * 1024:
                raise ValueError("작업 목록 크기가 올바르지 않습니다.")
            self.connection.settimeout(30)
            data = json.loads(self.rfile.read(length))
            work, kind, files = data["work_order"], data["kind"], data["files"]
            if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,79}", work):
                raise ValueError("작업번호에는 영문, 숫자, 밑줄, 하이픈만 사용할 수 있습니다.")
            if kind not in {"prediction", "actual", "model"} or not isinstance(files, list) or not 0 < len(files) <= 2000:
                raise ValueError("작업 유형 또는 파일 개수가 올바르지 않습니다.")
            if append_to and kind != "prediction":
                raise ValueError("예측 작업에만 프로그램을 추가할 수 있습니다.")
            model_id = data.get("prediction_model", "") if kind == "prediction" else ""
            model_version = prediction_model_path(model_id).parent.name if kind == "prediction" else None
            if kind == "actual":
                actual_paths(OPERATION_ROOT, work)
                if [file["path"] for file in files] != list(ACTUAL_FILES):
                    raise ValueError("필수 실측 CSV 세 파일을 확인하세요.")
            if kind == "model":
                names = {file["path"] for file in files}
                required = MODEL_FILES - {MODEL_PATH.name.replace("_with_process", "_without_process")}
                if not required <= names or not names <= MODEL_FILES | {"config.json", "training_data.csv", "target_changes.csv"}:
                    raise ValueError("모델 폴더의 필수 파일을 확인하세요.")
                if work.casefold() == MODEL_PATH.parent.name.casefold():
                    raise ValueError("운영 모델 이름은 등록할 수 없습니다.")
            rows = []
            for file in files:
                path, size = file["path"], file["size"]
                if type(size) is not int or size <= 0:
                    raise ValueError(f"전송할 수 없는 빈 파일입니다. {path}")
                if size > MAX_UPLOAD_BYTES:
                    self.send_json(413, {"error": f"파일당 최대 256 MiB입니다. {path}"})
                    return
                if kind == "prediction":
                    path = nc_path(quote(path)).as_posix()
                rows.append({"path": path, "size": size, "state": "pending", "seconds": None, "reason": ""})
            if len({row["path"].casefold() for row in rows}) != len(rows):
                raise ValueError("동일한 경로가 작업 목록에 포함되어 있습니다.")
        except TimeoutError:
            self.send_json(408, {"error": "작업 목록 전송 시간이 초과됐습니다."})
            return
        except (ValueError, KeyError, TypeError, AttributeError) as exc:
            message = str(exc) if type(exc) is ValueError else "작업번호와 파일 목록을 확인하세요."
            self.send_json(400, {"error": message})
            return
        if append_to:
            with JOB_LOCK:
                job = JOBS.get(append_to)
                if not job or job["kind"] != kind or job["work_order"] != work:
                    self.send_json(404, {"error": "같은 작업번호의 예측 기록을 찾지 못했습니다."})
                    return
                if job.get("model_id", "") != model_id:
                    self.send_json(409, {"error":"기존 작업과 다른 예측 모델입니다. 새 예측을 시작하세요."})
                    return
                try:
                    indices = append_prediction(job, rows)
                except ValueError as exc:
                    self.send_json(409, {"error": str(exc)})
                    return
                if indices is not None:
                    self.send_json(200, {**snapshot(job), "upload_indices": indices})
                    return
            self.send_json(503, {"error": "서버 작업 보관 한도에 도달했습니다. 관리자에게 문의하세요."})
            return
        try:
            job = create_job(work, kind, rows, model_id=model_id, model_version=model_version,
                             staging_root=self.server.prediction_staging_root if kind == "prediction" else None)
        except OSError as error:
            self.log_error("Prediction staging unavailable: %r", error)
            self.send_json(500, {"error":"예측 파일을 저장할 작업 공간을 만들 수 없습니다."})
            return
        if job is None:
            self.send_json(503, {"error": "서버 작업 보관 한도에 도달했습니다. 관리자에게 문의하세요."})
        else:
            self.send_json(201, snapshot(job))

    def browse_nc(self):
        """List one NC directory or return the manifest of a selected folder."""
        params = parse_qs(self.path.partition("?")[2])
        work = params.get("work", [""])[0]
        relative = params.get("path", [""])[0]
        bundle = params.get("bundle") == ["1"]
        try:
            if not work:
                data = (OPERATION_ROOT / "data").resolve()
                entries = [{"name":entry.name, "directory":True} for entry in sorted(data.iterdir()) if
                           re.fullmatch(IDENTIFIER, entry.name) and (entry / "nc data").is_dir()
                           and (entry / "nc data").resolve() == entry / "nc data"] if data.is_dir() else []
                self.send_json(200, {"entries":entries})
                return
            root, folder = server_nc_path(work, relative)
            if not folder.is_dir():
                raise ValueError("NC 폴더를 찾을 수 없습니다.")
            entries = []
            for entry in sorted(folder.rglob("*") if bundle else folder.iterdir()):
                if not entry.resolve().is_relative_to(root):
                    continue
                path = entry.relative_to(root).as_posix()
                if entry.is_dir():
                    if not bundle:
                        entries.append({"name":entry.name, "path":path, "directory":True})
                elif entry.suffix.casefold() == ".h" and entry.is_file():
                    nc_path(quote(path))
                    entries.append({"name":entry.name, "path":path, "directory":False, "size":entry.stat().st_size})
                    if bundle and len(entries) > 2000:
                        raise ValueError("하위 폴더를 선택하세요. 한 작업에 최대 2,000개 파일을 등록할 수 있습니다.")
            self.send_json(200, {"entries":entries})
        except (OSError, ValueError):
            self.send_json(422, {"error":"NC 폴더 또는 파일을 확인하세요."} if not bundle else
                           {"error":"선택한 NC 폴더를 읽을 수 없거나 파일 수가 한도(2,000개)를 초과했습니다."})

    def handle_job_action(self, job_id, action, *, server_source=False):
        """Stage one body or submit a completed upload to the single worker."""
        with JOB_LOCK:
            job = JOBS.get(job_id)
            if not job:
                self.send_json(404, {"error": "서버 작업 기록을 찾지 못했습니다."})
                return
            rows = job["files"]
            if action in {"start", "retry", "resume"}:
                if action == "start":
                    indices = list(range(job.get("append_start", 0), len(rows)))
                    if job["state"] != "uploading" or not job["received"].issuperset(indices):
                        indices = []
                elif action == "retry":
                    indices = [i for i, row in enumerate(rows) if row["state"] == "failed"] if job["state"] == "done" else []
                else:
                    indices = [i for i in job["run_indices"] if rows[i]["state"] == "pending"] if job["state"] == "interrupted" else []
                if not indices:
                    self.send_json(409, {"error": "파일 업로드 완료 또는 이전 처리 결과를 확인하세요."})
                    return
                if job["kind"] == "prediction":
                    stage = Path(job["temp"].name)
                    try:
                        for index in indices:
                            source = stage / str(index)
                            if source.resolve() != source or not source.is_file() or source.stat().st_size != rows[index]["size"]:
                                raise ValueError("보관한 NC 파일을 사용할 수 없습니다. 원본을 다시 선택하세요.")
                        model_path = prediction_model_path(job["model_id"])
                        digest = model_digest(model_path)
                        if model_path.parent.name != job["model_version"] or (action == "resume" and digest != job["model_digest"]):
                            raise ValueError("예측 모델이 변경되었습니다. 이전 모델을 복원하거나 새 예측을 시작하세요.")
                        if action != "resume":
                            manifest_rows = [dict(row) for row in rows]
                            for index in indices:
                                manifest_rows[index].update(state="pending", reason="", seconds=None)
                            manifest = dict(job, files=manifest_rows, run_id=uuid4().hex, run_indices=indices,
                                            model_digest=digest, updated=time.time())
                            save_prediction_job(manifest)
                            job.update(manifest)
                    except (OSError, ValueError) as error:
                        self.send_json(409, {"error":str(error) if isinstance(error, ValueError) else "예측 실행 정보를 저장하지 못했습니다."})
                        return
                if action != "resume":
                    job.update(count=len(indices) if job["kind"] == "prediction" else 1, processed=0, succeeded=0,
                               success_seconds=0, success_bytes=0)
                job.update(state="queued", started=None, finished=None,
                           remaining_bytes=sum(rows[i]["size"] for i in indices), file_started=None, progress=None, error="")
                WORKER.submit(run_job, job, indices)
                self.send_json(202, snapshot(job))
                return
            index = int(action)
            if job["state"] != "uploading" or index >= len(rows) or index in job["receiving"] or index in job["received"]:
                self.send_json(409, {"error": "이미 전송했거나 유효하지 않은 파일입니다."})
                return
            if server_source:
                if job["kind"] != "prediction":
                    self.send_json(400, {"error":"예측 작업의 NC 원본만 지정할 수 있습니다."})
                    return
                length = rows[index]["size"]
            else:
                try:
                    length = int(self.headers.get("Content-Length", "0"))
                except ValueError:
                    length = 0
            if length != rows[index]["size"]:
                self.send_json(400, {"error": "선택한 파일과 전송 크기가 일치하지 않습니다."})
                return
            job["receiving"].add(index)
        try:
            self.connection.settimeout(30)
            dest = Path(job["temp"].name) / (rows[index]["path"] if job["kind"] in {"actual", "model"} else str(index))
            pending = dest.with_name(dest.name + ".upload") if job["kind"] == "prediction" else dest
            try:
                if server_source:
                    _, original = server_nc_path(job["work_order"], rows[index]["path"])
                    if not original.is_file() or original.suffix.casefold() != ".h":
                        raise ValueError("NC 원본을 찾을 수 없습니다.")
                    with original.open("rb") as source:
                        if os.fstat(source.fileno()).st_size != length:
                            raise ValueError("NC 원본 크기가 변경되었습니다.")
                        save_upload(source, length, pending)
                else:
                    save_upload(self.rfile, length, pending)
                if pending != dest:
                    pending.replace(dest)
            finally:
                if pending != dest:
                    pending.unlink(missing_ok=True)
            with JOB_LOCK:
                job["received"].add(index)
        except (TimeoutError, ValueError, OSError):
            message = ("NC 원본 파일을 읽을 수 없거나 선택 이후 변경되었습니다. 파일을 다시 선택하세요."
                       if server_source else "파일 전송을 완료하지 못했습니다. 같은 파일을 다시 선택하세요.")
            self.send_json(400, {"error":message})
            return
        finally:
            with JOB_LOCK:
                job["receiving"].discard(index)
                job["updated"] = time.time()
        self.send_json(200, snapshot(job))

    def receive_actual(self):
        """Receive the three logs in fixed order and return the reviewed target."""
        if self.headers.get_content_type() != "application/octet-stream":
            self.send_json(415, {"error": "실측 로그 세 파일을 바이너리로 보내 주세요."})
            return
        try:
            work_order = self.headers.get("X-Work-Order", "").strip()
            actual_paths(OPERATION_ROOT, work_order)
            lengths = [int(value) for value in self.headers.get("X-Actual-Sizes", "").split(",")]
            if len(lengths) != len(ACTUAL_FILES) or any(size <= 0 for size in lengths):
                raise ValueError("비어 있지 않은 필수 CSV 세 파일이 필요합니다.")
            if sum(lengths) != int(self.headers.get("Content-Length", "0")):
                raise ValueError("CSV 파일 크기와 요청 크기가 일치하지 않습니다.")
        except ValueError as exc:
            self.send_json(400, {"error": str(exc)})
            return
        if any(size > MAX_UPLOAD_BYTES for size in lengths):
            self.send_json(413, {"error": "실측 CSV는 파일당 최대 256 MiB입니다."})
            return
        if not UPLOAD_LOCK.acquire(blocking=False):
            self.send_json(503, {"error": "다른 작업을 처리 중입니다. 완료 후 다시 시도해 주세요."})
            return
        try:
            self.connection.settimeout(30)
            with TemporaryDirectory(prefix="machining-actual-") as temporary:
                root = Path(temporary)
                for name, size in zip(ACTUAL_FILES, lengths):
                    save_upload(self.rfile, size, root / name)
                result = build_actual_target(OPERATION_ROOT, work_order, root, code_root=WORK_ROOT / "code")
                with JOB_LOCK:
                    save_actual_result(result)
        except TimeoutError:
            self.send_json(408, {"error": "파일 전송 시간이 초과됐습니다."})
        except ValueError as exc:
            self.log_error("Actual preprocessing rejected: %s", exc)
            self.send_json(422, {"error": str(exc)})
        except Exception as exc:
            self.log_error("Actual preprocessing failed: %r", exc)
            self.send_json(500, {"error": "실측 로그 전처리에 실패했습니다. 서버 로그를 확인해 주세요."})
        else:
            self.send_json(200, result)
        finally:
            UPLOAD_LOCK.release()

    def send_json(self, status, payload):
        """Send a UTF-8 JSON response to the caller."""
        body = json.dumps(payload, ensure_ascii=False, allow_nan=False).encode("utf-8")
        self.send_body(status, "application/json; charset=utf-8", body)

    def send_body(self, status, content_type, body, *, attachment=None):
        """Send a response with its content type and byte length."""
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        if attachment:
            filename = re.sub(r"[^A-Za-z0-9_.-]", "_", attachment)
            self.send_header("Content-Disposition", f'attachment; filename="{filename}"')
        self.send_header("Content-Length", str(len(body)))
        if self.path.startswith("/api/jobs/"):
            self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)


def main():
    """Start the preview server on this computer."""
    global PREDICTION_NO_CACHE
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=PORT, help="Loopback HTTP port (default: %(default)s)")
    parser.add_argument("--no-cache", action="store_true", help="웹 예측에서 Feature 캐시를 읽거나 저장하지 않음")
    args = parser.parse_args()
    PREDICTION_NO_CACHE = args.no_cache
    if not 1 <= args.port <= 65535:
        parser.error("--port must be between 1 and 65535")
    if not HTML_PATH.is_file():
        raise SystemExit(f"HTML 파일을 찾을 수 없습니다: {HTML_PATH}")
    for name in sorted(MODEL_FILES - {MODEL_PATH.name.replace("_with_process", "_without_process")}):
        path = MODEL_PATH.with_name(name)
        if not path.is_file():
            raise SystemExit(f"기본 모델 파일을 찾을 수 없습니다: {path}")

    with ThreadingHTTPServer((HOST, args.port), PreviewHandler) as server:
        staging_base = TRAINING_ANALYSIS_ROOT / "prediction_jobs"
        server.prediction_staging_root = staging_base / str(args.port)
        if server.prediction_staging_root.resolve() != server.prediction_staging_root:
            raise SystemExit("예측 작업 저장 경로가 올바르지 않습니다.")
        restore_prediction_jobs(server.prediction_staging_root)
        print(f"http://{HOST}:{args.port}/", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
