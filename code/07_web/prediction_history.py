"""Persist completed prediction attempts and their latest per-program results."""

import csv
import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory

from common.program_ids import normalize_program_id


IDENTIFIER = r"[A-Za-z0-9][A-Za-z0-9_-]{0,79}"
HISTORY_FILE = "prediction_history.jsonl"
FIELDS = ("run_id", "finished_at", "work_order", "model_version", "program_id", "status",
          "predicted_seconds", "error")


def history_folder(root, work, model=None):
    """Resolve a work's archive or one of its model folders."""
    if not re.fullmatch(IDENTIFIER, work) or (model is not None and not re.fullmatch(IDENTIFIER, model)):
        raise ValueError("작업번호 또는 모델 버전이 올바르지 않습니다.")
    base = (root / "work_orders").resolve()
    folder = base / work.upper() / "predictions"
    if model is not None:
        folder /= model
    if not folder.resolve().is_relative_to(base):
        raise ValueError("예측 저장 경로가 올바르지 않습니다.")
    return folder


def read_history(folder):
    """Read complete log lines, including after an interrupted write."""
    path = folder / HISTORY_FILE
    if not path.resolve().is_relative_to(folder.resolve()):
        raise ValueError("예측 이력 경로가 올바르지 않습니다.")
    with path.open("rb") as source:
        return [json.loads(line) for line in source if line.endswith(b"\n") and line.strip()]


def latest_results(history):
    """Keep the last attempt for each normalized program path."""
    latest = {}
    for row in history:
        latest[normalize_program_id(row["program_id"])] = row
    return list(latest.values())


def prediction_record(work, model, run_id, program, seconds, error):
    """Build a prediction record in the shared archive format."""
    return dict(zip(FIELDS, (run_id, datetime.now(timezone.utc).isoformat(), work.upper(), model, program,
                             "failed" if seconds is None else "succeeded", seconds, error or None)))


def save_training_predictions(folder, work, run_id, predictions):
    """Publish a complete prediction archive for a newly fitted model."""
    records = [prediction_record(work, folder.name, run_id, program, seconds, None)
               for program, seconds in predictions]
    folder.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".predictions-", dir=folder.parent) as temporary:
        staged = Path(temporary) / "results"
        staged.mkdir()
        with (staged / HISTORY_FILE).open("w", encoding="utf-8") as log:
            for record in records:
                log.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
        with (staged / "predictions.csv").open("w", encoding="utf-8-sig", newline="") as output:
            writer = csv.DictWriter(output, fieldnames=FIELDS)
            writer.writeheader()
            writer.writerows(records)
        staged.rename(folder)


def save_prediction(root, work, model, run_id, program, seconds, error):
    """Write one attempt durably and atomically replace the latest results CSV."""
    folder = history_folder(root, work, model)
    folder.mkdir(parents=True, exist_ok=True)
    record = prediction_record(work, model, run_id, program, seconds, error)
    path = folder / HISTORY_FILE
    if not path.resolve().is_relative_to(folder.resolve()):
        raise ValueError("예측 이력 경로가 올바르지 않습니다.")
    with path.open("a+b") as log:
        log.seek(0, os.SEEK_END)
        end = log.tell()
        if end:
            log.seek(end - 1)
            while end and log.read(1) != b"\n":
                end -= 1
                if end:
                    log.seek(end - 1)
            log.truncate(end)
        log.write((json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8"))
        log.flush()
        os.fsync(log.fileno())
    with NamedTemporaryFile(mode="w", encoding="utf-8-sig", newline="", dir=folder, delete=False) as output:
        temporary = folder / os.path.basename(output.name)
        try:
            writer = csv.DictWriter(output, fieldnames=FIELDS)
            writer.writeheader()
            writer.writerows(latest_results(read_history(folder)))
        except Exception:
            output.close()
            temporary.unlink(missing_ok=True)
            raise
    try:
        temporary.replace(folder / "predictions.csv")
    finally:
        temporary.unlink(missing_ok=True)


def saved_models(root, work):
    """List saved model versions from most recently updated to oldest."""
    parent = history_folder(root, work)
    logs = [path for path in parent.glob(f"*/{HISTORY_FILE}")
            if re.fullmatch(IDENTIFIER, path.parent.name) and path.is_file()
            and path.resolve().is_relative_to(parent.resolve())]
    return [path.parent.name for path in sorted(logs, key=lambda path: path.stat().st_mtime_ns, reverse=True)]
