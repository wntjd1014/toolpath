"""Keep browser jobs reconnectable and process one job at a time."""

import json
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import RLock
from uuid import uuid4


LOCK = RLock()
WORKER = ThreadPoolExecutor(max_workers=1)
JOBS = {}
MAX_JOBS = 48
MAX_STAGED_BYTES = 4 * 1024 ** 3
EXPIRY_SECONDS = 24 * 60 * 60


class PredictionStage:
    """Keep complete NC uploads on disk even when the server exits."""

    def __init__(self, folder):
        self.folder = folder
        self.name = str(folder)
        folder.mkdir(parents=True, exist_ok=True)

    def cleanup(self):
        """Remove one staging directory owned by this server."""
        if self.folder.resolve() == self.folder and self.folder.is_dir():
            shutil.rmtree(self.folder)


def save_prediction_job(job):
    """Record the exact file list and model before queueing a prediction."""
    stage = Path(job["temp"].name)
    path = stage / "job.json"
    pending = stage / "job.pending"
    keys = ("id", "work_order", "model_id", "model_version", "files", "stage_start",
            "run_id", "run_indices", "model_digest", "updated")
    pending.write_text(json.dumps({key: job[key] for key in keys}, ensure_ascii=False), encoding="utf-8")
    pending.replace(path)


def restore_prediction_job(folder, history):
    """Restore a saved run and reconcile it with completed prediction records."""
    job = json.loads((folder / "job.json").read_text(encoding="utf-8"))
    indices = job["run_indices"]
    if (job["id"] != folder.name or not isinstance(indices, list) or not indices
            or any(type(index) is not int or not 0 <= index < len(job["files"]) for index in indices)
            or len(set(indices)) != len(indices)):
        raise ValueError("Invalid saved prediction file list")
    outcomes = {row["program_id"]: row for row in history if row["run_id"] == job["run_id"]}
    for index in indices:
        row = job["files"][index]
        result = outcomes.get(row["path"])
        if result:
            row.update(state="failed" if result["status"] == "failed" else "included",
                       seconds=result["predicted_seconds"], reason=result["error"] or "")
    pending = [index for index in indices if job["files"][index]["state"] == "pending"]
    job.update(kind="prediction", state="interrupted" if pending else "done",
               temp=PredictionStage(folder), received=set(range(len(job["files"]))), receiving=set(),
               started=None, finished=None, current="", processed=len(indices) - len(pending), count=len(indices),
               succeeded=sum(job["files"][index]["state"] == "included" for index in indices),
               success_seconds=0, success_bytes=0, remaining_bytes=sum(job["files"][index]["size"] for index in pending),
               file_started=None, result=None, error="", progress=None, staging_root=folder.parent)
    return job


def bytes_reserved():
    """Count file reservations backed by active temporary directories."""
    return sum(row["size"] for job in JOBS.values() if job["temp"]
               for row in job["files"][job["stage_start"]:])


def create_job(work, kind, files, *, model_id="", model_version=None, staging_root=None):
    """Reserve a private temporary directory and a browser job identifier."""
    with LOCK:
        now = time.time()
        expired = [key for key, job in JOBS.items()
                   if job["state"] in {"uploading", "done", "failed"} and not job["receiving"]
                   and now - job["updated"] > EXPIRY_SECONDS]
        for key in expired:
            temp = JOBS.pop(key)["temp"]
            if temp:
                temp.cleanup()
        if len(JOBS) >= MAX_JOBS or bytes_reserved() + sum(file["size"] for file in files) > MAX_STAGED_BYTES:
            return None
        job_id = uuid4().hex
        stage = PredictionStage(staging_root / job_id) if staging_root else TemporaryDirectory(prefix="preview-job-")
        job = {"id": job_id, "work_order": work, "kind": kind, "state": "uploading",
               "model_id": model_id, "model_version": model_version,
               "files": files, "received": set(), "receiving": set(), "updated": now,
               "started": None, "finished": None, "current": "", "processed": 0, "count": len(files),
               "succeeded": 0, "success_seconds": 0, "success_bytes": 0, "remaining_bytes": 0,
               "file_started": None, "result": None, "error": "", "stage_start": 0, "progress": None,
               "temp": stage, "staging_root": staging_root}
        JOBS[job["id"]] = job
        return job


def append_prediction(job, files):
    """Reserve new input positions or resume an interrupted append."""
    existing = job["files"]
    if job["state"] == "uploading" and "append_start" in job:
        pending = {row["path"].casefold(): (index, row["size"])
                   for index, row in enumerate(existing) if index >= job["append_start"]}
        matches = [pending.get(row["path"].casefold()) for row in files]
        if all(match and match[1] == row["size"] for match, row in zip(matches, files)):
            job["updated"] = time.time()
            return [match[0] for match in matches]
        raise ValueError("전송 중인 추가 파일을 다시 선택한 뒤 예측을 시작하세요.")
    if job["state"] != "done":
        raise ValueError("현재 작업의 예측이 끝난 뒤 파일을 추가하세요.")
    paths = {row["path"].casefold() for row in existing}
    if any(row["path"].casefold() in paths for row in files):
        raise ValueError("이미 등록한 경로가 포함되어 있습니다.")
    if len(existing) + len(files) > 2000:
        raise ValueError("한 작업에 최대 2,000개 파일을 등록할 수 있습니다.")
    if bytes_reserved() + sum(row["size"] for row in files) > MAX_STAGED_BYTES:
        return None
    start = len(existing)
    if job["temp"] is None:
        root = job.get("staging_root")
        stage = PredictionStage(root / job["id"]) if root else TemporaryDirectory(prefix="preview-job-")
        job.update(temp=stage, stage_start=start)
    existing.extend(files)
    job.update(state="uploading", append_start=start, updated=time.time())
    return list(range(start, len(existing)))


def snapshot(job):
    """Copy public job status without temporary paths or unreceived bodies."""
    with LOCK:
        keys = ("id", "work_order", "kind", "state", "started", "finished", "current", "processed", "count",
                "succeeded", "success_seconds", "success_bytes", "remaining_bytes", "file_started", "result", "error", "progress")
        return {**{key: job[key] for key in keys}, "files": [dict(file) for file in job["files"]],
                "model_id": job.get("model_id", ""), "model_version": job.get("model_version"),
                "received": sorted(job["received"]), "append_start": job.get("append_start"), "now": time.time()}
