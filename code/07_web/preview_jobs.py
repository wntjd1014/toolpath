"""Keep browser jobs reconnectable and process one job at a time."""

import time
from concurrent.futures import ThreadPoolExecutor
from tempfile import TemporaryDirectory
from threading import RLock
from uuid import uuid4


LOCK = RLock()
WORKER = ThreadPoolExecutor(max_workers=1)
JOBS = {}
MAX_JOBS = 48
MAX_STAGED_BYTES = 4 * 1024 ** 3
EXPIRY_SECONDS = 24 * 60 * 60


def create_job(work, kind, files):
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
        reserved = sum(file["size"] for job in JOBS.values() if job["temp"] for file in job["files"])
        if len(JOBS) >= MAX_JOBS or reserved + sum(file["size"] for file in files) > MAX_STAGED_BYTES:
            return None
        job = {"id": uuid4().hex, "work_order": work, "kind": kind, "state": "uploading",
               "files": files, "received": set(), "receiving": set(), "updated": now,
               "started": None, "finished": None, "current": "", "processed": 0, "count": len(files),
               "succeeded": 0, "success_seconds": 0, "success_bytes": 0, "remaining_bytes": 0,
               "file_started": None, "result": None, "error": "", "temp": TemporaryDirectory(prefix="preview-job-")}
        JOBS[job["id"]] = job
        return job


def snapshot(job):
    """Copy public job status without temporary paths or unreceived bodies."""
    with LOCK:
        keys = ("id", "work_order", "kind", "state", "started", "finished", "current", "processed", "count",
                "succeeded", "success_seconds", "success_bytes", "remaining_bytes", "file_started", "result", "error")
        return {**{key: job[key] for key in keys}, "files": [dict(file) for file in job["files"]],
                "received": sorted(job["received"]), "now": time.time()}
