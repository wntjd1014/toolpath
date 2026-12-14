"""Build the reviewed actual-time target from a temporary set of uploaded logs."""

import csv
import io
import re
import runpy
from collections import Counter, defaultdict
from dataclasses import replace
from itertools import chain

from build_cycle_target import read_cycles
from build_automatic_target_review import (
    TARGET_FIELDS, convert_review_rows, read_runtime, read_terminal_returns, review_program,
)
from common.paths import get_dataset_paths
from common.program_ids import index_nc_files


ACTUAL_FILES = {
    "runtime_samples.csv": {"id", "epoch", "work_order_no", "machine_id", "program_name", "program_line",
                            "run_seconds_inc", "cut_seconds_inc", "delta_seconds", "feed_actual", "tool_no", "state"},
    "runtime_program_executions.csv": {"work_order_no", "machine_id", "program_name", "tool_no",
                                      "started_epoch", "first_seen_epoch", "last_seen_epoch", "max_program_line",
                                      "end_reason", "cut_seconds", "run_seconds", "setup_seconds", "alarm_seconds",
                                      "observed_seconds"},
    "machining_telemetry.csv": {"work_order_no", "machine_id", "epoch", "program_no", "tool_no", "spindle_rpm_target"},
}


def validate_actual_csv(path, work_order):
    """Check a log's required columns and work-order identity."""
    with path.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        missing = ACTUAL_FILES[path.name] - set(reader.fieldnames or ())
        if missing:
            raise ValueError(f"{path.name}: 필수 열 누락 ({', '.join(sorted(missing))})")
        first = next(reader, None)
        if first is None:
            raise ValueError(f"{path.name}: 데이터 행이 없습니다.")
        # The cycle detector verifies the work order on every runtime sample.
        rows = (first,) if path.name == "runtime_samples.csv" else chain((first,), reader)
        for row in rows:
            if (row.get("work_order_no") or "").strip() != work_order:
                raise ValueError(f"{path.name}: 입력한 작업번호 {work_order}와 일치하지 않는 행이 있습니다.")


def actual_paths(work_root, work_order):
    """Resolve the server-side original NC folder for a validated job ID."""
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,79}", work_order):
        raise ValueError("작업번호에는 영문, 숫자, 밑줄, 하이픈만 사용할 수 있습니다.")
    paths = get_dataset_paths(work_order, work_root=work_root)
    if not paths.nc_root.is_dir():
        raise ValueError(f"서버에 작업번호 {work_order}의 NC 원본 폴더가 없습니다.")
    return paths


def find_actual_folders(work_root, work_order):
    """List complete and incomplete log bundles below the work order's machining directory."""
    root = actual_paths(work_root, work_order).machining_root.resolve()
    folders = []
    if not root.is_dir():
        return folders
    for directory in (root, *(path for path in root.rglob("*") if path.is_dir())):
        if not directory.resolve().is_relative_to(root):
            continue
        missing, empty = [], []
        present = 0
        for name in ACTUAL_FILES:
            path = directory / name
            if not path.is_file() or not path.resolve().is_relative_to(root):
                missing.append(name)
            else:
                present += 1
                if not path.stat().st_size:
                    empty.append(name)
        if directory == root or present:
            folders.append({"id":directory.relative_to(root).as_posix(), "path":str(directory),
                            "missing":missing, "empty":empty})
    return folders


def build_actual_target(work_root, work_order, runtime_root, *, progress=None, code_root=None):
    """Run the existing cycle detector and automatic review in isolation."""
    paths = actual_paths(work_root, work_order)
    for index, name in enumerate(ACTUAL_FILES):
        if progress:
            progress("실측 입력 검증", index, len(ACTUAL_FILES))
        validate_actual_csv(runtime_root / name, work_order)

    # Give this isolated copy of the detector temporary outputs and the existing NC source.
    detector = runpy.run_path(str((code_root or work_root / "code") / "02_validate/detect_program_cycles.py"))
    detect = detector["process_work_order"]
    detect.__globals__["get_dataset_paths"] = lambda job, runtime_root=None: replace(
        paths, runtime_root=runtime_root, runtime_csv_root=runtime_root, analysis_root=runtime_root,
    )
    detect(work_order, runtime_root, progress=progress)

    if progress:
        progress("실측 검토 자료 읽기", 0, 0)
    validation = runtime_root / "validation"
    groups = defaultdict(list)
    for row in read_cycles(validation / "program_cycle_details.csv"):
        groups[row["program_id"].casefold()].append(row)
    indexed = read_runtime(runtime_root / "runtime_samples.csv", groups)
    terminal_returns = read_terminal_returns(validation / "program_cycle_events.csv", work_order)
    nc_files = index_nc_files(paths.nc_root)
    reviews = []
    for group in groups.values():
        if progress:
            progress("프로그램별 실측 확정", len(reviews), len(groups))
        reviews.append(review_program(work_order, group, indexed, nc_files, 10.0, terminal_returns=terminal_returns))
    if progress:
        progress("실측 결과 저장", 0, 0)
    filename = f"reviewed_program_target_{work_order}.csv"
    targets = convert_review_rows(reviews, work_order, filename)
    output = io.StringIO(newline="")
    writer = csv.DictWriter(output, fieldnames=TARGET_FIELDS)
    writer.writeheader()
    writer.writerows(targets)
    return {
        "work_order": work_order,
        "filename": filename,
        "csv": output.getvalue(),
        "targets": targets,
        "nc_program_ids": list(nc_files),
        "reviews": [{"program_id": row["program_id"], "status": row["status"], "reason": row["reason"]}
                    for row in reviews if row["status"] != "selected"],
        "review_counts": dict(Counter(row["status"] for row in reviews)),
    }
