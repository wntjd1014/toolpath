"""Build one pipeline progress row per dataset/job from source and analysis files.

사용 예:
    python "C:\\Users\\admin\\Desktop\\toolpath\\code\\common\\build_process_progress.py" \\
        --dataset 26M2270D_F03

출력:
    analysis/공정 진행 현황/process_progress_by_job.csv
    analysis/공정 진행 현황/<작업번호>/process_progress_by_job.csv

작업번호마다 한 행을 만들고, 각 프로세스 컬럼에 상태를 기록한다.
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
from collections import Counter
from functools import lru_cache
from pathlib import Path


CODE_ROOT = Path(__file__).resolve().parents[1]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from common.model_runs import latest_run_dir  # noqa: E402
from common.paths import DatasetPaths, get_dataset_paths  # noqa: E402


PROCESSES = [
    "프로그램 실행 회차 검출",
    "회차 기준 Target 생성",
    "NC 파일 파싱",
    "NC와 Telemetry 매칭",
    "NC 프로그램 Feature 생성",
    "Model 1 학습 데이터 연결",
    "Model 1 학습",
]

DETAIL_FIELDS = [
    "program_id",
    "process_folder",
    "program_file",
    "process_name",
    "status",
    "source_exists",
    "output_exists",
    "source_path",
    "output_path",
    "evidence_rows",
    "error_count",
    "matched_rows",
    "unmatched_rows",
    "execution_count",
    "valid_cycle_count",
    "run_minutes_total",
    "target_method",
    "note",
]

SUMMARY_FIELDS = ["process_name", "status", "program_count", "ratio_percent"]
JOB_FIELDS = ["작업번호", "NC 프로그램 수", "전체 상태", *PROCESSES]


def clean(value: object) -> str:
    """Normalize a CSV value for matching and display."""
    return str(value or "").strip()


def norm(value: object) -> str:
    """Normalize separators, whitespace, and case for matching."""
    return clean(value).replace("\\", "/").casefold()


def as_number(value: object) -> float | None:
    """Convert a CSV value to a finite number."""
    try:
        number = float(clean(value))
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def display_path(path: Path | None, work_root: Path) -> str:
    """Return a readable path relative to the project root when possible."""
    if path is None:
        return ""
    try:
        return str(path.resolve().relative_to(work_root.resolve()))
    except ValueError:
        return str(path)


def read_csv(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    """Read a UTF-8 CSV and return its columns and rows."""
    with path.open("r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        return list(reader.fieldnames or []), list(reader)


def read_row_count(path: Path) -> tuple[int, int]:
    """Return data-row count and non-empty error-row count for a CSV."""
    if not path.is_file():
        return 0, 0
    fields, rows = read_csv(path)
    if "error" not in fields:
        return len(rows), 0
    errors = sum(1 for row in rows if clean(row.get("error")))
    return len(rows), errors


@lru_cache(maxsize=8)
def program_dir_index(root_text: str) -> dict[tuple[str, str], Path]:
    """Index output directories once to avoid rescanning large CSV trees."""
    root = Path(root_text)
    index: dict[tuple[str, str], Path] = {}
    if not root.is_dir():
        return index
    for path in root.iterdir():
        if not path.is_dir():
            continue
        for child in path.iterdir():
            if child.is_dir():
                index.setdefault((norm(path.name), norm(child.name)), child)
    return index


def find_program_dir(root: Path, process_folder: str, program_file: str) -> Path | None:
    """Find a parsed or telemetry output directory for one program."""
    stem = Path(program_file).stem
    direct = root / process_folder / stem
    if direct.is_dir():
        return direct
    return program_dir_index(str(root.resolve())).get((norm(process_folder), norm(stem)))


def build_program_inventory(paths: DatasetPaths) -> list[dict[str, str]]:
    """Scan source NC files and create one canonical row per program."""
    inventory: list[dict[str, str]] = []
    if not paths.nc_root.is_dir():
        return inventory
    sources = sorted({path.resolve() for pattern in ("*.H", "*.h") for path in paths.nc_root.rglob(pattern)})
    for source in sources:
        relative = source.relative_to(paths.nc_root)
        if len(relative.parts) < 2:
            continue
        process_folder = "/".join(relative.parts[:-1])
        program_file = relative.name
        inventory.append(
            {
                "program_id": f"{process_folder}/{program_file}",
                "process_folder": process_folder,
                "program_file": program_file,
                "source_path": str(source),
            }
        )
    return inventory


def base_record(program: dict[str, str], process_name: str) -> dict[str, object]:
    """Create a blank detail record for one program and process."""
    return {
        "program_id": program["program_id"],
        "process_folder": program["process_folder"],
        "program_file": program["program_file"],
        "process_name": process_name,
        "status": "미착수",
        "source_exists": "N",
        "output_exists": "N",
        "source_path": "",
        "output_path": "",
        "evidence_rows": "",
        "error_count": "",
        "matched_rows": "",
        "unmatched_rows": "",
        "execution_count": "",
        "valid_cycle_count": "",
        "run_minutes_total": "",
        "target_method": "",
        "note": "",
    }


def set_paths(record: dict[str, object], work_root: Path, source: Path | None, output: Path | None) -> None:
    """Attach source and output evidence paths to a progress record."""
    if source is not None:
        record["source_exists"] = "Y"
        record["source_path"] = display_path(source, work_root)
    if output is not None:
        record["output_exists"] = "Y"
        record["output_path"] = display_path(output, work_root)


def read_target_rows(path: Path) -> list[dict[str, str]]:
    """Read program-level machining-time rows when the target file exists."""
    return read_csv(path)[1] if path.is_file() else []


def target_candidates(rows: list[dict[str, str]], program_file: str) -> list[dict[str, str]]:
    """Find target rows by controller program filename."""
    return [row for row in rows if norm(row.get("program_file")) == norm(program_file)]


def mapping_candidates(rows: list[dict[str, str]], program: dict[str, str]) -> list[dict[str, str]]:
    """Find NC-target mapping rows by canonical program ID or process and filename."""
    program_id = norm(program["program_id"])
    exact = [row for row in rows if norm(row.get("program_id")) == program_id]
    if exact:
        return exact
    return [
        row
        for row in rows
        if norm(row.get("process_folder")) == norm(program["process_folder"])
        and norm(row.get("program_file")) == norm(program["program_file"])
    ]


def feature_candidates(rows: list[dict[str, str]], program: dict[str, str]) -> list[dict[str, str]]:
    """Find program Feature rows by canonical program ID."""
    return [row for row in rows if norm(row.get("program_id")) == norm(program["program_id"])]


def build_nc_parse_record(paths: DatasetPaths, program: dict[str, str]) -> dict[str, object]:
    """Check parsed NC files, metadata, and parse errors for one program."""
    record = base_record(program, "NC 파일 파싱")
    source = Path(program["source_path"])
    output_dir = find_program_dir(paths.parsed_nc_root, program["process_folder"], program["program_file"])
    set_paths(record, paths.work_root, source, output_dir)
    if output_dir is None:
        record["note"] = "파싱 결과 폴더 없음"
        return record

    prefix = program["program_file"]
    expected = {
        "blocks": output_dir / f"{prefix}_nc_blocks.csv",
        "events": output_dir / f"{prefix}_nc_events.csv",
        "metadata": output_dir / f"{prefix}_file_metadata.csv",
        "errors": output_dir / f"{prefix}_parse_errors.csv",
    }
    missing = [name for name, path in expected.items() if not path.is_file()]
    metadata_rows = read_csv(expected["metadata"])[1] if expected["metadata"].is_file() else []
    metadata = metadata_rows[0] if metadata_rows else {}
    block_rows = as_number(metadata.get("motion_block_count")) or 0
    event_rows = as_number(metadata.get("event_count")) or 0
    _, error_count = read_row_count(expected["errors"])
    record["evidence_rows"] = int(block_rows + event_rows)
    record["error_count"] = error_count
    record["output_path"] = display_path(output_dir, paths.work_root)
    if missing:
        record["status"] = "진행 중"
        record["note"] = f"누락 파일: {', '.join(missing)}"
    elif error_count:
        record["status"] = "검증 필요"
        record["note"] = f"parse_errors.csv 오류 {error_count}건"
    else:
        record["status"] = "완료"
        record["note"] = f"blocks {block_rows}행, events {event_rows}행"
    return record


def build_cycle_detection_record(paths: DatasetPaths, program: dict[str, str], rows: list[dict[str, str]]) -> dict[str, object]:
    """Check whether runtime samples produced detected cycles for one NC program."""
    record = base_record(program, "프로그램 실행 회차 검출")
    source = paths.runtime_csv_root / "runtime_samples.csv"
    details_path = paths.analysis_root / "validation" / "program_cycle_details.csv"
    set_paths(record, paths.work_root, source if source.is_file() else None, details_path if details_path.is_file() else None)
    candidates = mapping_candidates(rows, program)
    record["evidence_rows"] = len(candidates)
    if not source.is_file() or not details_path.is_file():
        record["note"] = "runtime_samples.csv 또는 program_cycle_details.csv 없음"
        return record
    if not candidates:
        record["status"] = "미매칭"
        record["note"] = "program_id 기준 검출 회차 없음"
        return record
    record["status"] = "완료"
    record["execution_count"] = len(candidates)
    run_seconds = [as_number(row.get("run_seconds")) for row in candidates]
    total_seconds = sum(value for value in run_seconds if value is not None)
    record["run_minutes_total"] = round(total_seconds / 60, 2)
    record["note"] = f"검출 회차 {len(candidates)}건"
    return record


def build_cycle_target_record(paths: DatasetPaths, program: dict[str, str], rows: list[dict[str, str]]) -> dict[str, object]:
    """Check whether one representative cycle Target exists for an NC program."""
    record = base_record(program, "회차 기준 Target 생성")
    source = paths.analysis_root / "validation" / "program_cycle_details.csv"
    path = paths.preprocessing_root / "program_cycle_target.csv"
    set_paths(record, paths.work_root, source if source.is_file() else None, path if path.is_file() else None)
    candidates = mapping_candidates(rows, program)
    record["evidence_rows"] = len(candidates)
    if not path.is_file():
        record["note"] = "program_cycle_target.csv 없음"
        return record
    if not candidates:
        record["status"] = "미매칭"
        record["note"] = "program_id 기준 회차 Target 없음"
        return record
    if len(candidates) > 1:
        record["status"] = "검증 필요"
        record["note"] = f"중복 회차 Target {len(candidates)}개"
    else:
        record["status"] = "완료"
        record["run_minutes_total"] = candidates[0].get("run_minutes_total", "")
        record["valid_cycle_count"] = candidates[0].get("valid_cycle_count", "")
        record["target_method"] = candidates[0].get("target_method", "")
        record["note"] = f"방법={clean(candidates[0].get('target_method'))}, 유효 회차={clean(candidates[0].get('valid_cycle_count'))}"
    return record


def read_telemetry_metrics(path: Path | None) -> dict[str, str]:
    """Read key-value telemetry statistics from a metrics CSV."""
    if path is None or not path.is_file():
        return {}
    _, rows = read_csv(path)
    return {clean(row.get("metric")): clean(row.get("value")) for row in rows if clean(row.get("metric"))}


def build_telemetry_record(paths: DatasetPaths, program: dict[str, str]) -> dict[str, object]:
    """Check NC-to-Telemetry output and matching statistics for one program."""
    record = base_record(program, "NC와 Telemetry 매칭")
    telemetry_root = paths.telemetry_match_root
    output_dir = find_program_dir(telemetry_root, program["process_folder"], program["program_file"])
    source = paths.runtime_csv_root / "machining_telemetry.csv"
    set_paths(record, paths.work_root, source if source.is_file() else None, output_dir)
    if output_dir is None:
        record["note"] = "Telemetry 매칭 폴더 없음"
        return record
    prefix = program["program_file"]
    block_path = output_dir / f"{prefix}_nc_blocks_telemetry_match.csv"
    event_path = output_dir / f"{prefix}_nc_events_telemetry_match.csv"
    stats_path = output_dir / f"{prefix}_telemetry_match_statistics.csv"
    unmatched_path = output_dir / f"{prefix}_unmatched_telemetry.csv"
    metrics = read_telemetry_metrics(stats_path)
    block_rows = as_number(metrics.get("matched_block_rows")) or as_number(metrics.get("block_rows")) or 0
    event_rows = as_number(metrics.get("event_rows")) or 0
    record["evidence_rows"] = int(block_rows + event_rows)
    record["matched_rows"] = metrics.get("matched_telemetry_rows", "")
    record["unmatched_rows"] = metrics.get("unmatched_telemetry_rows", "")
    missing = [
        name
        for name, path in {
            "blocks": block_path,
            "events": event_path,
            "statistics": stats_path,
        }.items()
        if not path.is_file()
    ]
    if missing:
        record["status"] = "진행 중"
        record["note"] = f"누락 파일: {', '.join(missing)}"
        return record
    telemetry_rows = as_number(metrics.get("telemetry_rows"))
    matched_rows = as_number(metrics.get("matched_telemetry_rows"))
    if telemetry_rows is None or matched_rows is None or matched_rows > telemetry_rows:
        record["status"] = "검증 필요"
        record["note"] = "Telemetry 통계값 검증 필요"
    else:
        record["status"] = "완료"
        unmatched = metrics.get("unmatched_telemetry_rows", "0")
        feed_diff = metrics.get("feed_different_ratio", "")
        record["note"] = f"샘플 {metrics.get('telemetry_rows', '')}행, 미매칭 {unmatched}행"
        if feed_diff:
            record["note"] += f", Feed 불일치 비율 {float(feed_diff) * 100:.1f}%"
        if not unmatched_path.is_file():
            record["note"] += "; 미매칭 상세 파일 없음"
    return record


def build_feature_record(paths: DatasetPaths, program: dict[str, str], rows: list[dict[str, str]]) -> dict[str, object]:
    """Check one program's NC feature row."""
    record = base_record(program, "NC 프로그램 Feature 생성")
    path = paths.model1.features_root / f"program_features_{paths.dataset_name}.csv"
    source = paths.parsed_nc_root / program["process_folder"] / Path(program["program_file"]).stem
    set_paths(record, paths.work_root, source if source.is_dir() else None, path if path.is_file() else None)
    candidates = feature_candidates(rows, program)
    record["evidence_rows"] = len(candidates)
    if not path.is_file():
        record["note"] = f"{path.name} 없음"
    elif not candidates:
        record["status"] = "미매칭"
        record["note"] = "program_id 기준 Feature 행 없음"
    elif len(candidates) > 1:
        record["status"] = "검증 필요"
        record["note"] = f"Feature 행 {len(candidates)}개"
    else:
        missing = [key for key in ("nc_line_count", "motion_block_count", "total_move_distance") if not clean(candidates[0].get(key))]
        if missing:
            record["status"] = "검증 필요"
            record["note"] = f"주요 Feature 공란: {', '.join(missing)}"
        else:
            record["status"] = "완료"
    return record


def build_training_record(paths: DatasetPaths, program: dict[str, str], rows: list[dict[str, str]]) -> dict[str, object]:
    """Check whether a program is included in Model 1 training data."""
    record = base_record(program, "Model 1 학습 데이터 연결")
    feature_path = paths.model1.features_root / f"program_features_{paths.dataset_name}.csv"
    target_path = paths.reviewed_target_path
    path = paths.model1.datasets_root / f"model1_training_{paths.dataset_name}.csv"
    candidates = feature_candidates(rows, program)
    source_paths = [feature_path, target_path]
    existing_sources = [display_path(item, paths.work_root) for item in source_paths if item.is_file()]
    record["source_exists"] = "Y" if len(existing_sources) == len(source_paths) else "N"
    record["source_path"] = " | ".join(existing_sources)
    if path.is_file():
        record["output_exists"] = "Y"
        record["output_path"] = display_path(path, paths.work_root)
    record["evidence_rows"] = len(candidates)
    if not path.is_file():
        record["note"] = f"{path.name} 없음"
    elif not candidates:
        record["status"] = "제외"
        record["note"] = "학습 CSV에 없음(Feature 또는 확정 타깃 미연결 가능)"
    elif len(candidates) > 1:
        record["status"] = "검증 필요"
        record["note"] = f"학습 행 {len(candidates)}개"
    elif as_number(candidates[0].get("run_minutes_total")) is None:
        record["status"] = "검증 필요"
        record["note"] = "run_minutes_total 공란 또는 숫자 아님"
    else:
        record["status"] = "완료"
        record["run_minutes_total"] = candidates[0].get("run_minutes_total", "")
    return record


def build_model_record(paths: DatasetPaths, program: dict[str, str], training_rows: list[dict[str, str]]) -> dict[str, object]:
    """Check global Model 1 artifacts and this program's training inclusion."""
    record = base_record(program, "Model 1 학습")
    model_root = latest_run_dir(paths.model1.models_root, paths.dataset_name)
    artifacts = sorted(path for path in model_root.rglob("*") if path.is_file()) if model_root != paths.model1.models_root else []
    training_included = bool(feature_candidates(training_rows, program))
    output = artifacts[0] if artifacts else None
    set_paths(record, paths.work_root, model_root if model_root.is_dir() else None, output)
    record["evidence_rows"] = len(artifacts)
    if not artifacts:
        record["note"] = "Model 1 산출물 없음"
    elif training_included:
        record["status"] = "완료"
        record["note"] = f"모델 산출물 {len(artifacts)}개, 학습 포함"
    else:
        record["status"] = "제외"
        record["note"] = "모델은 있으나 해당 프로그램은 학습 데이터에 없음"
    return record


def build_detail_rows(paths: DatasetPaths) -> list[dict[str, object]]:
    """Build all process-status rows for every source NC program."""
    programs = build_program_inventory(paths)
    cycle_details_path = paths.analysis_root / "validation" / "program_cycle_details.csv"
    cycle_target_path = paths.preprocessing_root / "program_cycle_target.csv"
    features_path = paths.model1.features_root / f"program_features_{paths.dataset_name}.csv"
    training_path = paths.model1.datasets_root / f"model1_training_{paths.dataset_name}.csv"
    cycle_rows = read_target_rows(cycle_details_path)
    cycle_target_rows = read_target_rows(cycle_target_path)
    feature_rows = read_target_rows(features_path)
    training_rows = read_target_rows(training_path)
    detail: list[dict[str, object]] = []
    for program in programs:
        detail.extend(
            [
                build_cycle_detection_record(paths, program, cycle_rows),
                build_cycle_target_record(paths, program, cycle_target_rows),
                build_nc_parse_record(paths, program),
                build_telemetry_record(paths, program),
                build_feature_record(paths, program, feature_rows),
                build_training_record(paths, program, training_rows),
                build_model_record(paths, program, training_rows),
            ]
        )
    return detail


def write_csv(path: Path, fields: list[str], rows: list[dict[str, object]]) -> None:
    """Write UTF-8 CSV output with a stable column order."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def build_summary_rows(detail: list[dict[str, object]]) -> list[dict[str, object]]:
    """Aggregate per-program statuses by process and status."""
    total_programs = len({clean(row.get("program_id")) for row in detail})
    counts: Counter[tuple[str, str]] = Counter(
        (clean(row.get("process_name")), clean(row.get("status"))) for row in detail
    )
    return [
        {
            "process_name": process_name,
            "status": status,
            "program_count": count,
            "ratio_percent": round(count / total_programs * 100, 2) if total_programs else 0,
        }
        for process_name in PROCESSES
        for status, count in sorted(
            ((status, count) for (name, status), count in counts.items() if name == process_name),
            key=lambda item: item[0],
        )
    ]


def aggregate_status(statuses: list[str]) -> str:
    """Collapse many program statuses into one job-level process status."""
    if not statuses:
        return "미착수"
    active = [status for status in statuses if status != "제외"]
    if not active:
        return "제외"
    if all(status == "완료" for status in active):
        return "완료"
    if any(status in {"검증 필요", "미매칭"} for status in active):
        return "검증 필요"
    if any(status == "진행 중" for status in active):
        return "진행 중"
    if all(status == "미착수" for status in active):
        return "미착수"
    return "검증 필요"


def format_job_process_status(statuses: list[str]) -> str:
    """Format one process status with completed and total program counts."""
    status = aggregate_status(statuses)
    total = len(statuses)
    completed = statuses.count("완료")
    excluded = statuses.count("제외")
    suffix = f"완료 {completed}/{total}"
    if excluded:
        suffix += f", 제외 {excluded}"
    return f"{status} ({suffix})"


def build_job_row(paths: DatasetPaths, detail: list[dict[str, object]]) -> dict[str, object]:
    """Create one readable row containing every process status for one job."""
    program_ids = sorted({clean(row.get("program_id")) for row in detail if clean(row.get("program_id"))})
    row: dict[str, object] = {
        "작업번호": paths.dataset_name,
        "NC 프로그램 수": len(program_ids),
        "전체 상태": aggregate_status([clean(item.get("status")) for item in detail]),
    }
    for process_name in PROCESSES:
        statuses = [
            clean(item.get("status"))
            for item in detail
            if clean(item.get("process_name")) == process_name
        ]
        row[process_name] = format_job_process_status(statuses)
    return row


def discover_dataset_names(work_root: Path) -> list[str]:
    """Discover dataset/job folders that contain an NC source directory."""
    data_root = work_root / "data"
    if not data_root.is_dir():
        return []
    return sorted(
        path.name
        for path in data_root.iterdir()
        if path.is_dir() and (path / "nc data").is_dir()
    )


def parse_args() -> argparse.Namespace:
    """Parse dataset and output options."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", help="작업번호/데이터셋명. 예: 26M2270D_F03")
    parser.add_argument("--all-datasets", action="store_true", help="data 폴더의 모든 작업번호를 한 CSV에 집계")
    parser.add_argument("--work-root", type=Path, help="프로젝트 루트. 기본값은 현재 실행 폴더")
    parser.add_argument("--runtime-root", type=Path, help="시계열 가공 Runtime 번들 경로")
    parser.add_argument("--output-dir", type=Path, help="진행 현황 CSV 출력 폴더")
    return parser.parse_args()


def main() -> int:
    """Create one process-status row per dataset/job."""
    args = parse_args()
    work_root = args.work_root or Path.cwd()
    if not (work_root / "data").is_dir() and (Path(__file__).resolve().parents[2] / "data").is_dir():
        work_root = Path(__file__).resolve().parents[2]
    if args.dataset and args.all_datasets:
        print("--dataset과 --all-datasets를 동시에 사용할 수 없습니다.")
        return 1

    dataset_names = [args.dataset] if args.dataset else discover_dataset_names(work_root)
    if not dataset_names:
        print(f"작업번호 폴더를 찾지 못했습니다: {work_root / 'data'}")
        return 1

    progress_root = args.output_dir
    job_rows = []
    for dataset_name in dataset_names:
        runtime_root = args.runtime_root if len(dataset_names) == 1 else None
        paths = get_dataset_paths(dataset_name, work_root, runtime_root)
        progress_root = progress_root or paths.progress_root
        if not paths.nc_root.is_dir():
            print(f"건너뜀: NC 원본 폴더가 없습니다: {paths.nc_root}")
            continue
        detail = build_detail_rows(paths)
        job_rows.append(build_job_row(paths, detail))
        job_dir = progress_root if args.dataset and args.output_dir else progress_root / dataset_name
        write_csv(job_dir / "process_progress_detail.csv", DETAIL_FIELDS, detail)
        write_csv(job_dir / "process_progress_summary.csv", SUMMARY_FIELDS, build_summary_rows(detail))
        write_csv(job_dir / "process_progress_by_job.csv", JOB_FIELDS, [job_rows[-1]])

    if not job_rows:
        print("진행 현황을 만들 수 있는 작업번호가 없습니다.")
        return 1
    output_dir = progress_root if not args.dataset else job_dir
    output_path = output_dir / "process_progress_by_job.csv"
    write_csv(output_path, JOB_FIELDS, job_rows)
    print(f"jobs={len(job_rows)}")
    print(f"output={output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
