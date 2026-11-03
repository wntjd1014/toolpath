"""Centralize dataset, analysis, and runtime paths for every pipeline stage."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
WORK_ROOT = Path(os.environ.get("TOOLPATH_WORK_ROOT", str(PROJECT_ROOT)))
DATASET_NAME = os.environ.get("TOOLPATH_DATASET", "26M2270D_F03")
# DATASET_NAME = os.environ.get("TOOLPATH_DATASET", "26M3210D_F03")
# DATASET_NAME = os.environ.get("TOOLPATH_DATASET", "26M3710Z_F03")

DATA_ROOT = WORK_ROOT / "data" / DATASET_NAME
TEST_ROOT = WORK_ROOT / "분석 테스트 데이터" / DATASET_NAME
ANALYSIS_BASE_ROOT = WORK_ROOT / "분석 데이터"
ANALYSIS_ROOT = ANALYSIS_BASE_ROOT / DATASET_NAME
MODEL_ROOT = ANALYSIS_BASE_ROOT / "model1"

NC_ROOT = DATA_ROOT / "nc data"
PARSED_NC_ROOT = ANALYSIS_ROOT / "nc data"
MACHINING_ROOT = DATA_ROOT / "시계열 data" / "가공"


@dataclass(frozen=True)
class DatasetPaths:
    """Store all source, analysis, and runtime paths for one dataset."""

    work_root: Path
    dataset_name: str
    data_root: Path
    test_root: Path
    analysis_root: Path
    model_root: Path
    nc_root: Path
    parsed_nc_root: Path
    machining_root: Path
    runtime_root: Path
    runtime_csv_root: Path
    runtime_json_root: Path


def resolve_runtime_root_for(machining_root: Path, dataset_name: str, override: Path | None = None) -> Path:
    """Resolve a flat or bundled machining runtime folder for a dataset."""
    if override:
        return Path(override)

    if (machining_root / "runtime_program_executions.csv").is_file():
        return machining_root

    candidates = sorted(
        path
        for path in machining_root.glob(f"max3_{dataset_name}_raw_*")
        if path.is_dir()
    ) if machining_root.exists() else []
    if len(candidates) == 1:
        return candidates[0]
    if len(candidates) > 1:
        raise RuntimeError(
            f"Runtime bundle이 여러 개입니다. TOOLPATH_RUNTIME_BUNDLE을 지정하세요: {candidates}"
        )

    fallback = sorted(path for path in machining_root.iterdir() if path.is_dir()) if machining_root.exists() else []
    if len(fallback) == 1:
        return fallback[0]
    return machining_root / f"max3_{dataset_name}_raw"


def get_dataset_paths(dataset_name: str, work_root: Path | None = None, runtime_root: Path | None = None) -> DatasetPaths:
    """Build every pipeline path from one required dataset name."""
    root = Path(work_root) if work_root else WORK_ROOT
    data_root = root / "data" / dataset_name
    test_root = root / "분석 테스트 데이터" / dataset_name
    analysis_root = root / "분석 데이터" / dataset_name
    nc_root = data_root / "nc data"
    parsed_nc_root = analysis_root / "nc data"
    machining_root = data_root / "시계열 data" / "가공"
    resolved_runtime = resolve_runtime_root_for(machining_root, dataset_name, runtime_root)
    runtime_csv = resolved_runtime / "csv" if (resolved_runtime / "csv").is_dir() else resolved_runtime
    return DatasetPaths(
        work_root=root,
        dataset_name=dataset_name,
        data_root=data_root,
        test_root=test_root,
        analysis_root=analysis_root,
        model_root=root / "분석 데이터" / "model1",
        nc_root=nc_root,
        parsed_nc_root=parsed_nc_root,
        machining_root=machining_root,
        runtime_root=resolved_runtime,
        runtime_csv_root=runtime_csv,
        runtime_json_root=resolved_runtime / "json",
    )


def resolve_runtime_root() -> Path:
    """Resolve flat or bundled machining telemetry for the active dataset."""
    configured = os.environ.get("TOOLPATH_RUNTIME_BUNDLE")
    return resolve_runtime_root_for(MACHINING_ROOT, DATASET_NAME, Path(configured) if configured else None)


RUNTIME_ROOT = resolve_runtime_root()
RUNTIME_CSV_ROOT = RUNTIME_ROOT / "csv" if (RUNTIME_ROOT / "csv").is_dir() else RUNTIME_ROOT
RUNTIME_JSON_ROOT = RUNTIME_ROOT / "json"
