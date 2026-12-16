"""Centralize dataset, analysis, and runtime paths for every pipeline stage."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
WORK_ROOT = Path(os.environ.get("TOOLPATH_WORK_ROOT", str(PROJECT_ROOT)))
ANALYSIS_DIR_NAME = os.environ.get("TOOLPATH_ANALYSIS_DIR", "analysis")
DATASET_NAME = os.environ.get("TOOLPATH_DATASET", "26M2270D_F03")
# DATASET_NAME = os.environ.get("TOOLPATH_DATASET", "26M3210D_F03")
# DATASET_NAME = os.environ.get("TOOLPATH_DATASET", "26M3710Z_F03")

DATA_ROOT = WORK_ROOT / "data" / DATASET_NAME
TEST_ROOT = WORK_ROOT / "분석 테스트 데이터" / DATASET_NAME
ANALYSIS_BASE_ROOT = WORK_ROOT / ANALYSIS_DIR_NAME
TARGETS_DIR_NAME = "targets"
REVIEWED_TARGET_PREFIX = "reviewed_program_target_"
MODEL2_DATASET_PREFIX = "model2_training_"
TARGETS_ROOT = ANALYSIS_BASE_ROOT / TARGETS_DIR_NAME
TARGET_REVIEW_ROOT = TARGETS_ROOT / "review"
TARGET_TESTS_ROOT = ANALYSIS_BASE_ROOT / "target_tests"
ANALYSIS_ROOT = ANALYSIS_BASE_ROOT / DATASET_NAME
PREPROCESSING_ROOT = ANALYSIS_ROOT / "preprocessing"
TELEMETRY_MATCH_ROOT = ANALYSIS_ROOT / "nc telemetry match"
FEATURE_ENGINEERING_ROOT = ANALYSIS_ROOT / "feature_engineering"
STATISTICS_ROOT = ANALYSIS_ROOT / "통계"

NC_ROOT = DATA_ROOT / "nc data"
PARSED_NC_ROOT = ANALYSIS_ROOT / "nc data"
MACHINING_ROOT = DATA_ROOT / "시계열 data" / "가공"


def get_reviewed_target_path(analysis_root: Path, dataset_name: str) -> Path:
    """Return the approved machining-time CSV for one work order."""
    return Path(analysis_root) / TARGETS_DIR_NAME / f"{REVIEWED_TARGET_PREFIX}{dataset_name}.csv"


REVIEWED_TARGET_PATH = get_reviewed_target_path(ANALYSIS_BASE_ROOT, DATASET_NAME)


@dataclass(frozen=True)
class ModelPaths:
    """Store one model family's shared Feature, dataset and run folders."""

    root: Path
    features_root: Path
    datasets_root: Path
    models_root: Path


def get_model_paths(analysis_root: Path, model_name: str) -> ModelPaths:
    """Build one model family's shared folders below the analysis root."""
    root = Path(analysis_root) / model_name
    return ModelPaths(
        root=root,
        features_root=root / "features",
        datasets_root=root / "datasets",
        models_root=root / "models",
    )


def require_training_datasets(paths: list[Path]) -> list[Path]:
    """Keep the declared filenames and reject duplicate or missing training files."""
    if not paths:
        raise ValueError("학습 입력 파일 목록이 비어 있습니다.")
    absolute_paths = [path.absolute() for path in paths]
    if len({path.resolve() for path in absolute_paths}) != len(absolute_paths):
        raise ValueError("학습 입력 파일 목록에 중복 경로가 있습니다.")
    missing = [str(path) for path in absolute_paths if not path.is_file()]
    if missing:
        raise FileNotFoundError("학습 입력 파일이 없습니다: " + ", ".join(missing))
    return absolute_paths


MODEL1_PATHS = get_model_paths(ANALYSIS_BASE_ROOT, "model1")
MODEL2_PATHS = get_model_paths(ANALYSIS_BASE_ROOT, "model2")


def get_feature_engineering_root(analysis_root: Path, dataset_name: str) -> Path:
    """Return one work order's engineered-Feature folder below an analysis root."""
    return Path(analysis_root) / dataset_name / "feature_engineering"


@dataclass(frozen=True)
class DatasetPaths:
    """Store all source, analysis, and runtime paths for one dataset."""

    work_root: Path
    dataset_name: str
    data_root: Path
    test_root: Path
    analysis_root: Path
    nc_root: Path
    parsed_nc_root: Path
    machining_root: Path
    runtime_root: Path
    runtime_csv_root: Path
    runtime_json_root: Path
    raw_nc_root: Path | None = None

    @property
    def analysis_base_root(self) -> Path:
        """Return the shared analysis folder containing every work order."""
        return self.analysis_root.parent

    @property
    def reviewed_target_path(self) -> Path:
        """Return the approved machining-time CSV for this work order."""
        return get_reviewed_target_path(self.analysis_base_root, self.dataset_name)

    @property
    def source_nc_root(self) -> Path:
        """Return the original NC source folder."""
        return self.raw_nc_root or self.data_root / "nc data"

    @property
    def nc_structure_manifest(self) -> Path:
        """Return the raw-to-normalized NC path manifest."""
        return self.analysis_root / "validation" / "nc_structure_manifest.csv"

    @property
    def preprocessing_root(self) -> Path:
        """Return this work order's preprocessing output folder."""
        return self.analysis_root / "preprocessing"

    @property
    def telemetry_match_root(self) -> Path:
        """Return this work order's NC/Telemetry match folder."""
        return self.analysis_root / "nc telemetry match"

    @property
    def feature_engineering_root(self) -> Path:
        """Return this work order's engineered-Feature folder."""
        return self.analysis_root / "feature_engineering"

    @property
    def statistics_root(self) -> Path:
        """Return this work order's statistics folder."""
        return self.analysis_root / "통계"

    @property
    def progress_root(self) -> Path:
        """Return the shared process-progress folder."""
        return self.analysis_base_root / "공정 진행 현황"

    @property
    def model1(self) -> ModelPaths:
        """Return shared Model 1 folders."""
        return get_model_paths(self.analysis_base_root, "model1")

    @property
    def model2(self) -> ModelPaths:
        """Return shared Model 2 folders."""
        return get_model_paths(self.analysis_base_root, "model2")

    def analysis_for(self, dataset_name: str) -> Path:
        """Return another work order's analysis folder."""
        return self.analysis_base_root / dataset_name

    def feature_engineering_for(self, dataset_name: str) -> Path:
        """Return another work order's engineered-Feature folder."""
        return self.analysis_for(dataset_name) / "feature_engineering"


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
    analysis_base_root = root / ANALYSIS_DIR_NAME
    analysis_root = analysis_base_root / dataset_name
    raw_nc_root = data_root / "nc data"
    nc_root = raw_nc_root
    parsed_nc_root = analysis_root / "nc data"
    machining_root = data_root / "시계열 data" / "가공"
    if runtime_root is None and dataset_name.casefold() == DATASET_NAME.casefold():
        configured = os.environ.get("TOOLPATH_RUNTIME_BUNDLE")
        if configured:
            runtime_root = Path(configured)
    resolved_runtime = resolve_runtime_root_for(machining_root, dataset_name, runtime_root)
    runtime_csv = resolved_runtime / "csv" if (resolved_runtime / "csv").is_dir() else resolved_runtime
    return DatasetPaths(
        work_root=root,
        dataset_name=dataset_name,
        data_root=data_root,
        test_root=test_root,
        analysis_root=analysis_root,
        nc_root=nc_root,
        parsed_nc_root=parsed_nc_root,
        machining_root=machining_root,
        runtime_root=resolved_runtime,
        runtime_csv_root=runtime_csv,
        runtime_json_root=resolved_runtime / "json",
        raw_nc_root=raw_nc_root,
    )


def resolve_runtime_root() -> Path:
    """Resolve flat or bundled machining telemetry for the active dataset."""
    configured = os.environ.get("TOOLPATH_RUNTIME_BUNDLE")
    return resolve_runtime_root_for(MACHINING_ROOT, DATASET_NAME, Path(configured) if configured else None)


def __getattr__(name: str) -> Path:
    """Resolve legacy runtime defaults only when a script requests them."""
    if name not in {"RUNTIME_ROOT", "RUNTIME_CSV_ROOT", "RUNTIME_JSON_ROOT"}:
        raise AttributeError(name)
    root = resolve_runtime_root()
    if name == "RUNTIME_CSV_ROOT":
        csv_root = root / "csv"
        return csv_root if csv_root.is_dir() else root
    if name == "RUNTIME_JSON_ROOT":
        return root / "json"
    return root
