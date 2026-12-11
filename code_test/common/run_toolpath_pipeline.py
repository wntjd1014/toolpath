# CMD
# python -B "D:/toolpath/code/common/run_toolpath_pipeline.py" --mode model2-linear

"""Run the NC machining-time pipeline step by step with confirmation prompts.

사용 예:
    python -B "D:/toolpath/code/common/run_toolpath_pipeline.py" --mode model2-linear
    python "D:\\toolpath\\code\\common\\run_toolpath_pipeline.py"
    python "D:\\toolpath\\code\\common\\run_toolpath_pipeline.py" --dataset 26M2270D_F03
    python "D:\\toolpath\\code\\common\\run_toolpath_pipeline.py" --dataset 26M3210D_F03
    python "D:\\toolpath\\code\\common\\run_toolpath_pipeline.py" --dataset 26M3710Z_F03
    python "D:\\toolpath\\code\\common\\run_toolpath_pipeline.py" --dataset 26M4230D_F03

각 과정은 전체 작업번호에 대해 실행 전에 한 번만 Y/N을 묻습니다.
N은 해당 과정의 모든 작업번호를 건너뛰고 다음 과정으로 이동하며,
Q는 전체 실행을 중단합니다. 기존 산출물은 각 기존 코드의 동작에 따라 덮어써질 수 있습니다.

현재 선형 보정 Model 2 학습은 --mode model2-linear로 표준 전처리 산출물을 사용합니다.
model/all 모드의 Model 1 학습은 작업번호별 학습 CSV를 사용합니다.
--dataset을 지정하면 해당 작업번호의 단계만 실행합니다.
--dataset을 생략하면 전체 작업번호를 처리한 후 통합 모델 단계를 한 번만 실행합니다.

운영 예측은 --mode predict --dataset JOB --model2 <pkl> --output <csv>로 실행합니다.
--model1을 지정하면 Model 1 예측도 추가합니다.
--parse-mode csv를 지정하면 상세 파싱 CSV를 임시로 생성한 뒤 다시 읽어 예측합니다.
--workers N은 파일 읽기와 특성 계산에 사용할 CPU 프로세스 수입니다 (기본: 1).
기본 입력은 data/JOB/nc data이며 --nc-root로 바꿀 수 있습니다.
"""

from __future__ import annotations

import argparse
import os
import stat
import subprocess
import sys
import time
from dataclasses import dataclass, replace
from pathlib import Path


CODE_ROOT = Path(__file__).resolve().parents[1]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from common.model_runs import numbered_run_dirs  # noqa: E402
from common.paths import (  # noqa: E402
    ANALYSIS_DIR_NAME, WORK_ROOT, DatasetPaths, get_dataset_paths, get_feature_engineering_root,
    get_model_paths, get_reviewed_target_path,
)


PROCESS_MODES = ("with_process", "without_process")
MODEL_NAMES = ("ridge", "elasticnet", "extra_trees")
TRAINING_FILES = (
    "config.json",
    "metrics.csv",
    "cv_predictions.csv",
    *(f"models/{name}.pkl" for name in MODEL_NAMES),
    "weights/ridge_coefficients.csv",
    "weights/elasticnet_coefficients.csv",
    "weights/extra_trees_importances.csv",
)
VISUALIZATION_FILES = (
    "feature_importance_summary.csv",
    "ridge_coefficients_top20.png",
    "elasticnet_coefficients_top20.png",
    "extra_trees_importance_top20.png",
    "permutation_importance_top20.png",
    "feature_target_correlation_top20.png",
    *(f"{name}_{chart}.png" for name in MODEL_NAMES for chart in ("actual_vs_predicted", "residuals_vs_actual")),
)


@dataclass(frozen=True)
class Stage:
    """Define one executable pipeline stage."""

    name: str
    script: Path
    command: list[str]
    inputs: list[Path]
    outputs: list[Path]
    phase: str = "preprocessing"
    required: bool = False
    scope: str = "dataset"
    also_in_model_mode: bool = False
    output_members: tuple[Path, ...] = ()
    require_new_output: bool = False


def discover_datasets(work_root: Path) -> list[str]:
    """Find work orders containing an NC source folder without reading source files."""
    data_root = work_root / "data"
    if not data_root.is_dir():
        raise FileNotFoundError(f"원본 데이터 루트가 없습니다: {data_root}")
    datasets = sorted(
        path.name for path in data_root.iterdir()
        if path.is_dir() and (path / "nc data").is_dir()
    )
    if not datasets:
        raise ValueError(f"nc data 폴더가 있는 작업번호가 없습니다: {data_root}")
    return datasets


def ask_to_run(stage: Stage, index: int, total: int) -> str:
    """Ask whether the user wants to run, skip, or stop a stage."""
    phase_label = "전처리" if stage.phase == "preprocessing" else "모델링"
    print(f"\n[{index}/{total}] [{phase_label}] {stage.name}")
    print(f"  코드: {stage.script}")
    print("  입력:")
    for path in stage.inputs:
        print(f"    - {path}")
    print("  산출물:")
    for path in stage.outputs:
        print(f"    - {path}")
    if stage.required:
        print("  필수 단계로 자동 실행합니다.")
        return "run"
    answer = input("  실행할까요? [Y=실행 / N=건너뜀 / Q=중단]: ").strip().lower()
    if answer in {"q", "quit", "exit", "중단"}:
        return "stop"
    if answer in {"n", "no", "아니오", "아니"}:
        return "skip"
    return "run"


def build_stages(
    paths: DatasetPaths, cv_mode: str = "kfold", *, work_orders: list[str] | None = None,
) -> list[Stage]:
    """Build the ordered commands and paths from one shared path object."""
    work_root = paths.work_root
    dataset = paths.dataset_name
    code_root = work_root / "code"
    model_archive = code_root / "99_archive" / "model_experiments"
    source_nc_root = paths.source_nc_root
    nc_root = paths.nc_root
    parsed_root = paths.parsed_nc_root
    runtime_csv = paths.runtime_csv_root
    preprocessing_root = paths.preprocessing_root
    analysis_base_root = paths.analysis_base_root
    features_root = paths.model1.features_root
    datasets_root = paths.model1.datasets_root

    if work_orders is None:
        work_orders = discover_datasets(work_root)
    model1_training_inputs = [datasets_root / f"model1_training_{work_order}.csv" for work_order in work_orders]
    validation_root = paths.analysis_root / "validation"
    cycle_details = validation_root / "program_cycle_details.csv"
    cycle_summary = validation_root / "program_cycle_summary.csv"
    cycle_events = validation_root / "program_cycle_events.csv"
    cycle_target = preprocessing_root / "program_cycle_target.csv"
    reviewed_target = paths.reviewed_target_path
    target_review = reviewed_target.parent / "review" / f"target_review_{dataset}.csv"
    cycle_target_audit = preprocessing_root / "program_cycle_target_audit.csv"
    features = features_root / f"program_features_{dataset}.csv"
    training = datasets_root / f"model1_training_{dataset}.csv"
    engineered_features = paths.feature_engineering_root / "nc_engineered_features.csv"
    engineered_missingness = paths.feature_engineering_root / "nc_engineered_feature_missingness.csv"
    engineered_missing_detail = paths.feature_engineering_root / "nc_engineered_feature_missing_detail.csv"
    model1_single_run = paths.model1.models_root / "standard" / "by_work_order" / dataset / "kfold" / "run_N"
    model1_global_run = paths.model1.models_root / "standard" / "global" / cv_mode / "run_N"
    model1_training_members = (
        Path("process_mode_metrics.csv"),
        *(Path(mode) / name for mode in PROCESS_MODES for name in TRAINING_FILES),
    )
    model1_visualization_members = tuple(Path(mode) / name for mode in PROCESS_MODES for name in VISUALIZATION_FILES)

    return [
        Stage(
            "원본 NC 경로 목록 생성",
            code_root / "01_nc" / "normalize_nc_structure.py",
            [
                sys.executable,
                str(code_root / "01_nc" / "normalize_nc_structure.py"),
                "--source",
                str(source_nc_root),
                "--manifest",
                str(paths.nc_structure_manifest),
            ],
            [source_nc_root],
            [paths.nc_structure_manifest],
            required=True,
        ),
        Stage(
            "원천 데이터 사전 검증",
            code_root / "02_validate" / "validate_source_data.py",
            [
                sys.executable,
                str(code_root / "02_validate" / "validate_source_data.py"),
                dataset,
                "--work-root",
                str(work_root),
                "--runtime-root",
                str(paths.runtime_root),
            ],
            [paths.data_root],
            [
                validation_root / "source_validation_summary.csv",
                validation_root / "source_validation_issues.csv",
            ],
            required=True,
        ),
        Stage(
            "프로그램 실행 회차 검출",
            code_root / "02_validate" / "detect_program_cycles.py",
            [
                sys.executable,
                str(code_root / "02_validate" / "detect_program_cycles.py"),
                "--dataset",
                dataset,
                "--runtime-root",
                str(paths.runtime_root),
            ],
            [nc_root, runtime_csv / "runtime_samples.csv", runtime_csv / "runtime_program_executions.csv"],
            [cycle_details, cycle_summary, cycle_events],
        ),
        Stage(
            "회차 기준 Target 생성",
            code_root / "03_build" / "build_cycle_target.py",
            [
                sys.executable,
                str(code_root / "03_build" / "build_cycle_target.py"),
                "--dataset",
                dataset,
                "--target-rule",
                "first",
            ],
            [cycle_details, nc_root],
            [cycle_target, cycle_target_audit],
        ),
        Stage(
            "확정 Target 생성",
            code_root / "03_build" / "build_automatic_target_review.py",
            [
                sys.executable,
                str(code_root / "03_build" / "build_automatic_target_review.py"),
                "--project-root",
                str(work_root),
                "--cycle-root",
                str(analysis_base_root),
                "--work-order",
                dataset,
                "--output-dir",
                str(target_review.parent),
                "--target-output-dir",
                str(reviewed_target.parent),
                "--overwrite",
            ],
            [cycle_details, cycle_events, runtime_csv / "runtime_samples.csv", nc_root],
            [reviewed_target, target_review],
            required=True,
        ),
        Stage(
            "NC 파일 파싱",
            code_root / "01_nc" / "nc_parse_structured.py",
            [sys.executable, str(code_root / "01_nc" / "nc_parse_structured.py"), str(nc_root), str(parsed_root)],
            [nc_root],
            [parsed_root / "_관리" / "nc_parsing_statistics.csv"],
        ),
        Stage(
            "NC 파싱 결과 검증",
            code_root / "02_validate" / "validate_nc_parsing.py",
            [
                sys.executable, str(code_root / "02_validate" / "validate_nc_parsing.py"),
                str(nc_root), str(parsed_root), "--output", str(validation_root / "nc_parsing_validation.csv"),
            ],
            [nc_root, parsed_root],
            [validation_root / "nc_parsing_validation.csv"],
            required=True,
        ),
        Stage(
            "NC와 Telemetry 매칭",
            code_root / "03_build" / "build_nc_telemetry_match.py",
            [
                sys.executable,
                str(code_root / "03_build" / "build_nc_telemetry_match.py"),
                "--nc-root",
                str(parsed_root),
                "--source-nc-root",
                str(nc_root),
                "--telemetry",
                str(runtime_csv / "machining_telemetry.csv"),
                "--output-root",
                str(paths.telemetry_match_root),
                "--cycle-details",
                str(cycle_details),
                "--nc-row-source",
                "raw",
            ],
            [nc_root, parsed_root, runtime_csv / "machining_telemetry.csv", cycle_details],
            [paths.telemetry_match_root / "_관리" / "telemetry_match_statistics.csv"],
        ),
        Stage(
            "NC 프로그램 Feature 생성",
            code_root / "03_build" / "build_program_features.py",
            [
                sys.executable,
                str(code_root / "03_build" / "build_program_features.py"),
                "--input-root",
                str(parsed_root),
                "--output",
                str(features),
                "--engineered-output",
                str(engineered_features),
            ],
            [parsed_root],
            [features, engineered_features, engineered_missingness, engineered_missing_detail],
        ),
        Stage(
            "Model 1 학습 데이터 생성",
            code_root / "03_build" / "build_training_dataset.py",
            [
                sys.executable,
                str(code_root / "03_build" / "build_training_dataset.py"),
                "--features",
                str(features),
                "--target",
                str(reviewed_target),
                "--output",
                str(training),
                "--target-column",
                "run_minutes_total",
            ],
            [features, reviewed_target],
            [training],
        ),
        Stage(
            "Feature 및 학습 데이터 통계 생성",
            code_root / "03_build" / "build_preprocessing_statistics.py",
            [
                sys.executable,
                str(code_root / "03_build" / "build_preprocessing_statistics.py"),
                "--dataset",
                dataset,
                "--output-dir",
                str(paths.statistics_root),
                "--training-target",
                str(reviewed_target),
            ],
            [parsed_root, cycle_details, cycle_target, cycle_target_audit, features, training, reviewed_target],
            [paths.statistics_root / "전처리_요약통계.csv", paths.statistics_root / "공정별_요약통계.csv"],
        ),
        Stage(
            "전처리 결과 검증",
            code_root / "02_validate" / "validate_preprocessing_data.py",
            [
                sys.executable,
                str(code_root / "02_validate" / "validate_preprocessing_data.py"),
                dataset,
                "--work-root",
                str(work_root),
                "--target",
                str(reviewed_target),
            ],
            [training, reviewed_target],
            [
                validation_root / "preprocessing_validation_summary.csv",
                validation_root / "preprocessing_validation_issues.csv",
                validation_root / "feature_quality.csv",
                validation_root / "program_time_outlier_candidates.csv",
                validation_root / "program_time_ratio_candidates.csv",
            ],
            required=True,
            also_in_model_mode=True,
        ),
        Stage(
            "Model 1 입력 데이터셋 학습",
            code_root / "05_model/model1" / "train_model1.py",
            [
                sys.executable,
                str(code_root / "05_model/model1" / "train_model1.py"),
                "--dataset",
                str(training),
                "--target-column",
                "run_minutes_total",
            ],
            [training],
            [model1_single_run],
            phase="model",
            output_members=model1_training_members,
            require_new_output=True,
        ),
        Stage(
            "Model 1 입력 데이터셋 시각화",
            model_archive / "visualize_model1.py",
            [
                sys.executable,
                str(model_archive / "visualize_model1.py"),
                "--dataset",
                str(training),
            ],
            [training, paths.model1.models_root],
            [model1_single_run / "visualizations"],
            phase="model",
            output_members=model1_visualization_members,
        ),
        Stage(
            "Model 1 전체 학습",
            code_root / "05_model/model1" / "train_model1.py",
            [
                sys.executable,
                str(code_root / "05_model/model1" / "train_model1.py"),
                "--analysis-root",
                str(analysis_base_root),
                "--datasets",
                *(str(path) for path in model1_training_inputs),
                "--target-column",
                "run_minutes_total",
                "--cv-mode",
                cv_mode,
            ],
            model1_training_inputs,
            [model1_global_run],
            phase="model",
            scope="global",
            output_members=model1_training_members,
            require_new_output=True,
        ),
        Stage(
            "Model 1 전체 시각화",
            model_archive / "visualize_model1.py",
            [
                sys.executable,
                str(model_archive / "visualize_model1.py"),
                "--analysis-root",
                str(analysis_base_root),
                "--cv-mode",
                cv_mode,
            ],
            [model1_global_run],
            [model1_global_run / "visualizations"],
            phase="model",
            scope="global",
            output_members=model1_visualization_members,
        ),
    ]


def build_linear_model2_stages(work_root: Path) -> list[Stage]:
    """Build the reviewed Model 2 dataset and train it from current analysis outputs."""
    from common.model2_training import LINEAR_MODEL_NAME, linear_run_root_for, reviewed_model2_root

    work_orders = discover_datasets(work_root)
    analysis_root = work_root / ANALYSIS_DIR_NAME
    model1_root = get_model_paths(analysis_root, "model1").datasets_root
    reviewed_root = reviewed_model2_root(analysis_root)
    dataset_names = [f"model1_training_{job}.csv" for job in work_orders]
    datasets = [reviewed_root / "nc_engineered" / name for name in dataset_names]
    targets = [get_reviewed_target_path(analysis_root, job) for job in work_orders]
    build_script = work_root / "code" / "03_build" / "build_model2_training_dataset.py"
    train_script = work_root / "code" / "05_model" / "model2" / "train_model2_linear_residual.py"
    prepare = Stage(
        "Model 2 학습 데이터 생성",
        build_script,
        [sys.executable, "-B", str(build_script), "--mode", "reviewed-nc",
         "--analysis-root", str(analysis_root), "--target-root", str(targets[0].parent),
         "--output-root", str(reviewed_root), "--work-orders", *work_orders],
        [*targets, *(model1_root / name for name in dataset_names),
         *(get_feature_engineering_root(analysis_root, job) / "nc_engineered_features.csv" for job in work_orders)],
        datasets,
        phase="model",
        scope="global",
    )
    train = Stage(
        "Model 2 선형 보정 + ExtraTrees 통합 학습",
        train_script,
        [sys.executable, "-B", str(train_script), "--analysis-root", str(analysis_root),
         "--datasets", *(str(path) for path in datasets)],
        [*datasets, *(analysis_root / job / "nc data" for job in work_orders)],
        [linear_run_root_for(work_root) / "run_N"],
        phase="model",
        scope="global",
        output_members=(
            Path("config.json"), Path("metrics.csv"), Path("cv_predictions.csv"),
            Path("model2_performance_metrics.json"),
            *(Path(f"{LINEAR_MODEL_NAME}_{mode}.pkl") for mode in PROCESS_MODES),
        ),
        require_new_output=True,
    )
    return [prepare, train]


def run_linear_model2_stage(work_root: Path) -> int:
    """Run reviewed dataset generation before training."""
    try:
        stages = build_linear_model2_stages(work_root)
        environment = os.environ.copy()
        environment["TOOLPATH_WORK_ROOT"] = str(work_root.resolve())
        for index, stage in enumerate(stages, 1):
            action = ask_to_run(stage, index, len(stages))
            if action == "stop":
                return 130
            if action == "skip":
                return 0
            if run_stage(stage, index, len(stages), environment) != "completed":
                return 1
        return 0
    except (OSError, ValueError) as error:
        print(error)
        return 1
    except KeyboardInterrupt:
        print("\n사용자 요청으로 실행을 중단했습니다.")
        return 130


def matching_paths(path: Path) -> list[Path]:
    """Resolve an exact path or an output path containing a numbered run folder."""
    for index, part in enumerate(path.parts):
        if part.endswith("_N"):
            runs = numbered_run_dirs(Path(*path.parts[:index]), part[:-2])
            candidates = [run.joinpath(*path.parts[index + 1:]) for _, run in runs]
            return [candidate for candidate in candidates if candidate.exists()]
    return [path] if path.exists() else []


def missing_paths(paths: list[Path]) -> list[Path]:
    """Return paths with no existing match."""
    return [path for path in paths if not matching_paths(path)]


def file_stamp(path: Path) -> tuple[int, int, int, int] | None:
    """Read a file's identity and modification metadata for freshness checks."""
    try:
        info = path.stat()
    except FileNotFoundError:
        return None
    if not stat.S_ISREG(info.st_mode) or info.st_size == 0:
        return None
    return info.st_mtime_ns, info.st_ctime_ns, info.st_size, info.st_ino


def output_snapshot(stage: Stage) -> dict:
    """Record each matching output and its required files by run folder."""
    return {
        output: {
            path: tuple(file_stamp(path / member) for member in stage.output_members)
            if stage.output_members else (file_stamp(path),)
            for path in matching_paths(output)
        }
        for output in stage.outputs
    }


def updated_outputs(stage: Stage, before: dict, after: dict) -> list[Path]:
    """Return declared outputs refreshed together within one matching path."""
    updated = []
    for output, matches in after.items():
        for path, stamps in matches.items():
            if None in stamps:
                continue
            previous = before[output].get(path)
            if previous is None or (
                not stage.require_new_output
                and all(old != new for old, new in zip(previous, stamps))
            ):
                updated.append(output)
                break
    return updated


def outputs_complete(snapshot: dict) -> bool:
    """Check that every declared output has a complete set of files."""
    return all(
        any(None not in stamps for stamps in matches.values())
        for matches in snapshot.values()
    )


def run_stage(stage: Stage, index: int, total: int, environment: dict[str, str]) -> str:
    """Execute one approved work-order stage and verify its declared outputs."""
    if not stage.script.is_file():
        print(f"  오류: 코드 파일이 없습니다: {stage.script}")
        return "failed"

    before = output_snapshot(stage)
    missing = missing_paths(stage.inputs)
    if missing:
        print("  오류: 입력 경로가 없습니다:")
        for path in missing:
            print(f"    - {path}")
        return "failed"

    started = time.perf_counter()
    print("  실행 시작")
    result = subprocess.run(stage.command, cwd=CODE_ROOT.parent, env=environment)
    if result.returncode != 0:
        elapsed = time.perf_counter() - started
        print(f"  실패: return code={result.returncode}, 경과={elapsed:.1f}초")
        return "failed"
    elapsed = time.perf_counter() - started
    after = output_snapshot(stage)
    updated = set(updated_outputs(stage, before, after))
    incomplete = [path for path in stage.outputs if path not in updated]
    if incomplete:
        print("  실패: 이번 실행의 산출물이 없거나 일부 필수 파일이 갱신되지 않았습니다:")
        for path in incomplete:
            print(f"    - {path}")
        return "failed"
    print(f"  완료: 경과={elapsed:.1f}초")
    return "completed"


def build_execution_plan(
    paths_list: list[DatasetPaths], mode: str, cv_mode: str, *, include_global: bool = True,
) -> list[tuple[DatasetPaths, Stage]]:
    """Group per-job stages and optionally schedule the integrated stages once."""
    stage_groups: dict[str, list[tuple[DatasetPaths, Stage]]] = {}
    global_stages = []
    work_orders = [paths.dataset_name for paths in paths_list]
    for paths in paths_list:
        for stage in build_stages(paths, cv_mode, work_orders=work_orders):
            if mode != "all" and stage.phase != mode and not (mode == "model" and stage.also_in_model_mode):
                continue
            if stage.scope == "global":
                if include_global and paths is paths_list[0]:
                    global_stages.append((paths, stage))
            else:
                stage_groups.setdefault(stage.name, []).append((paths, stage))
    return [item for group in stage_groups.values() for item in group] + global_stages


def parse_args() -> argparse.Namespace:
    """Parse command-line options for the pipeline runner."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-root", type=Path, help="프로젝트 루트. 기본값은 paths.py의 WORK_ROOT")
    parser.add_argument("--dataset", help="단일 작업번호만 실행. 생략하면 전체 작업번호와 통합 모델 처리")
    parser.add_argument("--runtime-root", type=Path, help="시계열 data/가공의 특정 번들 경로")
    parser.add_argument(
        "--mode",
        choices=("preprocessing", "model", "all", "model2-linear", "predict"),
        help="실행 범위. 생략하면 실행 시 선택",
    )
    parser.add_argument("--nc-root", type=Path, help="predict 모드의 원본 NC 폴더")
    parser.add_argument("--model1", type=Path, help="Model 1 예측을 추가할 때 지정하는 학습 모델 파일")
    parser.add_argument("--model2", type=Path, help="predict 모드의 학습된 Model 2 파일")
    parser.add_argument("--output", type=Path, help="predict 모드의 새 예측 CSV 경로")
    parser.add_argument("--parse-mode", choices=("direct", "csv"), help="predict 모드의 파싱 방식 (기본: direct)")
    parser.add_argument("--workers", type=int, help="predict 모드의 특성 계산 프로세스 수 (기본: 1)")
    args = parser.parse_args()
    if args.mode == "predict":
        missing = [flag for flag in ("dataset", "model2", "output") if not getattr(args, flag)]
        if missing:
            parser.error("predict 모드에 필요한 옵션: " + ", ".join(f"--{flag}" for flag in missing))
        if args.runtime_root is not None:
            parser.error("predict 모드에서는 --runtime-root를 사용하지 않습니다.")
        if args.workers is not None and args.workers < 1:
            parser.error("--workers는 1 이상이어야 합니다.")
    elif any(getattr(args, flag) is not None for flag in ("nc_root", "model1", "model2", "output", "parse_mode", "workers")):
        parser.error("--nc-root, --model1, --model2, --output, --parse-mode, --workers는 --mode predict에서 사용하세요.")
    if args.runtime_root and not args.dataset:
        parser.error("--runtime-root는 --dataset으로 작업번호를 지정한 경우에만 사용하세요.")
    return args


def run_prediction(args, work_root: Path) -> int:
    """Run the requested fitted models without prompts and report total wall-clock time."""
    started = time.perf_counter()
    try:
        nc_root = args.nc_root or (work_root / "data" / args.dataset / "nc data")
        output = args.output.resolve()
        command = [
            sys.executable, "-B", str(CODE_ROOT / "05_model" / "predict_nc_times.py"),
            "--work-order", args.dataset, "--nc-root", str(nc_root.resolve()),
            "--model2", str(args.model2.resolve()),
            "--output", str(output),
        ]
        if args.model1 is not None:
            command.extend(("--model1", str(args.model1.resolve())))
        if args.parse_mode is not None:
            command.extend(("--parse-mode", args.parse_mode))
        if args.workers is not None:
            command.extend(("--workers", str(args.workers)))
        result = subprocess.run(command, stdin=subprocess.DEVNULL)
        if result.returncode != 0:
            print(f"예측 실패 (종료 코드 {result.returncode})", file=sys.stderr)
            return result.returncode
        if not output.is_file() or output.stat().st_size == 0:
            print(f"예측 결과 CSV를 확인할 수 없습니다: {output}", file=sys.stderr)
            return 1
        return 0
    except OSError as error:
        print(f"예측 실패: {error}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("예측이 중단되었습니다.", file=sys.stderr)
        return 130
    finally:
        print(f"전체 실행 시간: {time.perf_counter() - started:.2f}초", flush=True)


def choose_mode() -> str:
    """Ask the user to select preprocessing, modeling, all stages, or quit."""
    options = {
        "1": "preprocessing",
        "2": "model",
        "3": "all",
        "4": "model2-linear",
        "preprocessing": "preprocessing",
        "model": "model",
        "all": "all",
        "model2-linear": "model2-linear",
    }
    while True:
        print("\n실행 범위 선택")
        print("  1. 전처리")
        print("  2. Model 1 학습 및 시각화")
        print("  3. 전처리 + Model 1")
        print("  4. 최신 Model 2 통합 학습 (현재 전처리 결과)")
        print("  Q. 종료")
        answer = input("선택: ").strip().lower()
        if answer in {"q", "quit", "exit", "종료"}:
            return "quit"
        if answer in options:
            return options[answer]
        print("1, 2, 3, 4 또는 Q를 입력하세요.")


def choose_cv_mode() -> str:
    """Ask how to split work orders for combined-model validation."""
    options = {
        "1": "kfold",
        "2": "group-kfold",
        "kfold": "kfold",
        "group-kfold": "group-kfold",
    }
    while True:
        print("\n전체 작업번호 통합 학습의 검증 방식 선택")
        print("  1. K-Fold: 프로그램 행을 무작위로 분할")
        print("  2. GroupKFold: 작업번호 단위로 분리")
        print("  단일 작업번호 학습은 K-Fold를 사용합니다.")
        answer = input("선택 [1/2/Q]: ").strip().lower()
        if answer in {"q", "quit", "exit", "종료"}:
            return "quit"
        if answer in options:
            return options[answer]
        print("1, 2 또는 Q를 입력하세요.")


def main() -> int:
    """Run each available pipeline stage after user confirmation."""
    args = parse_args()
    work_root = (args.work_root or WORK_ROOT).resolve()
    if args.mode == "predict":
        return run_prediction(args, work_root)
    mode = args.mode or choose_mode()
    if mode == "quit":
        print("실행을 종료했습니다.")
        return 0
    if mode == "model2-linear":
        if args.dataset or args.runtime_root:
            print("최신 Model 2는 현재 작업번호 전체를 학습합니다. --dataset과 --runtime-root를 생략하세요.")
            return 1
        return run_linear_model2_stage(work_root)

    try:
        datasets = [args.dataset] if args.dataset else discover_datasets(work_root)
        runtime_root = args.runtime_root.resolve() if args.runtime_root else None
        paths_list = [get_dataset_paths(dataset, work_root, runtime_root) for dataset in datasets]
        for paths in paths_list:
            if not paths.data_root.is_dir():
                raise FileNotFoundError(f"원본 데이터 폴더가 없습니다: {paths.data_root}")
    except (FileNotFoundError, ValueError, RuntimeError) as error:
        print(error)
        return 1

    include_global = not args.dataset
    cv_mode = "kfold"
    if include_global and mode in {"model", "all"}:
        cv_mode = choose_cv_mode()
        if cv_mode == "quit":
            print("실행을 종료했습니다.")
            return 0
    plan = build_execution_plan(paths_list, mode, cv_mode, include_global=include_global)
    assert plan and all(stage.command for _, stage in plan), "Pipeline stage definition is empty"
    process_numbers = {
        name: index
        for index, name in enumerate(dict.fromkeys(stage.name for _, stage in plan), 1)
    }

    print(f"작업번호 ({len(datasets)}개): {', '.join(datasets)}")
    print(f"작업 루트: {work_root}")
    print(f"실행 범위: {mode}")
    if mode in {"model", "all"}:
        if include_global:
            print(f"전체 학습 검증 방식: {cv_mode}")
        else:
            print("단일 작업번호 학습 검증 방식: K-Fold")

    completed = 0
    skipped = 0
    failed = 0
    process_actions = {}
    try:
        previous_context = None
        for paths, stage in plan:
            if stage.name not in process_actions:
                group = [(item_paths, item) for item_paths, item in plan if item.name == stage.name]
                print("\n과정 대상: " + (
                    "전체 작업번호 통합" if stage.scope == "global"
                    else ", ".join(item_paths.dataset_name for item_paths, _ in group)
                ))
                group_stage = replace(
                    stage,
                    inputs=list(dict.fromkeys(path for _, item in group for path in item.inputs)),
                    outputs=list(dict.fromkeys(path for _, item in group for path in item.outputs)),
                )
                process_actions[stage.name] = ask_to_run(
                    group_stage, process_numbers[stage.name], len(process_numbers)
                )
            action = process_actions[stage.name]
            if action == "stop":
                raise KeyboardInterrupt
            if action == "skip":
                skipped += 1
                context = "전체 작업번호 통합" if stage.scope == "global" else paths.dataset_name
                complete = outputs_complete(output_snapshot(stage))
                detail = "기존 산출물 있음 (갱신 확인 생략)" if complete else "기존 필수 산출물 일부 또는 전부 없음"
                print(f"  건너뜀 [{context}] {stage.name}: {detail}")
                continue
            context = "전체 작업번호 통합" if stage.scope == "global" else paths.dataset_name
            if context != previous_context:
                print(f"\n대상: {context}")
                previous_context = context
            environment = os.environ.copy()
            environment["TOOLPATH_DATASET"] = paths.dataset_name
            environment["TOOLPATH_WORK_ROOT"] = str(paths.work_root)
            environment["TOOLPATH_RUNTIME_BUNDLE"] = str(paths.runtime_root)
            result = run_stage(stage, process_numbers[stage.name], len(process_numbers), environment)
            if result == "completed":
                completed += 1
                continue
            if result == "skipped":
                skipped += 1
                continue
            failed += 1
            if stage.required:
                print("  필수 단계 실패로 파이프라인을 중단합니다.")
                break
            answer = input("  실패한 단계 이후에도 계속할까요? [Y=계속 / N=중단]: ").strip().lower()
            if answer not in {"y", "yes", "예", "ㅇ"}:
                break
    except KeyboardInterrupt:
        print("\n사용자 요청으로 실행을 중단했습니다.")
        return 130

    print(f"\n실행 요약: 완료={completed}, 건너뜀={skipped}, 실패={failed}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
