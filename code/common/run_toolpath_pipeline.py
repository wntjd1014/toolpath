"""Run the NC machining-time pipeline step by step with confirmation prompts.

사용 예:
    python "C:\\Users\\admin\\Desktop\\toolpath\\code\\common\\run_toolpath_pipeline.py" --dataset 26M2270D_F03
    python "C:\\Users\\admin\\Desktop\\toolpath\\code\\common\\run_toolpath_pipeline.py" --dataset 26M3210D_F03
    python "C:\\Users\\admin\\Desktop\\toolpath\\code\\common\\run_toolpath_pipeline.py" --dataset 26M3710Z_F03

각 단계는 실행 전에 Y/N을 묻습니다. N은 해당 단계만 건너뛰고 다음 단계로 이동하며,
Q는 전체 실행을 중단합니다. 기존 산출물은 각 기존 코드의 동작에 따라 덮어써질 수 있습니다.

Model 2 데이터셋 생성과 학습 단계는 준비된 전체 작업번호를 통합합니다. 따라서 각 작업번호의
Model 1 학습 CSV와 acceleration_features.csv를 먼저 생성해야 합니다.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path


CODE_ROOT = Path(__file__).resolve().parents[1]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from common.paths import DatasetPaths, get_dataset_paths  # noqa: E402


@dataclass(frozen=True)
class Stage:
    """Define one executable pipeline stage."""

    name: str
    script: Path
    command: list[str]
    inputs: list[Path]
    outputs: list[Path]
    phase: str = "preprocessing"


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
    answer = input("  실행할까요? [Y=실행 / N=건너뜀 / Q=중단]: ").strip().lower()
    if answer in {"q", "quit", "exit", "중단"}:
        return "stop"
    if answer in {"n", "no", "아니오", "아니"}:
        return "skip"
    return "run"


def build_stages(paths: DatasetPaths, cv_mode: str = "kfold") -> list[Stage]:
    """Build the ordered commands and paths from one shared path object."""
    work_root = paths.work_root
    dataset = paths.dataset_name
    code_root = work_root / "code"
    nc_root = paths.nc_root
    parsed_root = paths.parsed_nc_root
    analysis_root = paths.analysis_root
    runtime_csv = paths.runtime_csv_root
    preprocessing_root = analysis_root / "preprocessing"
    analysis_base_root = work_root / "분석 데이터"
    features_root = paths.model_root / "features"
    datasets_root = paths.model_root / "datasets"
    model2_datasets_root = analysis_base_root / "model2" / "datasets"

    work_orders = sorted(
        path.name
        for path in (work_root / "data").iterdir()
        if path.is_dir() and any(path.rglob("compact_results.json"))
    )
    model1_training_inputs = [datasets_root / f"model1_training_{work_order}.csv" for work_order in work_orders]
    acceleration_inputs = [
        analysis_base_root / work_order / "feature_engineering" / "acceleration_features.csv"
        for work_order in work_orders
    ]

    target = preprocessing_root / "program_machining_time.csv"
    target_with_process = preprocessing_root / "program_machining_time_with_process.csv"
    features = features_root / f"program_features_{dataset}.csv"
    training = datasets_root / f"model1_training_{dataset}.csv"

    return [
        Stage(
            "NC 파일 파싱",
            code_root / "01_parse" / "nc_parse_structured.py",
            [sys.executable, str(code_root / "01_parse" / "nc_parse_structured.py"), str(nc_root), str(parsed_root)],
            [nc_root],
            [parsed_root / "_관리" / "nc_parsing_statistics.csv"],
        ),
        Stage(
            "프로그램별 가공시간 산출",
            code_root / "02_target" / "build_program_machining_time.py",
            [
                sys.executable,
                str(code_root / "02_target" / "build_program_machining_time.py"),
                "--source",
                str(runtime_csv / "runtime_program_executions.csv"),
                "--output",
                str(target),
            ],
            [runtime_csv / "runtime_program_executions.csv"],
            [target],
        ),
        Stage(
            "NC 파일과 요약 파일 매칭",
            code_root / "03_matching" / "build_nc_tool_db_match.py",
            [
                sys.executable,
                str(code_root / "03_matching" / "build_nc_tool_db_match.py"),
                "--source-root",
                str(nc_root),
                "--output",
                str(parsed_root / "_관리" / "nc_tool_db_match.csv"),
            ],
            [nc_root],
            [parsed_root / "_관리" / "nc_tool_db_match.csv"],
        ),
        Stage(
            "NC와 가공시간 매칭",
            code_root / "02_target" / "build_target_with_process.py",
            [
                sys.executable,
                str(code_root / "02_target" / "build_target_with_process.py"),
                "--input",
                str(target),
                "--output",
                str(target_with_process),
                "--issues-output",
                str(preprocessing_root / "program_mapping_issues.csv"),
                "--source-root",
                str(nc_root),
                "--executions-source",
                str(runtime_csv / "runtime_program_executions.csv"),
            ],
            [target, nc_root, runtime_csv / "runtime_program_executions.csv"],
            [target_with_process, preprocessing_root / "program_mapping_issues.csv"],
        ),
        Stage(
            "NC와 Telemetry 매칭",
            code_root / "03_matching" / "build_nc_telemetry_match.py",
            [
                sys.executable,
                str(code_root / "03_matching" / "build_nc_telemetry_match.py"),
                "--nc-root",
                str(parsed_root),
                "--telemetry",
                str(runtime_csv / "machining_telemetry.csv"),
                "--output-root",
                str(analysis_root / "nc telemetry match"),
                "--target-mapping",
                str(target_with_process),
                "--nc-row-source",
                "raw",
            ],
            [parsed_root, runtime_csv / "machining_telemetry.csv", target_with_process],
            [analysis_root / "nc telemetry match" / "_관리" / "telemetry_match_statistics.csv"],
        ),
        Stage(
            "NC 프로그램 Feature 생성",
            code_root / "04_features" / "build_program_features.py",
            [
                sys.executable,
                str(code_root / "04_features" / "build_program_features.py"),
                "--input-root",
                str(parsed_root),
                "--output",
                str(features),
            ],
            [parsed_root],
            [features],
        ),
        Stage(
            "가감속 Feature 생성",
            code_root / "06_feature_engineering" / "build_acceleration_features.py",
            [
                sys.executable,
                str(code_root / "06_feature_engineering" / "build_acceleration_features.py"),
                "--dataset",
                dataset,
                "--output",
                str(analysis_root / "feature_engineering" / "acceleration_features.csv"),
            ],
            [paths.data_root / "가감속 계산 data"],
            [analysis_root / "feature_engineering" / "acceleration_features.csv"],
        ),
        Stage(
            "Model 1 학습 데이터 생성",
            code_root / "04_features" / "build_training_dataset.py",
            [
                sys.executable,
                str(code_root / "04_features" / "build_training_dataset.py"),
                "--features",
                str(features),
                "--target",
                str(target_with_process),
                "--output",
                str(training),
                "--target-column",
                "run_minutes_total",
                "--min-clean-executions",
                "0",
            ],
            [features, target_with_process],
            [training],
        ),
        Stage(
            "Feature 및 학습 데이터 통계 생성",
            code_root / "04_features" / "build_preprocessing_statistics.py",
            [
                sys.executable,
                str(code_root / "04_features" / "build_preprocessing_statistics.py"),
                "--dataset",
                dataset,
                "--output-dir",
                str(analysis_root / "통계"),
            ],
            [parsed_root, target_with_process, features, training],
            [analysis_root / "통계" / "전처리_요약통계.csv", analysis_root / "통계" / "공정별_요약통계.csv"],
        ),
        Stage(
            "Model 1 입력 데이터셋 학습",
            code_root / "05_model" / "train_model1.py",
            [
                sys.executable,
                str(code_root / "05_model" / "train_model1.py"),
                "--dataset",
                str(training),
                "--target-column",
                "run_minutes_total",
            ],
            [training],
            [analysis_base_root / "model1" / "models" / f"{dataset}_N"],
            phase="model",
        ),
        Stage(
            "Model 1 입력 데이터셋 시각화",
            code_root / "05_model" / "visualize_model1.py",
            [
                sys.executable,
                str(code_root / "05_model" / "visualize_model1.py"),
                "--dataset",
                str(training),
            ],
            [training, analysis_base_root / "model1" / "models"],
            [analysis_base_root / "model1" / "models"],
            phase="model",
        ),
        Stage(
            "Model 1 전체 학습",
            code_root / "05_model" / "train_model1.py",
            [
                sys.executable,
                str(code_root / "05_model" / "train_model1.py"),
                "--analysis-root",
                str(analysis_base_root),
                "--target-column",
                "run_minutes_total",
                "--cv-mode",
                cv_mode,
            ],
            model1_training_inputs,
            [analysis_base_root / "model1" / "models" / "total_N"],
            phase="model",
        ),
        Stage(
            "Model 1 전체 시각화",
            code_root / "05_model" / "visualize_model1.py",
            [
                sys.executable,
                str(code_root / "05_model" / "visualize_model1.py"),
                "--analysis-root",
                str(analysis_base_root),
            ],
            [*model1_training_inputs, analysis_base_root / "model1" / "models"],
            [analysis_base_root / "model1" / "models"],
            phase="model",
        ),
        Stage(
            "Model 2 입력 데이터셋 학습 데이터 생성",
            code_root / "06_feature_engineering" / "build_model2_training_dataset.py",
            [
                sys.executable,
                str(code_root / "06_feature_engineering" / "build_model2_training_dataset.py"),
                "--analysis-root",
                str(analysis_base_root),
                "--output-root",
                str(model2_datasets_root),
                "--dataset",
                dataset,
            ],
            [training, analysis_root / "feature_engineering" / "acceleration_features.csv"],
            [
                model2_datasets_root / "nc_only" / training.name,
                model2_datasets_root / "nc_accel" / training.name,
            ],
            phase="model",
        ),
        Stage(
            "Model 2 입력 데이터셋 학습 및 Model 1 비교",
            code_root / "07_model2" / "train_model2.py",
            [
                sys.executable,
                str(code_root / "07_model2" / "train_model2.py"),
                "--analysis-root",
                str(analysis_base_root),
                "--dataset-root",
                str(model2_datasets_root),
                "--dataset",
                dataset,
                "--target-column",
                "run_minutes_total",
            ],
            [
                model2_datasets_root / "nc_only" / training.name,
                model2_datasets_root / "nc_accel" / training.name,
            ],
            [analysis_base_root / "model2" / "models" / f"{dataset}_N"],
            phase="model",
        ),
        Stage(
            "Model 2 입력 데이터셋 시각화",
            code_root / "07_model2" / "visualize_model2.py",
            [
                sys.executable,
                str(code_root / "07_model2" / "visualize_model2.py"),
                "--analysis-root",
                str(analysis_base_root),
                "--dataset-root",
                str(model2_datasets_root),
                "--dataset",
                dataset,
            ],
            [
                model2_datasets_root / "nc_only" / training.name,
                model2_datasets_root / "nc_accel" / training.name,
                analysis_base_root / "model2" / "models",
            ],
            [analysis_base_root / "model2" / "models" / f"{dataset}_N" / "visualizations"],
            phase="model",
        ),
        Stage(
            "Model 2 전체 학습 데이터 생성",
            code_root / "06_feature_engineering" / "build_model2_training_dataset.py",
            [
                sys.executable,
                str(code_root / "06_feature_engineering" / "build_model2_training_dataset.py"),
                "--analysis-root",
                str(analysis_base_root),
                "--output-root",
                str(model2_datasets_root),
            ],
            [*model1_training_inputs, *acceleration_inputs],
            [model2_datasets_root / "nc_only", model2_datasets_root / "nc_accel"],
            phase="model",
        ),
        Stage(
            "Model 2 전체 학습 및 Model 1 비교",
            code_root / "07_model2" / "train_model2.py",
            [
                sys.executable,
                str(code_root / "07_model2" / "train_model2.py"),
                "--analysis-root",
                str(analysis_base_root),
                "--dataset-root",
                str(model2_datasets_root),
                "--target-column",
                "run_minutes_total",
                "--cv-mode",
                cv_mode,
            ],
            [model2_datasets_root / "nc_only", model2_datasets_root / "nc_accel"],
            [analysis_base_root / "model2" / "models" / "total_N"],
            phase="model",
        ),
        Stage(
            "Model 2 전체 시각화",
            code_root / "07_model2" / "visualize_model2.py",
            [
                sys.executable,
                str(code_root / "07_model2" / "visualize_model2.py"),
                "--analysis-root",
                str(analysis_base_root),
                "--dataset-root",
                str(model2_datasets_root),
            ],
            [
                model2_datasets_root / "nc_only",
                model2_datasets_root / "nc_accel",
                analysis_base_root / "model2" / "models",
            ],
            [analysis_base_root / "model2" / "models" / "total_N" / "visualizations"],
            phase="model",
        ),
    ]


def missing_paths(paths: list[Path]) -> list[Path]:
    """Return missing required files or directories."""
    return [path for path in paths if not path.exists()]


def run_stage(stage: Stage, index: int, total: int, environment: dict[str, str]) -> str:
    """Confirm and execute one stage, returning completed, skipped, or failed."""
    action = ask_to_run(stage, index, total)
    if action == "stop":
        raise KeyboardInterrupt
    if action == "skip":
        print("  건너뜀")
        return "skipped"

    if not stage.script.is_file():
        print(f"  오류: 코드 파일이 없습니다: {stage.script}")
        return "failed"

    missing = missing_paths(stage.inputs)
    if missing:
        print("  오류: 입력 경로가 없습니다:")
        for path in missing:
            print(f"    - {path}")
        return "failed"

    started = time.perf_counter()
    print("  실행 시작")
    result = subprocess.run(stage.command, cwd=stage.script.parent.parent.parent, env=environment)
    elapsed = time.perf_counter() - started
    if result.returncode != 0:
        print(f"  실패: return code={result.returncode}, 경과={elapsed:.1f}초")
        return "failed"
    print(f"  완료: 경과={elapsed:.1f}초")
    return "completed"


def parse_args() -> argparse.Namespace:
    """Parse command-line options for the pipeline runner."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-root", type=Path, help="프로젝트 루트. 기본값은 paths.py의 WORK_ROOT")
    parser.add_argument("--dataset", required=True, help="작업번호. 예: 26M2270D_F03")
    parser.add_argument("--runtime-root", type=Path, help="시계열 data/가공의 특정 번들 경로")
    parser.add_argument(
        "--mode",
        choices=("preprocessing", "model", "all"),
        help="실행 범위. 생략하면 실행 시 선택",
    )
    return parser.parse_args()


def choose_mode() -> str:
    """Ask the user to select preprocessing, modeling, all stages, or quit."""
    options = {
        "1": "preprocessing",
        "2": "model",
        "3": "all",
        "preprocessing": "preprocessing",
        "model": "model",
        "all": "all",
    }
    while True:
        print("\n실행 범위 선택")
        print("  1. 전처리")
        print("  2. 모델링")
        print("  3. 전체")
        print("  Q. 종료")
        answer = input("선택: ").strip().lower()
        if answer in {"q", "quit", "exit", "종료"}:
            return "quit"
        if answer in options:
            return options[answer]
        print("1, 2, 3 또는 Q를 입력하세요.")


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
    paths = get_dataset_paths(args.dataset, args.work_root, args.runtime_root)

    if not paths.data_root.is_dir():
        print(f"원본 데이터 폴더가 없습니다: {paths.data_root}")
        return 1

    environment = os.environ.copy()
    environment["TOOLPATH_DATASET"] = args.dataset
    environment["TOOLPATH_WORK_ROOT"] = str(paths.work_root)
    environment["TOOLPATH_RUNTIME_BUNDLE"] = str(paths.runtime_root)
    mode = args.mode or choose_mode()
    if mode == "quit":
        print("실행을 종료했습니다.")
        return 0
    cv_mode = "kfold"
    if mode in {"model", "all"}:
        cv_mode = choose_cv_mode()
        if cv_mode == "quit":
            print("실행을 종료했습니다.")
            return 0
    stages = [
        stage
        for stage in build_stages(paths, cv_mode)
        if mode == "all" or stage.phase == mode
    ]
    assert stages and all(stage.command for stage in stages), "Pipeline stage definition is empty"

    print(f"작업번호: {args.dataset}")
    print(f"작업 루트: {paths.work_root}")
    print(f"원본 데이터: {paths.data_root}")
    print(f"분석 데이터: {paths.analysis_root}")
    print(f"가공 Runtime: {paths.runtime_root}")
    print(f"실행 범위: {mode}")
    if mode in {"model", "all"}:
        print(f"전체 학습 검증 방식: {cv_mode}")

    completed = 0
    skipped = 0
    failed = 0
    try:
        for index, stage in enumerate(stages, 1):
            result = run_stage(stage, index, len(stages), environment)
            if result == "completed":
                completed += 1
                continue
            if result == "skipped":
                skipped += 1
                continue
            failed += 1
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
