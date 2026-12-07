# CMD
# python -B "D:\toolpath\code\99_archive\model_experiments\visualize_model2.py"

r"""Visualize Model 1 NC-only and Model 2 NC-plus-acceleration results.

실행 예:
    단일 작업번호:
    python "D:/toolpath/code/99_archive/model_experiments/visualize_model2.py" --dataset 26M2270D_F03

    전체 작업번호:
    python "D:/toolpath/code/99_archive/model_experiments/visualize_model2.py"

출력:
    model2/models/<작업번호>_N/visualizations/
      nc_only/{with_process,without_process}/
      nc_acceleration/{with_process,without_process}/
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


CODE_ROOT = Path(__file__).resolve().parents[2]
MODEL1_CODE_ROOT = CODE_ROOT / "05_model" / "model1"
MODEL2_CODE_ROOT = Path(__file__).resolve().parent
for root in (CODE_ROOT, MODEL1_CODE_ROOT, MODEL2_CODE_ROOT):
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))

from common.model_runs import latest_run_dir  # noqa: E402
from common.paths import ANALYSIS_BASE_ROOT, get_model_paths  # noqa: E402
from train_model2 import discover_datasets  # noqa: E402
from visualize_model1 import visualize_variant  # noqa: E402


FEATURE_SETS = (
    ("nc_only", "nc_only"),
    ("nc_accel", "nc_accel"),
    ("nc_engineered", "nc_engineered"),
    ("nc_acceleration_engineered", "nc_acceleration_engineered"),
)
PROCESS_MODES = ("with_process", "without_process")


def resolve_model_run(analysis_root: Path, dataset: str | None, model_dir: Path | None) -> Path:
    """Find the requested Model 2 run folder."""
    if model_dir:
        return Path(model_dir)
    models_root = get_model_paths(analysis_root, "model2").models_root
    run_name = dataset if dataset else "total"
    run_dir = latest_run_dir(models_root, run_name)
    if run_dir == models_root:
        raise FileNotFoundError(f"Model 2 학습 결과 폴더를 찾지 못했습니다: {models_root}")
    return run_dir


def main() -> None:
    """Create diagnostics for both Model 2 Feature sets and process modes."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--analysis-root", type=Path, default=ANALYSIS_BASE_ROOT)
    parser.add_argument("--dataset-root", type=Path)
    parser.add_argument("--dataset", help="단일 작업번호. 생략하면 전체 작업번호")
    parser.add_argument("--model-dir", type=Path, help="특정 Model 2 실행 결과 폴더")
    parser.add_argument("--output-dir", type=Path, help="시각화 저장 폴더")
    parser.add_argument("--folds", type=int, default=None)
    parser.add_argument("--alpha", type=float, default=None)
    parser.add_argument("--cv-mode", choices=("kfold", "group-kfold"), default=None)
    parser.set_defaults(include_process=None)
    args = parser.parse_args()

    dataset_root = args.dataset_root or get_model_paths(args.analysis_root, "model2").datasets_root
    run_dir = resolve_model_run(args.analysis_root, args.dataset, args.model_dir)
    output_root = args.output_dir or run_dir / "visualizations"

    for output_name, dataset_folder in FEATURE_SETS:
        dataset_paths = (
            discover_datasets(dataset_root, dataset_folder, args.dataset)
            if args.dataset_root or args.dataset else None
        )
        feature_model_dir = run_dir / output_name
        for process_mode in PROCESS_MODES:
            model_dir = feature_model_dir / process_mode
            visualize_variant(
                dataset_paths,
                model_dir,
                output_root / output_name / process_mode,
                args,
            )

    print(f"model_run={run_dir}")
    print(f"visualizations={output_root}")


if __name__ == "__main__":
    main()
