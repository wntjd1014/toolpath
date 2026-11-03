r"""Train Model 2 and compare it with Model 1 on the same program rows.

Run:
    python "C:\Users\admin\Desktop\toolpath\code\07_model2\train_model2.py"

Output:
    분석 데이터/model2/models/model2_N/
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path


CODE_ROOT = Path(__file__).resolve().parents[1]
MODEL1_CODE_ROOT = CODE_ROOT / "05_model"
for root in (CODE_ROOT, MODEL1_CODE_ROOT):
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))

from common.model_runs import create_run_dir  # noqa: E402
from common.paths import ANALYSIS_BASE_ROOT  # noqa: E402
from train_model1 import train_model  # noqa: E402


def discover_datasets(dataset_root: Path, feature_set: str) -> list[Path]:
    """Find paired work-order datasets for one Feature set."""
    paths = sorted((dataset_root / feature_set).glob("model1_training_*.csv"))
    if not paths:
        raise FileNotFoundError(f"No datasets found: {dataset_root / feature_set}")
    return paths


def assert_paired_datasets(nc_only_paths: list[Path], nc_accel_paths: list[Path]) -> None:
    """Require NC-only and NC-plus-acceleration datasets to have matching names."""
    only_names = [path.name for path in nc_only_paths]
    accel_names = [path.name for path in nc_accel_paths]
    if only_names != accel_names:
        raise ValueError(f"Dataset pairs do not match: nc_only={only_names}, nc_accel={accel_names}")


def model_paths(output_dir: Path, prefix: str) -> dict[str, Path]:
    """Build all output paths for one compared model."""
    return {
        "model": output_dir / f"{prefix}_ridge.pkl",
        "metrics": output_dir / f"{prefix}_metrics.csv",
        "predictions": output_dir / f"{prefix}_cv_predictions.csv",
        "coefficients": output_dir / f"{prefix}_coefficients.csv",
        "config": output_dir / f"{prefix}_config.json",
    }


def run_training(dataset_paths: list[Path], output_dir: Path, prefix: str, args) -> dict[str, Path]:
    """Train one Feature set with the shared Model 1 training implementation."""
    paths = model_paths(output_dir, prefix)
    train_model(
        dataset_paths,
        output_dir,
        paths["model"],
        paths["metrics"],
        paths["predictions"],
        paths["coefficients"],
        paths["config"],
        args.target_column,
        args.include_process,
        args.folds,
        args.alpha,
        args.elasticnet_alpha,
        args.l1_ratio,
        args.extra_trees_estimators,
        args.extra_trees_min_samples_leaf,
        args.seed,
        prefix,
        args.cv_mode,
    )
    return paths


def read_csv(path: Path) -> list[dict]:
    """Read a UTF-8 CSV into dictionaries."""
    with path.open("r", encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def validate_cv_alignment(first_path: Path, second_path: Path) -> None:
    """Verify both models used identical rows, folds, and targets."""
    identity_fields = ("work_order", "program_id", "fold", "actual_seconds")
    first = [tuple(row[field] for field in identity_fields) for row in read_csv(first_path)]
    second = [tuple(row[field] for field in identity_fields) for row in read_csv(second_path)]
    if first != second:
        raise ValueError("Model 1 and Model 2 cross-validation rows or folds differ")


def write_comparison(path: Path, metric_sources: list[tuple[str, Path]]) -> None:
    """Combine both metric files into one comparison CSV."""
    rows = []
    metric_fields = []
    for feature_set, source in metric_sources:
        source_rows = read_csv(source)
        if source_rows and not metric_fields:
            metric_fields = list(source_rows[0])
        rows.extend({"feature_set": feature_set, **row} for row in source_rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=["feature_set", *metric_fields])
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    """Train paired models and write their comparison metrics."""
    parser = argparse.ArgumentParser(description="Compare NC-only Model 1 and NC-plus-acceleration Model 2.")
    parser.add_argument("--analysis-root", type=Path, default=ANALYSIS_BASE_ROOT)
    parser.add_argument("--dataset-root", type=Path)
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--target-column", default="run_seconds_total")
    process_group = parser.add_mutually_exclusive_group()
    process_group.add_argument("--include-process", dest="include_process", action="store_true")
    process_group.add_argument("--no-process", dest="include_process", action="store_false")
    parser.set_defaults(include_process=True)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--cv-mode", choices=("kfold", "group-kfold"), default="kfold")
    parser.add_argument("--alpha", type=float, default=10.0)
    parser.add_argument("--elasticnet-alpha", type=float, default=0.1)
    parser.add_argument("--l1-ratio", type=float, default=0.5)
    parser.add_argument("--extra-trees-estimators", type=int, default=300)
    parser.add_argument("--extra-trees-min-samples-leaf", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    dataset_root = args.dataset_root or args.analysis_root / "model2" / "datasets"
    output_root = args.output_root or create_run_dir(args.analysis_root / "model2" / "models", "model2")
    nc_only_paths = discover_datasets(dataset_root, "nc_only")
    nc_accel_paths = discover_datasets(dataset_root, "nc_accel")
    assert_paired_datasets(nc_only_paths, nc_accel_paths)

    model1_paths = run_training(
        nc_only_paths,
        output_root / "nc_only",
        "model1_common",
        args,
    )
    model2_paths = run_training(
        nc_accel_paths,
        output_root / "nc_accel",
        "model2",
        args,
    )
    validate_cv_alignment(model1_paths["predictions"], model2_paths["predictions"])
    comparison_path = output_root / "model1_vs_model2_metrics.csv"
    write_comparison(
        comparison_path,
        [("nc_only", model1_paths["metrics"]), ("nc_plus_acceleration", model2_paths["metrics"])],
    )
    print(f"comparison={comparison_path}")


if __name__ == "__main__":
    main()
