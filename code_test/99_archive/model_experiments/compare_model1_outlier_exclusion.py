# CMD
# python -B "D:\toolpath\code\99_archive\model_experiments\compare_model1_outlier_exclusion.py"

"""Compare Model 1 performance before and after excluding configured run-time outliers.

실행 예시
---------
python "D:\\toolpath\\code\\model/model1\\compare_model1_outlier_exclusion.py"

선택 인자 예시
---------
python "D:\\toolpath\\code\\model/model1\\compare_model1_outlier_exclusion.py" --dataset "D:\\toolpath\\analysis\\model1\\datasets\\model1_training_26M2270D_F03.csv" --cv-mode kfold
python "D:\\toolpath\\code\\model/model1\\compare_model1_outlier_exclusion.py" --dataset "D:\\toolpath\\analysis\\model1\\datasets\\model1_training_26M3210D_F03.csv" --cv-mode kfold
python "D:\\toolpath\\code\\model/model1\\compare_model1_outlier_exclusion.py" --dataset "D:\\toolpath\\analysis\\model1\\datasets\\model1_training_26M3710Z_F03.csv" --cv-mode kfold

결과
----
analysis/model1/models/outlier_comparison/by_work_order/<작업번호>/kfold/run_N/ 아래에 저장한다.
- including_outliers/: 이상치 포함 학습 결과
- excluding_outliers/: 지정된 이상치 제외 학습 결과
- comparison/: 제외 행, 고정 검증 세트, 성능 비교표

주의
----
두 조건은 학습·검증 행 수가 다르므로, 성능 차이는 이상치 민감도 확인용이다.
최종 일반화 성능의 직접 비교로 해석하지 않는다.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from pathlib import Path


CODE_ROOT = Path(__file__).resolve().parents[2]
MODEL1_CODE_ROOT = CODE_ROOT / "05_model" / "model1"
for root in (CODE_ROOT, MODEL1_CODE_ROOT):
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))

from common.paths import ANALYSIS_BASE_ROOT, get_model_paths
from train_model1 import (
    build_feature_matrix,
    create_numbered_run_dir,
    fit_preprocessor,
    fit_ridge,
    load_sklearn_models,
    load_training_datasets,
    median,
    predict,
    read_metric_rows,
    regression_metrics,
    resolve_target_column,
    train_model,
    transform_matrix,
    work_order_from_dataset_path,
    write_csv,
)


WORK_ORDER = "26M3210D_F03"
DEFAULT_DATASET = (
    ANALYSIS_BASE_ROOT / "model1" / "datasets" / f"model1_training_{WORK_ORDER}.csv"
)
OUTLIER_PROGRAM_IDS_BY_WORK_ORDER = {
    "26M2270D_F03": {"포켓/P15.H"},
    "26M3210D_F03": {
        "A-30 정삭/A4.H",
        "P/P1.H",
        "보정/S23.H",
    },
    "26M3710Z_F03": {
        "P/P1.H",
        "P/P5.H",
    },
}


def read_csv_rows(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    """Read a UTF-8 CSV with its original column order."""
    with path.open("r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        return reader.fieldnames or [], list(reader)


def split_outlier_rows(
    rows: list[dict[str, str]], outlier_program_ids: set[str]
) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    """Separate the configured outlier program rows from training rows."""
    kept_rows = []
    excluded_rows = []
    for row in rows:
        (excluded_rows if row.get("program_id") in outlier_program_ids else kept_rows).append(row)
    found_program_ids = {row.get("program_id", "") for row in excluded_rows}
    missing_program_ids = sorted(outlier_program_ids - found_program_ids)
    if missing_program_ids:
        raise ValueError(
            "학습 CSV에서 제외 대상 program_id를 찾지 못했습니다: "
            + ", ".join(missing_program_ids)
        )
    return kept_rows, excluded_rows


def record_key(work_order: str, program_id: str) -> str:
    """Build a stable work-order and program composite key."""
    return f"{work_order}::{program_id}"


def run_case(
    dataset_path: Path,
    case_dir: Path,
    target_column: str,
    folds: int,
    alpha: float,
    elasticnet_alpha: float,
    l1_ratio: float,
    extra_trees_estimators: int,
    extra_trees_min_samples_leaf: int,
    seed: int,
    cv_mode: str,
) -> list[dict[str, str]]:
    """Train both process variants for one outlier-inclusion condition."""
    metric_rows = []
    for include_process, process_mode in ((True, "with_process"), (False, "without_process")):
        variant_dir = case_dir / process_mode
        metrics_path = variant_dir / "metrics.csv"
        train_model(
            [dataset_path],
            variant_dir,
            variant_dir / "models" / "ridge.pkl",
            metrics_path,
            variant_dir / "cv_predictions.csv",
            variant_dir / "weights" / "ridge_coefficients.csv",
            variant_dir / "config.json",
            target_column,
            include_process,
            folds,
            alpha,
            elasticnet_alpha,
            l1_ratio,
            extra_trees_estimators,
            extra_trees_min_samples_leaf,
            seed,
            cv_mode=cv_mode,
        )
        metric_rows.extend(
            {"process_mode": process_mode, **row} for row in read_metric_rows(metrics_path)
        )
    return metric_rows


def select_fixed_holdout_program_ids(
    rows: list[dict[str, str]], ratio: float, seed: int, outlier_program_ids: set[str]
) -> set[str]:
    """Select reproducible validation program IDs after removing configured outliers."""
    eligible_record_keys = sorted(
        {
            record_key(row.get("_work_order", ""), row.get("program_id", ""))
            for row in rows
            if row.get("program_id") not in outlier_program_ids and row.get("program_id")
        }
    )
    if len(eligible_record_keys) < 5:
        raise ValueError("고정 검증 세트에는 이상치 이외 프로그램이 최소 5개 필요합니다")
    holdout_count = max(1, min(len(eligible_record_keys) - 1, round(len(eligible_record_keys) * ratio)))
    random.Random(seed).shuffle(eligible_record_keys)
    return set(eligible_record_keys[:holdout_count])


def evaluate_fixed_holdout(
    rows: list[dict[str, str]],
    fields: list[str],
    target_column: str,
    include_process: bool,
    holdout_program_ids: set[str],
    alpha: float,
    elasticnet_alpha: float,
    l1_ratio: float,
    extra_trees_estimators: int,
    extra_trees_min_samples_leaf: int,
    seed: int,
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    """Fit on one condition and evaluate every model on the shared fixed holdout."""
    feature_names, matrix, targets, metadata = build_feature_matrix(
        rows, fields, target_column, include_process
    )
    validation_indices = [
        index
        for index, row in enumerate(metadata)
        if record_key(row["work_order"], row["program_id"]) in holdout_program_ids
    ]
    train_indices = [index for index in range(len(targets)) if index not in set(validation_indices)]
    if len(train_indices) < 3 or not validation_indices:
        raise ValueError("고정 검증 세트 분할 후 학습 또는 검증 행이 부족합니다")

    train_matrix = [matrix[index] for index in train_indices]
    validation_matrix = [matrix[index] for index in validation_indices]
    train_targets = [targets[index] for index in train_indices]
    validation_targets = [targets[index] for index in validation_indices]
    preprocessor = fit_preprocessor(train_matrix)
    scaled_train = transform_matrix(train_matrix, preprocessor)
    scaled_validation = transform_matrix(validation_matrix, preprocessor)

    ridge_coefficients = fit_ridge(scaled_train, train_targets, alpha)
    ElasticNet, ExtraTreesRegressor = load_sklearn_models()
    elasticnet = ElasticNet(alpha=elasticnet_alpha, l1_ratio=l1_ratio, max_iter=20000, random_state=seed)
    elasticnet.fit(scaled_train, train_targets)
    extra_trees = ExtraTreesRegressor(
        n_estimators=extra_trees_estimators,
        min_samples_leaf=extra_trees_min_samples_leaf,
        max_features=1.0,
        random_state=seed,
        n_jobs=-1,
    )
    extra_trees.fit(scaled_train, train_targets)

    prediction_sets = {
        "baseline_median": [median(train_targets)] * len(validation_targets),
        "ridge": predict(scaled_validation, ridge_coefficients),
        "elasticnet": elasticnet.predict(scaled_validation).tolist(),
        "extra_trees": extra_trees.predict(scaled_validation).tolist(),
    }
    metric_rows = []
    prediction_rows = []
    for model_name, predictions in prediction_sets.items():
        metrics = regression_metrics(validation_targets, predictions)
        metric_rows.append(
            {
                "model": model_name,
                "evaluation": "fixed_holdout",
                "train_rows": len(train_targets),
                "validation_rows": len(validation_targets),
                "feature_count": len(feature_names),
                "mae_minutes": metrics["mae"],
                "rmse_minutes": metrics["rmse"],
                "mape_percent": metrics["mape_percent"],
                "smape_percent": metrics["smape_percent"],
                "wape_percent": metrics["wape_percent"],
                "r2": metrics["r2"],
            }
        )
        prediction_rows.extend(
            {
                **metadata[index],
                "model": model_name,
                "actual_minutes": actual,
                "predicted_minutes": prediction,
                "error_minutes": prediction - actual,
            }
            for index, actual, prediction in zip(validation_indices, validation_targets, predictions)
        )
    return metric_rows, prediction_rows


def build_fixed_holdout_comparison(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    """Place full-data and outlier-excluded fixed-holdout metrics on one row."""
    metric_names = [
        "mae_minutes", "rmse_minutes", "mape_percent", "smape_percent", "wape_percent", "r2",
    ]
    grouped = {}
    for row in rows:
        grouped.setdefault((row["process_mode"], row["model"]), {})[row["dataset_variant"]] = row

    comparison_rows = []
    for (process_mode, model), variants in sorted(grouped.items()):
        all_rows = variants.get("all_rows")
        excluded_rows = variants.get("exclude_outliers") or variants.get("exclude_three_outliers")
        if not all_rows or not excluded_rows:
            continue
        result = {
            "process_mode": process_mode,
            "model": model,
            "validation_rows": all_rows["validation_rows"],
            "all_rows_train_rows": all_rows["train_rows"],
            "excluded_train_rows": excluded_rows["train_rows"],
        }
        for metric_name in metric_names:
            result[f"all_rows_{metric_name}"] = all_rows[metric_name]
            result[f"excluded_{metric_name}"] = excluded_rows[metric_name]
            result[f"excluded_minus_all_{metric_name}"] = (
                excluded_rows[metric_name] - all_rows[metric_name]
                if all_rows[metric_name] is not None and excluded_rows[metric_name] is not None
                else None
            )
        comparison_rows.append(result)
    return comparison_rows


def main() -> None:
    """Run full-data and outlier-excluded Model 1 experiments and compare metrics."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET, help="26M3210D_F03 학습 CSV")
    parser.add_argument("--output-dir", type=Path, default=None, help="비교 결과 저장 폴더")
    parser.add_argument("--target-column", default="run_minutes_total", help="Target 열")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--cv-mode", choices=("kfold", "group-kfold"), default="kfold")
    parser.add_argument("--alpha", type=float, default=10.0)
    parser.add_argument("--elasticnet-alpha", type=float, default=0.1)
    parser.add_argument("--l1-ratio", type=float, default=0.5)
    parser.add_argument("--extra-trees-estimators", type=int, default=300)
    parser.add_argument("--extra-trees-min-samples-leaf", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--holdout-ratio", type=float, default=0.2, help="정상 프로그램 중 고정 검증 비율")
    parser.add_argument("--holdout-seed", type=int, default=42, help="고정 검증 프로그램 추출 seed")
    parser.add_argument(
        "--exclude-program-id",
        action="append",
        default=None,
        help="제외할 program_id. 여러 개면 인자를 반복해서 지정",
    )
    args = parser.parse_args()

    dataset_path = Path(args.dataset)
    if not dataset_path.is_file():
        raise FileNotFoundError(f"학습 CSV를 찾지 못했습니다: {dataset_path}")
    target_column = resolve_target_column([dataset_path], args.target_column)
    fields, rows = read_csv_rows(dataset_path)
    if "program_id" not in fields:
        raise ValueError("학습 CSV에 program_id 열이 없습니다")
    work_order = work_order_from_dataset_path(dataset_path)
    outlier_program_ids = set(
        args.exclude_program_id or OUTLIER_PROGRAM_IDS_BY_WORK_ORDER.get(work_order, set())
    )
    if not outlier_program_ids:
        raise ValueError(
            f"{work_order}의 기본 이상치 목록이 없습니다. --exclude-program-id로 지정하세요"
        )
    kept_rows, excluded_rows = split_outlier_rows(rows, outlier_program_ids)
    if not 0 < args.holdout_ratio < 1:
        raise ValueError("holdout-ratio는 0과 1 사이여야 합니다")
    fixed_holdout_program_ids = select_fixed_holdout_program_ids(
        rows, args.holdout_ratio, args.holdout_seed, outlier_program_ids
    )

    if args.cv_mode == "group-kfold":
        raise ValueError("단일 작업번호 비교는 group-kfold를 사용할 수 없습니다. 전체 작업번호 비교를 사용하세요")
    output_dir = args.output_dir or create_numbered_run_dir(
        get_model_paths(ANALYSIS_BASE_ROOT, "model1").models_root
        / "outlier_comparison"
        / "by_work_order"
        / work_order
        / "kfold",
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    comparison_dir = output_dir / "comparison"
    comparison_dir.mkdir(parents=True, exist_ok=True)
    filtered_dataset_path = comparison_dir / "model1_training_excluding_outliers.csv"
    write_csv(filtered_dataset_path, fields, kept_rows)
    write_csv(comparison_dir / "excluded_rows.csv", fields, excluded_rows)
    fixed_holdout_rows = [
        row
        for row in kept_rows
        if record_key(row.get("_work_order", ""), row.get("program_id", "")) in fixed_holdout_program_ids
    ]
    write_csv(comparison_dir / "fixed_holdout_rows.csv", fields, fixed_holdout_rows)

    case_options = {
        "target_column": target_column,
        "folds": args.folds,
        "alpha": args.alpha,
        "elasticnet_alpha": args.elasticnet_alpha,
        "l1_ratio": args.l1_ratio,
        "extra_trees_estimators": args.extra_trees_estimators,
        "extra_trees_min_samples_leaf": args.extra_trees_min_samples_leaf,
        "seed": args.seed,
        "cv_mode": args.cv_mode,
    }
    comparison_rows = []
    for case_name, case_dataset in (
        ("all_rows", dataset_path),
        ("exclude_outliers", filtered_dataset_path),
    ):
        case_dir = output_dir / (
            "including_outliers" if case_name == "all_rows" else "excluding_outliers"
        )
        for metric_row in run_case(case_dataset, case_dir, **case_options):
            comparison_rows.append(
                {
                    "dataset_variant": case_name,
                    "excluded_program_ids": "" if case_name == "all_rows" else " | ".join(sorted(outlier_program_ids)),
                    **metric_row,
                }
            )

    comparison_fields = [
        "dataset_variant",
        "excluded_program_ids",
        "process_mode",
        "model",
        "evaluation",
        "rows",
        "folds",
        "mae_minutes",
        "rmse_minutes",
        "mape_percent",
        "smape_percent",
        "wape_percent",
        "r2",
    ]
    comparison_path = comparison_dir / "comparison_metrics.csv"
    write_csv(comparison_path, comparison_fields, comparison_rows)

    fixed_holdout_metric_rows = []
    fixed_holdout_prediction_rows = []
    for case_name, case_rows in (("all_rows", rows), ("exclude_outliers", kept_rows)):
        for include_process, process_mode in ((True, "with_process"), (False, "without_process")):
            metrics, predictions = evaluate_fixed_holdout(
                case_rows,
                fields,
                target_column,
                include_process,
                fixed_holdout_program_ids,
                args.alpha,
                args.elasticnet_alpha,
                args.l1_ratio,
                args.extra_trees_estimators,
                args.extra_trees_min_samples_leaf,
                args.seed,
            )
            fixed_holdout_metric_rows.extend(
                {"dataset_variant": case_name, "process_mode": process_mode, **row}
                for row in metrics
            )
            fixed_holdout_prediction_rows.extend(
                {"dataset_variant": case_name, "process_mode": process_mode, **row}
                for row in predictions
            )
    fixed_holdout_metrics_path = comparison_dir / "fixed_holdout_metrics.csv"
    write_csv(
        fixed_holdout_metrics_path,
        [
            "dataset_variant", "process_mode", "model", "evaluation", "train_rows",
            "validation_rows", "feature_count", "mae_minutes", "rmse_minutes",
            "mape_percent", "smape_percent", "wape_percent", "r2",
        ],
        fixed_holdout_metric_rows,
    )
    write_csv(
        comparison_dir / "fixed_holdout_predictions.csv",
        [
            "dataset_variant", "process_mode", "work_order", "program_id", "program_file",
            "process_folder", "model", "actual_minutes", "predicted_minutes", "error_minutes",
        ],
        fixed_holdout_prediction_rows,
    )
    fixed_holdout_comparison_path = comparison_dir / "fixed_holdout_comparison.csv"
    fixed_holdout_comparison_rows = build_fixed_holdout_comparison(fixed_holdout_metric_rows)
    fixed_holdout_comparison_fields = [
        "process_mode", "model", "validation_rows", "all_rows_train_rows", "excluded_train_rows",
    ]
    for metric_name in (
        "mae_minutes", "rmse_minutes", "mape_percent", "smape_percent", "wape_percent", "r2",
    ):
        fixed_holdout_comparison_fields.extend(
            [
                f"all_rows_{metric_name}",
                f"excluded_{metric_name}",
                f"excluded_minus_all_{metric_name}",
            ]
        )
    write_csv(
        fixed_holdout_comparison_path,
        fixed_holdout_comparison_fields,
        fixed_holdout_comparison_rows,
    )
    (comparison_dir / "comparison_config.json").write_text(
        json.dumps(
            {
                "source_dataset": str(dataset_path),
                "target_column": target_column,
                "all_rows": len(rows),
                "exclude_outliers_rows": len(kept_rows),
                "excluded_program_ids": sorted(outlier_program_ids),
                "fixed_holdout_program_ids": sorted(fixed_holdout_program_ids),
                "holdout_ratio": args.holdout_ratio,
                "holdout_seed": args.holdout_seed,
                **case_options,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"all_rows={len(rows)}")
    print(f"excluded_rows={len(excluded_rows)}")
    print(f"filtered_rows={len(kept_rows)}")
    print(f"fixed_holdout_rows={len(fixed_holdout_rows)}")
    print(f"comparison={comparison_path}")
    print(f"fixed_holdout_metrics={fixed_holdout_metrics_path}")
    print(f"fixed_holdout_comparison={fixed_holdout_comparison_path}")


if __name__ == "__main__":
    main()
