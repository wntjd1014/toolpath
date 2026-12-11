# CMD
# python -B "D:\toolpath\code\99_archive\model_experiments\compare_model1_global_outlier_exclusion.py"

"""Compare all-work-order Model 1 results before and after configured outliers are excluded.

실행 예시
---------
python "D:\\toolpath\\code\\model/model1\\compare_model1_global_outlier_exclusion.py"

고정 검증 세트는 각 작업번호의 정상 프로그램에서 20%씩 추출한다.
세 이상치 프로그램은 검증 세트에 포함하지 않으며, 전체 포함 조건의 학습에만 남긴다.
"""

from __future__ import annotations

import argparse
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
from compare_model1_outlier_exclusion import (
    build_fixed_holdout_comparison,
    evaluate_fixed_holdout,
    record_key,
    run_case,
)
from train_model1 import (
    discover_training_datasets,
    create_numbered_run_dir,
    load_training_datasets,
    resolve_target_column,
    write_csv,
)


OUTLIER_RECORDS = {
    ("26M2270D_F03", "포켓/P15.H"),
    ("26M3210D_F03", "A-30 정삭/A4.H"),
    ("26M3210D_F03", "P/P1.H"),
    ("26M3210D_F03", "보정/S23.H"),
    ("26M3710Z_F03", "P/P1.H"),
    ("26M3710Z_F03", "P/P5.H"),
}


def strip_internal_fields(rows: list[dict[str, str]], fields: list[str]) -> list[dict[str, str]]:
    """Remove internal work-order metadata before writing a portable training CSV."""
    return [{field: row.get(field, "") for field in fields} for row in rows]


def rows_with_work_order(rows: list[dict[str, str]], fields: list[str]) -> list[dict[str, str]]:
    """Keep the source work order in combined CSVs for Group K-Fold."""
    return [
        {
            "work_order": row.get("_work_order", ""),
            **strip_internal_fields([row], [field for field in fields if field != "work_order"])[0],
        }
        for row in rows
    ]


def split_outlier_rows(rows: list[dict[str, str]]) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    """Exclude the configured work-order and program outlier rows."""
    excluded_rows = [
        row
        for row in rows
        if (row.get("_work_order"), row.get("program_id")) in OUTLIER_RECORDS
    ]
    kept_rows = [row for row in rows if row not in excluded_rows]
    found_records = {(row.get("_work_order", ""), row.get("program_id", "")) for row in excluded_rows}
    missing_records = sorted(OUTLIER_RECORDS - found_records)
    if missing_records:
        raise ValueError(
            "전체 데이터에서 제외 대상을 찾지 못했습니다: "
            + ", ".join(f"{work_order}/{program_id}" for work_order, program_id in missing_records)
        )
    return kept_rows, excluded_rows


def select_stratified_holdout_keys(rows: list[dict[str, str]], ratio: float, seed: int) -> set[str]:
    """Sample a fixed validation share within every work order after outlier removal."""
    by_work_order: dict[str, list[str]] = {}
    for row in rows:
        work_order = row.get("_work_order", "")
        program_id = row.get("program_id", "")
        if not work_order or not program_id:
            continue
        by_work_order.setdefault(work_order, []).append(record_key(work_order, program_id))

    selected = set()
    for position, (work_order, keys) in enumerate(sorted(by_work_order.items())):
        unique_keys = sorted(set(keys))
        if len(unique_keys) < 5:
            raise ValueError(f"{work_order}: 정상 프로그램이 5개 미만입니다")
        count = max(1, min(len(unique_keys) - 1, round(len(unique_keys) * ratio)))
        rng = random.Random(seed + position)
        rng.shuffle(unique_keys)
        selected.update(unique_keys[:count])
    return selected


def main() -> None:
    """Train all-work-order conditions and compare them on one shared validation set."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--analysis-root", type=Path, default=ANALYSIS_BASE_ROOT)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--target-column", default="run_minutes_total")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument(
        "--cv-mode",
        choices=("kfold", "group-kfold"),
        default="kfold",
        help="kfold 또는 작업번호(work_order) 기준 group-kfold",
    )
    parser.add_argument("--alpha", type=float, default=10.0)
    parser.add_argument("--elasticnet-alpha", type=float, default=0.1)
    parser.add_argument("--l1-ratio", type=float, default=0.5)
    parser.add_argument("--extra-trees-estimators", type=int, default=300)
    parser.add_argument("--extra-trees-min-samples-leaf", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--holdout-ratio", type=float, default=0.2)
    parser.add_argument("--holdout-seed", type=int, default=42)
    args = parser.parse_args()

    if not 0 < args.holdout_ratio < 1:
        raise ValueError("holdout-ratio는 0과 1 사이여야 합니다")
    dataset_paths = discover_training_datasets(args.analysis_root)
    if not dataset_paths:
        raise FileNotFoundError(f"학습 CSV를 찾지 못했습니다: {args.analysis_root}/model1/datasets")
    target_column = resolve_target_column(dataset_paths, args.target_column)
    fields, rows = load_training_datasets(dataset_paths, target_column)
    kept_rows, excluded_rows = split_outlier_rows(rows)
    holdout_keys = select_stratified_holdout_keys(kept_rows, args.holdout_ratio, args.holdout_seed)

    output_dir = args.output_dir or create_numbered_run_dir(
        get_model_paths(args.analysis_root, "model1").models_root
        / "outlier_comparison"
        / "global"
        / args.cv_mode,
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    comparison_dir = output_dir / "comparison"
    comparison_dir.mkdir(parents=True, exist_ok=True)
    all_dataset_path = comparison_dir / "model1_training_all_work_orders.csv"
    filtered_dataset_path = comparison_dir / "model1_training_all_work_orders_excluding_outliers.csv"
    combined_fields = ["work_order", *[field for field in fields if field != "work_order"]]
    write_csv(all_dataset_path, combined_fields, rows_with_work_order(rows, fields))
    write_csv(filtered_dataset_path, combined_fields, rows_with_work_order(kept_rows, fields))
    write_csv(
        comparison_dir / "excluded_rows.csv",
        combined_fields,
        rows_with_work_order(excluded_rows, fields),
    )
    fixed_holdout_rows = [
        row
        for row in kept_rows
        if record_key(row.get("_work_order", ""), row.get("program_id", "")) in holdout_keys
    ]
    write_csv(
        comparison_dir / "fixed_holdout_rows.csv",
        combined_fields,
        rows_with_work_order(fixed_holdout_rows, fields),
    )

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
    cv_comparison_rows = []
    for case_name, case_dataset in (
        ("all_rows", all_dataset_path),
        ("exclude_outliers", filtered_dataset_path),
    ):
        case_dir = output_dir / (
            "including_outliers" if case_name == "all_rows" else "excluding_outliers"
        )
        for metric_row in run_case(case_dataset, case_dir, **case_options):
            cv_comparison_rows.append({"dataset_variant": case_name, **metric_row})
    write_csv(
        comparison_dir / "cross_validation_metrics.csv",
        [
            "dataset_variant", "process_mode", "model", "evaluation", "rows", "folds",
            "mae_minutes", "rmse_minutes", "mape_percent", "smape_percent", "wape_percent", "r2",
        ],
        cv_comparison_rows,
    )

    fixed_metrics = []
    fixed_predictions = []
    for case_name, case_rows in (("all_rows", rows), ("exclude_outliers", kept_rows)):
        for include_process, process_mode in ((True, "with_process"), (False, "without_process")):
            metrics, predictions = evaluate_fixed_holdout(
                case_rows,
                fields,
                target_column,
                include_process,
                holdout_keys,
                args.alpha,
                args.elasticnet_alpha,
                args.l1_ratio,
                args.extra_trees_estimators,
                args.extra_trees_min_samples_leaf,
                args.seed,
            )
            fixed_metrics.extend(
                {"dataset_variant": case_name, "process_mode": process_mode, **row}
                for row in metrics
            )
            fixed_predictions.extend(
                {"dataset_variant": case_name, "process_mode": process_mode, **row}
                for row in predictions
            )
    write_csv(
        comparison_dir / "fixed_holdout_metrics.csv",
        [
            "dataset_variant", "process_mode", "model", "evaluation", "train_rows",
            "validation_rows", "feature_count", "mae_minutes", "rmse_minutes",
            "mape_percent", "smape_percent", "wape_percent", "r2",
        ],
        fixed_metrics,
    )
    write_csv(
        comparison_dir / "fixed_holdout_predictions.csv",
        [
            "dataset_variant", "process_mode", "work_order", "program_id", "program_file",
            "process_folder", "model", "actual_minutes", "predicted_minutes", "error_minutes",
        ],
        fixed_predictions,
    )
    fixed_comparison = build_fixed_holdout_comparison(fixed_metrics)
    comparison_fields = [
        "process_mode", "model", "validation_rows", "all_rows_train_rows", "excluded_train_rows",
    ]
    for metric_name in (
        "mae_minutes", "rmse_minutes", "mape_percent", "smape_percent", "wape_percent", "r2",
    ):
        comparison_fields.extend(
            [f"all_rows_{metric_name}", f"excluded_{metric_name}", f"excluded_minus_all_{metric_name}"]
        )
    fixed_comparison_path = comparison_dir / "fixed_holdout_comparison.csv"
    write_csv(fixed_comparison_path, comparison_fields, fixed_comparison)
    (comparison_dir / "comparison_config.json").write_text(
        json.dumps(
            {
                "datasets": [str(path) for path in dataset_paths],
                "target_column": target_column,
                "all_rows": len(rows),
                "excluded_rows": len(excluded_rows),
                "filtered_rows": len(kept_rows),
                "holdout_rows": len(fixed_holdout_rows),
                "holdout_ratio": args.holdout_ratio,
                "holdout_seed": args.holdout_seed,
                "outliers": [
                    {"work_order": work_order, "program_id": program_id}
                    for work_order, program_id in sorted(OUTLIER_RECORDS)
                ],
                **case_options,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"all_rows={len(rows)}")
    print(f"excluded_rows={len(excluded_rows)}")
    print(f"fixed_holdout_rows={len(fixed_holdout_rows)}")
    print(f"fixed_holdout_comparison={fixed_comparison_path}")


if __name__ == "__main__":
    main()
