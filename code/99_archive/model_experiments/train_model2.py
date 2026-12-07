# CMD
# python -B "D:\toolpath\code\99_archive\model_experiments\train_model2.py"

r"""Train selected Model 2 Feature combinations from one model script.

Run:
    # 최초 1회: Model 2 학습 CSV 생성
    python "D:\\toolpath\\code\\03_build\\build_model2_training_dataset.py"

    python "D:/toolpath/code/99_archive/model_experiments/train_model2.py"

Output:
    단일 데이터셋: analysis/model2/models/<작업번호>_N/
    전체 데이터셋: analysis/model2/models/total_N/
      <selected_feature_set>/with_process/
      <selected_feature_set>/without_process/
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from datetime import datetime
from pathlib import Path


CODE_ROOT = Path(__file__).resolve().parents[2]
MODEL1_CODE_ROOT = CODE_ROOT / "05_model" / "model1"
for root in (CODE_ROOT, MODEL1_CODE_ROOT):
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))

from common.model_runs import create_run_dir  # noqa: E402
from common.paths import ANALYSIS_BASE_ROOT, get_model_paths, require_training_datasets  # noqa: E402
from train_model1 import resolve_target_column, train_model  # noqa: E402


FEATURE_SET_LABELS = {
    "nc_only": "NC 기본 Feature",
    "nc_accel": "NC 기본 + 가감속 Feature",
    "nc_acceleration": "NC 기본 + 가감속 Feature",
    "nc_engineered": "NC 기본 + NC 파생 Feature",
    "nc_acceleration_engineered": "NC 기본 + 가감속 + NC 파생 Feature",
}
PROCESS_MODE_OPTIONS = {
    "1": ((True, "with_process"),),
    "2": ((False, "without_process"),),
    "3": ((True, "with_process"), (False, "without_process")),
}
MISSING_FEATURE_POLICY_OPTIONS = {
    "1": "median",
    "2": "drop",
}
OUTLIER_POLICY_OPTIONS = {
    "1": "include",
    "2": "exclude",
}
# Model 1 이상치 비교와 같은 프로그램 목록을 Model 2에도 적용한다.
OUTLIER_PROGRAM_IDS_BY_WORK_ORDER = {
    "26M2270D_F03": {"포켓/P15.H"},
    "26M3210D_F03": {"A-30 정삭/A4.H", "P/P1.H", "보정/S23.H"},
    "26M3710Z_F03": {"P/P1.H", "P/P5.H"},
}


def discover_datasets(dataset_root: Path, feature_set: str, dataset: str | None = None) -> list[Path]:
    """Find one or every paired work-order dataset for one Feature set."""
    feature_root = dataset_root / feature_set
    paths = (
        [feature_root / f"model1_training_{dataset}.csv"]
        if dataset
        else sorted(feature_root.glob("model1_training_*.csv"))
    )
    paths = [path for path in paths if path.is_file()]
    if not paths:
        raise FileNotFoundError(f"No datasets found: {dataset_root / feature_set}")
    return paths


def discover_feature_sets(dataset_root: Path, dataset: str | None = None) -> list[str]:
    """Find Feature-set folders that contain the requested training CSV files."""
    if not dataset_root.is_dir():
        raise FileNotFoundError(
            "Model 2 학습 CSV가 없습니다. 먼저 아래 코드를 실행하세요: "
            "D:\\toolpath\\code\\03_build\\build_model2_training_dataset.py "
            f"(expected: {dataset_root})"
        )
    feature_sets = []
    for path in sorted(item for item in dataset_root.iterdir() if item.is_dir()):
        try:
            discover_datasets(dataset_root, path.name, dataset)
        except FileNotFoundError:
            continue
        feature_sets.append(path.name)
    if not feature_sets:
        raise FileNotFoundError(f"No Model 2 Feature-set folders found: {dataset_root}")
    return feature_sets


def resolve_training_files(
    dataset_root: Path, dataset: str | None, exact_paths: list[Path] | None = None,
) -> dict[str, list[Path]]:
    """Group declared training files by Feature set, with discovery for standalone runs."""
    if exact_paths is None:
        return {
            feature_set: discover_datasets(dataset_root, feature_set, dataset)
            for feature_set in discover_feature_sets(dataset_root, dataset)
        }
    grouped: dict[str, list[Path]] = {}
    for path in require_training_datasets(exact_paths):
        grouped.setdefault(path.parent.name, []).append(path)
    return dict(sorted(grouped.items()))


def select_feature_sets(available: list[str]) -> list[str]:
    """Prompt for one or more Feature-set folders when running interactively."""
    print("\n학습할 Feature 조합을 선택하세요.")
    for index, feature_set in enumerate(available, start=1):
        print(f"{index}. {FEATURE_SET_LABELS.get(feature_set, feature_set)} ({feature_set})")
    print("A. 전체")
    selected = input("번호 입력 (여러 개는 쉼표로 구분): ").strip().casefold()
    if selected in {"a", "all", ""}:
        return available
    try:
        indices = [int(value.strip()) for value in selected.split(",") if value.strip()]
    except ValueError as error:
        raise ValueError("Feature 조합 번호는 숫자 또는 A만 입력하세요.") from error
    if not indices or any(index < 1 or index > len(available) for index in indices):
        raise ValueError("선택한 Feature 조합 번호가 범위를 벗어났습니다.")
    return [available[index - 1] for index in dict.fromkeys(indices)]


def select_process_modes() -> tuple[tuple[bool, str], ...]:
    """Prompt for process-Feature usage modes when running interactively."""
    print("\n공정 Feature 사용 여부를 선택하세요.")
    print("1. 공정 Feature 포함")
    print("2. 공정 Feature 제외")
    print("3. 둘 다")
    selected = input("번호 입력 [기본값: 3]: ").strip() or "3"
    if selected not in PROCESS_MODE_OPTIONS:
        raise ValueError("공정 Feature 옵션은 1, 2, 3 중 하나를 입력하세요.")
    return PROCESS_MODE_OPTIONS[selected]


def select_missing_feature_policy() -> str:
    """Prompt for whether Features containing blanks are imputed or removed."""
    print("\n결측 Feature 처리 방식을 선택하세요.")
    print("1. 중앙값 대체")
    print("2. 결측 Feature 열 제외")
    selected = input("번호 입력 [기본값: 1]: ").strip() or "1"
    if selected not in MISSING_FEATURE_POLICY_OPTIONS:
        raise ValueError("결측 Feature 처리 옵션은 1 또는 2만 입력하세요.")
    return MISSING_FEATURE_POLICY_OPTIONS[selected]


def select_outlier_policy() -> str:
    """Prompt for whether the configured run-time outliers are excluded."""
    print("\n사전 지정 이상치 프로그램 처리 방식을 선택하세요.")
    print("1. 포함")
    print("2. 제외")
    selected = input("번호 입력 [기본값: 1]: ").strip() or "1"
    if selected not in OUTLIER_POLICY_OPTIONS:
        raise ValueError("이상치 처리 옵션은 1 또는 2만 입력하세요.")
    return OUTLIER_POLICY_OPTIONS[selected]


def assert_paired_datasets(nc_only_paths: list[Path], nc_accel_paths: list[Path]) -> None:
    """Require NC-only and NC-plus-acceleration datasets to have matching names."""
    only_names = [path.name for path in nc_only_paths]
    accel_names = [path.name for path in nc_accel_paths]
    if only_names != accel_names:
        raise ValueError(f"Dataset pairs do not match: nc_only={only_names}, nc_accel={accel_names}")


def model_paths(output_dir: Path) -> dict[str, Path]:
    """Build all output paths for one compared model."""
    return {
        "model": output_dir / "models" / "ridge.pkl",
        "metrics": output_dir / "metrics.csv",
        "predictions": output_dir / "cv_predictions.csv",
        "coefficients": output_dir / "weights" / "ridge_coefficients.csv",
        "config": output_dir / "config.json",
    }


def run_training(
    dataset_paths: list[Path],
    output_dir: Path,
    args,
    include_process: bool,
) -> dict[str, Path]:
    """Train one feature set with an explicit process-feature mode."""
    paths = model_paths(output_dir)
    train_model(
        dataset_paths,
        output_dir,
        paths["model"],
        paths["metrics"],
        paths["predictions"],
        paths["coefficients"],
        paths["config"],
        args.target_column,
        include_process,
        args.folds,
        args.alpha,
        args.elasticnet_alpha,
        args.l1_ratio,
        args.extra_trees_estimators,
        args.extra_trees_min_samples_leaf,
        args.seed,
        args.cv_mode,
        args.missing_feature_policy,
    )
    return paths


def read_csv(path: Path) -> list[dict]:
    """Read a UTF-8 CSV into dictionaries."""
    with path.open("r", encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def work_order_from_dataset_path(path: Path) -> str:
    """Extract a work-order identifier from a model1_training CSV filename."""
    prefix = "model1_training_"
    stem = path.stem
    return stem[len(prefix):] if stem.startswith(prefix) else stem


def write_csv(path: Path, fieldnames: list[str], rows: list[dict]) -> None:
    """Write UTF-8 CSV rows while preserving their original columns."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def exclude_configured_outliers(
    dataset_paths: list[Path], output_root: Path, feature_set: str
) -> tuple[list[Path], list[dict[str, object]]]:
    """Create per-feature-set CSVs without configured work-order/program outliers."""
    filtered_paths = []
    report_rows = []
    for source_path in dataset_paths:
        with source_path.open("r", encoding="utf-8-sig", newline="") as file:
            reader = csv.DictReader(file)
            fields = reader.fieldnames or []
            rows = list(reader)
        if "program_id" not in fields:
            raise ValueError(f"학습 CSV에 program_id 열이 없습니다: {source_path}")

        work_order = next(
            (row.get("work_order", "") for row in rows if row.get("work_order", "")),
            work_order_from_dataset_path(source_path),
        )
        configured_ids = OUTLIER_PROGRAM_IDS_BY_WORK_ORDER.get(work_order, set())
        excluded_rows = [row for row in rows if row.get("program_id") in configured_ids]
        kept_rows = [row for row in rows if row.get("program_id") not in configured_ids]
        found_ids = {row.get("program_id", "") for row in excluded_rows}

        filtered_path = output_root / "input_datasets" / "excluding_outliers" / feature_set / source_path.name
        write_csv(filtered_path, fields, kept_rows)
        filtered_paths.append(filtered_path)
        report_rows.append(
            {
                "feature_set": feature_set,
                "source_dataset": str(source_path),
                "filtered_dataset": str(filtered_path),
                "work_order": work_order,
                "input_rows": len(rows),
                "output_rows": len(kept_rows),
                "excluded_rows": len(excluded_rows),
                "excluded_program_ids": " | ".join(sorted(found_ids)),
                "configured_ids_not_in_dataset": " | ".join(sorted(configured_ids - found_ids)),
            }
        )
    return filtered_paths, report_rows


def write_outlier_filter_report(output_root: Path, policy: str, rows: list[dict[str, object]]) -> Path:
    """Save the outlier policy and the rows removed from each training input."""
    path = output_root / "outlier_filter_report.csv"
    fields = [
        "feature_set", "source_dataset", "filtered_dataset", "work_order", "input_rows",
        "output_rows", "excluded_rows", "excluded_program_ids", "configured_ids_not_in_dataset",
    ]
    write_csv(path, fields, rows)
    with (output_root / "outlier_filter_config.json").open("w", encoding="utf-8") as file:
        json.dump(
            {
                "outlier_policy": policy,
                "configured_outlier_program_ids": {
                    work_order: sorted(program_ids)
                    for work_order, program_ids in OUTLIER_PROGRAM_IDS_BY_WORK_ORDER.items()
                },
                "report": str(path),
            },
            file,
            ensure_ascii=False,
            indent=2,
        )
    return path


def validate_cv_alignment(first_path: Path, second_path: Path) -> None:
    """Verify both models used identical rows, folds, and targets."""
    first_rows = read_csv(first_path)
    second_rows = read_csv(second_path)
    actual_field = "actual_minutes" if first_rows and "actual_minutes" in first_rows[0] else "actual_seconds"
    identity_fields = ("work_order", "program_id", "fold", actual_field)
    first = [tuple(row[field] for field in identity_fields) for row in first_rows]
    second = [tuple(row[field] for field in identity_fields) for row in second_rows]
    if first != second:
        raise ValueError("Model 1 and Model 2 cross-validation rows or folds differ")


def sample_signature(dataset_paths: list[Path], target_column: str) -> tuple[tuple[str, str, str], ...]:
    """Identify the exact program rows used by one Feature-set training dataset."""
    signature = []
    for path in dataset_paths:
        for row in read_csv(path):
            signature.append((path.name, row.get("program_id", ""), row.get(target_column, "")))
    return tuple(sorted(signature))


def write_comparison(path: Path, metric_sources: list[tuple[str, str, str, int, Path]]) -> None:
    """Combine feature-set and process-mode metrics into one comparison CSV."""
    rows = []
    metric_fields = []
    for feature_set, process_mode, sample_group, sample_count, source in metric_sources:
        source_rows = read_csv(source)
        if source_rows and not metric_fields:
            metric_fields = list(source_rows[0])
        rows.extend(
            {
                "feature_set": feature_set,
                "process_mode": process_mode,
                "sample_group": sample_group,
                "sample_count": sample_count,
                **row,
            }
            for row in source_rows
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=["feature_set", "process_mode", "sample_group", "sample_count", *metric_fields])
        writer.writeheader()
        writer.writerows(rows)


def summarize_training_datasets(
    input_paths: list[Path], selected_paths: list[Path]
) -> list[dict[str, object]]:
    """Summarize rows before and after the selected outlier policy."""
    input_by_name = {path.name: path for path in input_paths}
    summary = []
    for selected_path in selected_paths:
        input_path = input_by_name.get(selected_path.name, selected_path)
        summary.append(
            {
                "work_order": work_order_from_dataset_path(selected_path),
                "input_dataset": str(input_path),
                "selected_dataset": str(selected_path),
                "input_rows": len(read_csv(input_path)),
                "selected_rows": len(read_csv(selected_path)),
            }
        )
    return sorted(summary, key=lambda row: str(row["work_order"]))


def summarize_applied_outliers(
    outlier_report_rows: list[dict[str, object]], feature_set: str
) -> list[dict[str, object]]:
    """Return the applied outlier rows for one Feature-set dataset."""
    summary = []
    for row in outlier_report_rows:
        if row["feature_set"] != feature_set:
            continue
        program_ids = [
            program_id
            for program_id in str(row["excluded_program_ids"]).split(" | ")
            if program_id
        ]
        summary.append(
            {
                "work_order": row["work_order"],
                "excluded_rows": row["excluded_rows"],
                "excluded_program_ids": program_ids,
                "configured_ids_not_in_dataset": [
                    program_id
                    for program_id in str(row["configured_ids_not_in_dataset"]).split(" | ")
                    if program_id
                ],
            }
        )
    return sorted(summary, key=lambda row: str(row["work_order"]))


def update_variant_config(
    config_path: Path,
    output_root: Path,
    feature_set: str,
    process_mode: str,
    sample_group: str,
    dataset_summary: list[dict[str, object]],
    args,
    outlier_report_rows: list[dict[str, object]],
    outlier_report_path: Path | None,
) -> dict:
    """Add Model 2 run selections and data summaries to one model config."""
    config = json.loads(config_path.read_text(encoding="utf-8"))
    config.update(
        {
            "run_name": output_root.name,
            "feature_set": feature_set,
            "feature_set_description": FEATURE_SET_LABELS.get(feature_set, feature_set),
            "sample_group": sample_group,
            "selected_options": {
                "target_column": args.target_column,
                "process_feature_mode": process_mode,
                "missing_feature_policy": args.missing_feature_policy,
                "outlier_policy": args.outlier_policy,
                "cross_validation_mode": args.cv_mode,
                "requested_folds": args.folds,
                "seed": args.seed,
            },
            "training_dataset_summary": dataset_summary,
            "input_rows_before_outlier_filter": sum(row["input_rows"] for row in dataset_summary),
            "selected_rows_after_outlier_filter": sum(row["selected_rows"] for row in dataset_summary),
            "applied_outliers": summarize_applied_outliers(outlier_report_rows, feature_set),
            "configured_outlier_program_ids": {
                work_order: sorted(program_ids)
                for work_order, program_ids in OUTLIER_PROGRAM_IDS_BY_WORK_ORDER.items()
            },
            "outlier_filter_report": str(outlier_report_path) if outlier_report_path else None,
            "run_summary_file": str(output_root / "run_summary.json"),
            "trained_models": ["baseline_median", "ridge", "elasticnet", "extra_trees"],
            "output_files": {
                "metrics": str(config_path.parent / "metrics.csv"),
                "cross_validation_predictions": str(config_path.parent / "cv_predictions.csv"),
                "ridge_model": str(config_path.parent / "models" / "ridge.pkl"),
                "elasticnet_model": str(config_path.parent / "models" / "elasticnet.pkl"),
                "extra_trees_model": str(config_path.parent / "models" / "extra_trees.pkl"),
            },
        }
    )
    config_path.write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")
    return config


def write_run_summary(
    output_root: Path,
    selected_feature_sets: list[str],
    process_modes: tuple[tuple[bool, str], ...],
    args,
    dataset_paths_by_feature_set: dict[str, list[Path]],
    input_dataset_paths_by_feature_set: dict[str, list[Path]],
    feature_set_sample_groups: dict[str, str],
    variant_configs: list[dict],
    outlier_report_rows: list[dict[str, object]],
    outlier_report_path: Path | None,
    comparison_path: Path,
) -> Path:
    """Write one visible summary of all selections and trained Model 2 variants."""
    feature_sets = {}
    for feature_set in selected_feature_sets:
        dataset_summary = summarize_training_datasets(
            input_dataset_paths_by_feature_set[feature_set],
            dataset_paths_by_feature_set[feature_set],
        )
        feature_sets[feature_set] = {
            "description": FEATURE_SET_LABELS.get(feature_set, feature_set),
            "sample_group": feature_set_sample_groups[feature_set],
            "input_rows_before_outlier_filter": sum(row["input_rows"] for row in dataset_summary),
            "selected_rows_after_outlier_filter": sum(row["selected_rows"] for row in dataset_summary),
            "datasets": dataset_summary,
        }

    variants = [
        {
            "feature_set": config["feature_set"],
            "process_feature_mode": config["process_mode"],
            "training_rows": config["rows"],
            "feature_count": config["feature_count"],
            "config_file": config["_config_file"],
        }
        for config in variant_configs
    ]
    summary = {
        "run_name": output_root.name,
        "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "script": str(Path(__file__).resolve()),
        "selected_options": {
            "target_column": args.target_column,
            "feature_sets": selected_feature_sets,
            "process_feature_modes": [mode for _, mode in process_modes],
            "missing_feature_policy": args.missing_feature_policy,
            "outlier_policy": args.outlier_policy,
            "cross_validation_mode": args.cv_mode,
            "requested_folds": args.folds,
            "seed": args.seed,
        },
        "feature_sets": feature_sets,
        "configured_outlier_program_ids": {
            work_order: sorted(program_ids)
            for work_order, program_ids in OUTLIER_PROGRAM_IDS_BY_WORK_ORDER.items()
        },
        "applied_outliers": {
            feature_set: summarize_applied_outliers(outlier_report_rows, feature_set)
            for feature_set in selected_feature_sets
        },
        "outlier_filter_report": str(outlier_report_path) if outlier_report_path else None,
        "trained_variants": variants,
        "comparison_file": str(comparison_path),
    }
    path = output_root / "run_summary.json"
    path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def backfill_run_summary(output_root: Path) -> Path:
    """Add summary metadata to an existing Model 2 result folder without retraining."""
    config_paths = sorted(output_root.glob("*/*/config.json"))
    if not config_paths:
        raise FileNotFoundError(f"No Model 2 config.json files found: {output_root}")

    outlier_report_path = output_root / "outlier_filter_report.csv"
    outlier_report_rows = read_csv(outlier_report_path) if outlier_report_path.is_file() else []
    configs = []
    input_paths_by_feature_set: dict[str, list[Path]] = {}
    selected_paths_by_feature_set: dict[str, list[Path]] = {}
    process_mode_options: dict[str, bool] = {}
    option_values = {}

    for config_path in config_paths:
        config = json.loads(config_path.read_text(encoding="utf-8"))
        feature_set = config.get("feature_set") or config_path.parent.parent.name
        process_mode = config.get("process_mode") or config_path.parent.name
        include_process = bool(config.get("include_process", process_mode == "with_process"))
        selected_paths = [Path(path) for path in config.get("datasets", [])]
        if not selected_paths:
            raise ValueError(f"Existing config has no dataset paths: {config_path}")
        process_mode_options[process_mode] = include_process

        source_paths = []
        for selected_path in selected_paths:
            report = next(
                (
                    row
                    for row in outlier_report_rows
                    if row["feature_set"] == feature_set
                    and Path(row["filtered_dataset"]) == selected_path
                ),
                None,
            )
            source_paths.append(Path(report["source_dataset"]) if report else selected_path)

        if feature_set in selected_paths_by_feature_set:
            if selected_paths_by_feature_set[feature_set] != selected_paths:
                raise ValueError(f"Feature set uses inconsistent datasets: {feature_set}")
            continue
        selected_paths_by_feature_set[feature_set] = selected_paths
        input_paths_by_feature_set[feature_set] = source_paths
        option_values = {
            "target_column": config.get("target_column", "run_minutes_total"),
            "missing_feature_policy": config.get("missing_feature_policy", "median"),
            "outlier_policy": "exclude" if outlier_report_rows else "include",
            "cv_mode": config.get("cv_mode", "kfold"),
            "folds": config.get("folds", 5),
            "seed": config.get("seed", 42),
        }

    target_column = option_values["target_column"]
    signatures: dict[tuple[tuple[str, str, str], ...], str] = {}
    feature_set_sample_groups = {}
    for feature_set, dataset_paths in selected_paths_by_feature_set.items():
        signature = sample_signature(dataset_paths, target_column)
        feature_set_sample_groups[feature_set] = signatures.setdefault(
            signature, f"sample_group_{len(signatures) + 1}"
        )

    args = argparse.Namespace(**option_values)
    for config_path in config_paths:
        existing = json.loads(config_path.read_text(encoding="utf-8"))
        feature_set = existing.get("feature_set") or config_path.parent.parent.name
        process_mode = existing.get("process_mode") or config_path.parent.name
        updated = update_variant_config(
            config_path,
            output_root,
            feature_set,
            process_mode,
            feature_set_sample_groups[feature_set],
            summarize_training_datasets(
                input_paths_by_feature_set[feature_set],
                selected_paths_by_feature_set[feature_set],
            ),
            args,
            outlier_report_rows,
            outlier_report_path if outlier_report_rows else None,
        )
        updated["_config_file"] = str(config_path)
        configs.append(updated)

    comparison_path = output_root / "feature_set_process_mode_metrics.csv"
    return write_run_summary(
        output_root,
        sorted(selected_paths_by_feature_set),
        tuple((include, mode) for mode, include in sorted(process_mode_options.items())),
        args,
        selected_paths_by_feature_set,
        input_paths_by_feature_set,
        feature_set_sample_groups,
        configs,
        outlier_report_rows,
        outlier_report_path if outlier_report_rows else None,
        comparison_path,
    )


def main() -> None:
    """Train selected Feature combinations and write sample-aware comparison metrics."""
    parser = argparse.ArgumentParser(
        description="Compare NC, NC-engineered, and acceleration Feature models with and without process Features."
    )
    parser.add_argument("--analysis-root", type=Path, default=ANALYSIS_BASE_ROOT)
    parser.add_argument("--dataset-root", type=Path)
    dataset_args = parser.add_mutually_exclusive_group()
    dataset_args.add_argument("--dataset", help="단일 작업번호")
    dataset_args.add_argument("--datasets", type=Path, nargs="+", help="통합 학습에 사용할 정확한 Feature CSV 경로 목록")
    parser.add_argument("--output-root", type=Path)
    parser.add_argument(
        "--backfill-run",
        type=Path,
        help="기존 모델 결과 폴더의 config.json 및 run_summary.json만 보완하고 재학습하지 않음",
    )
    parser.add_argument("--target-column", default="run_minutes_total", help="Target 열. 기본값: run_minutes_total")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--cv-mode", choices=("kfold", "group-kfold"), default="kfold")
    parser.add_argument("--alpha", type=float, default=10.0)
    parser.add_argument("--elasticnet-alpha", type=float, default=0.1)
    parser.add_argument("--l1-ratio", type=float, default=0.5)
    parser.add_argument("--extra-trees-estimators", type=int, default=300)
    parser.add_argument("--extra-trees-min-samples-leaf", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--missing-feature-policy", choices=("median", "drop"), default="median")
    parser.add_argument(
        "--outlier-policy",
        choices=("include", "exclude"),
        default="include",
        help="사전 지정된 이상치 프로그램 포함 여부. 기본값: include",
    )
    parser.add_argument("--interactive", action="store_true", help="실행 후 Feature 조합과 공정 Feature 옵션을 선택")
    args = parser.parse_args()
    if args.backfill_run:
        print(f"run_summary={backfill_run_summary(args.backfill_run)}")
        return

    model_paths = get_model_paths(args.analysis_root, "model2")
    dataset_root = args.dataset_root or model_paths.datasets_root
    available_inputs = resolve_training_files(dataset_root, args.dataset, args.datasets)
    available_feature_sets = list(available_inputs)
    interactive = args.interactive or len(sys.argv) == 1
    selected_feature_sets = select_feature_sets(available_feature_sets) if interactive else available_feature_sets
    process_modes = select_process_modes() if interactive else PROCESS_MODE_OPTIONS["3"]
    args.missing_feature_policy = select_missing_feature_policy() if interactive else args.missing_feature_policy
    args.outlier_policy = select_outlier_policy() if interactive else args.outlier_policy
    input_dataset_paths_by_feature_set = {
        feature_set: available_inputs[feature_set]
        for feature_set in selected_feature_sets
    }
    run_name = args.dataset if args.dataset else "total"
    output_root = args.output_root or create_run_dir(model_paths.models_root, run_name)
    dataset_paths_by_feature_set = dict(input_dataset_paths_by_feature_set)
    outlier_report_rows = []
    if args.outlier_policy == "exclude":
        filtered_dataset_paths = {}
        for feature_set, dataset_paths in dataset_paths_by_feature_set.items():
            filtered_paths, report_rows = exclude_configured_outliers(
                dataset_paths, output_root, feature_set
            )
            filtered_dataset_paths[feature_set] = filtered_paths
            outlier_report_rows.extend(report_rows)
        dataset_paths_by_feature_set = filtered_dataset_paths
        outlier_report_path = write_outlier_filter_report(
            output_root, args.outlier_policy, outlier_report_rows
        )
    else:
        outlier_report_path = None
    args.target_column = resolve_target_column(next(iter(dataset_paths_by_feature_set.values())), args.target_column)

    signatures: dict[tuple[tuple[str, str, str], ...], str] = {}
    sample_counts: dict[str, int] = {}
    feature_set_sample_groups: dict[str, str] = {}
    for feature_set, dataset_paths in dataset_paths_by_feature_set.items():
        signature = sample_signature(dataset_paths, args.target_column)
        sample_group = signatures.setdefault(signature, f"sample_group_{len(signatures) + 1}")
        sample_counts[sample_group] = len(signature)
        feature_set_sample_groups[feature_set] = sample_group

    trained = []
    variant_configs = []
    for feature_set, dataset_paths in dataset_paths_by_feature_set.items():
        sample_group = feature_set_sample_groups[feature_set]
        dataset_summary = summarize_training_datasets(
            input_dataset_paths_by_feature_set[feature_set],
            dataset_paths,
        )
        for include_process, process_mode in process_modes:
            paths = run_training(
                dataset_paths,
                output_root / feature_set / process_mode,
                args,
                include_process,
            )
            config = update_variant_config(
                paths["config"],
                output_root,
                feature_set,
                process_mode,
                sample_group,
                dataset_summary,
                args,
                outlier_report_rows,
                outlier_report_path,
            )
            config["_config_file"] = str(paths["config"])
            variant_configs.append(config)
            trained.append((feature_set, process_mode, sample_group, paths))

    grouped_trained: dict[str, list[dict[str, Path]]] = {}
    for _, _, sample_group, paths in trained:
        grouped_trained.setdefault(sample_group, []).append(paths)
    for group_paths in grouped_trained.values():
        reference = group_paths[0]["predictions"]
        for paths in group_paths[1:]:
            validate_cv_alignment(reference, paths["predictions"])
    comparison_path = output_root / "feature_set_process_mode_metrics.csv"
    write_comparison(
        comparison_path,
        [
            (feature_set, process_mode, sample_group, sample_counts[sample_group], paths["metrics"])
            for feature_set, process_mode, sample_group, paths in trained
        ],
    )
    run_summary_path = write_run_summary(
        output_root,
        selected_feature_sets,
        process_modes,
        args,
        dataset_paths_by_feature_set,
        input_dataset_paths_by_feature_set,
        feature_set_sample_groups,
        variant_configs,
        outlier_report_rows,
        outlier_report_path,
        comparison_path,
    )
    print(f"comparison={comparison_path}")
    print(f"run_summary={run_summary_path}")
    if outlier_report_path:
        print(f"outlier_filter_report={outlier_report_path}")


if __name__ == "__main__":
    main()
