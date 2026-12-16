"""Model 1: train an NC-only regression model for total program run time.

실행 순서
---------
1) 최신 매칭 Target과 학습용 CSV를 먼저 생성한다.

   python "D:\\toolpath\\code\\02_validate\\detect_program_cycles.py" --dataset 26M2270D_F03
   python "D:\\toolpath\\code\\03_build\\build_cycle_target.py" --dataset 26M2270D_F03
   python "D:\\toolpath\\code\\03_build\\build_training_dataset.py"

2) 파이프라인에서 통합 모델을 학습하면 선택된 CSV 경로를 --datasets로 전달한다.
   직접 실행할 때도 --datasets에 파일 경로를 여러 개 지정할 수 있다.
   --dataset과 --datasets를 생략한 직접 실행은 기존 CSV 폴더 탐색을 사용한다.

   python "D:\\toolpath\\code\\05_model\\model1\\train_model1.py" --analysis-root "D:\\toolpath\\analysis"

특정 작업번호 하나만 학습하려면:

   python "D:\\toolpath\\code\\05_model\\model1\\train_model1.py" --dataset "D:\\toolpath\\analysis\\model1\\datasets\\model1_training_26M2270D_F03.csv"

기본 모델
---------
- 입력: NC 파일에서 추출한 수치형 Feature와 공정명 원-핫 인코딩(포함/제외 두 Variant)
- Target: model1_training_<작업번호>.csv의 run_minutes_total
  (학습 CSV에 없으면 Model 1 학습 데이터 생성 단계를 다시 실행)
- 모델: 중앙값 기준, Ridge, ElasticNet, ExtraTrees 회귀를 비교
- 검증: seed가 고정된 5-Fold 교차검증
- 선택 검증: --cv-mode group-kfold로 작업번호 단위 GroupKFold
- program_id, program_file, 작업번호별 공정 숫자 코드는 입력에서 제외

추가 모델은 scikit-learn이 필요하다.

   python -m pip install scikit-learn

주요 결과 파일
--------------
- 전체 데이터셋: model1/models/standard/global/<cv-mode>/run_N/
- 단일 데이터셋: model1/models/standard/by_work_order/<작업번호>/kfold/run_N/
- 각 Variant 아래 models, weights, config.json, metrics.csv, cv_predictions.csv를 저장한다.
- 실행할 때 공정명 포함 모델과 공정명 제외 모델을 모두 같은 Fold로 학습한다.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import pickle
import random
import re
import sys
from pathlib import Path


CODE_ROOT = Path(__file__).resolve().parents[2]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from common.paths import ANALYSIS_BASE_ROOT, MODEL2_DATASET_PREFIX, get_model_paths, require_training_datasets  # noqa: E402


DEFAULT_ANALYSIS_ROOT = ANALYSIS_BASE_ROOT
# 기존 CSV에 남은 작업번호별 숫자 코드도 학습 입력에서 제외한다.
IDENTIFIER_FIELDS = {
    "work_order",
    "program_file",
    "program_id",
    "process_folder",
    "run_seconds_total",
    "run_minutes_total",
    "run_hours_total",
    "process_folder_code",
}
UNKNOWN_PROCESS = "__unknown__"


def create_numbered_run_dir(base_dir: Path) -> Path:
    """Create the next zero-padded run_### directory below one output category."""
    base_dir = Path(base_dir)
    run_number = 1
    while (base_dir / f"run_{run_number:03d}").exists():
        run_number += 1
    run_dir = base_dir / f"run_{run_number:03d}"
    run_dir.mkdir(parents=True, exist_ok=False)
    return run_dir


def to_float(value):
    """Convert a CSV value to a finite float or None."""
    try:
        number = float(str("" if value is None else value).strip())
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def read_dataset(path, target_column):
    """Read the training CSV and validate the target column."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Training dataset not found: {path}")
    with path.open("r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        fields = reader.fieldnames or []
        if target_column not in fields:
            raise ValueError(f"Training dataset missing target column: {target_column}")
        rows = list(reader)
    if not rows:
        raise ValueError("Training dataset is empty")
    return fields, rows


def resolve_target_column(dataset_paths, requested="run_minutes_total"):
    """Require one explicit Target column in every training CSV."""
    target_column = requested or "run_minutes_total"
    missing_paths = []
    for path in dataset_paths:
        with Path(path).open("r", encoding="utf-8-sig", newline="") as fh:
            if target_column not in set(next(csv.reader(fh), [])):
                missing_paths.append(str(path))
    if missing_paths:
        raise ValueError(
            f"학습 CSV에 {target_column} 열이 없습니다. Model 1 학습 데이터 생성 단계를 다시 실행하세요: "
            + ", ".join(missing_paths)
        )
    return target_column


def discover_training_datasets(analysis_root):
    """Find work-order training CSVs in the shared Model 1 dataset folder."""
    datasets_root = get_model_paths(analysis_root, "model1").datasets_root
    return sorted(
        path
        for path in datasets_root.glob("model1_training_*.csv")
        if path.is_file()
    )


def work_order_from_dataset_path(path):
    """Extract the work-order name from a suffixed training filename."""
    stem = Path(path).stem
    return stem.removeprefix("model1_training_").removeprefix(MODEL2_DATASET_PREFIX)


def load_training_datasets(paths, target_column):
    """Load and combine training CSVs while retaining each work-order name."""
    combined_fields = []
    combined_rows = []
    for path in paths:
        fields, rows = read_dataset(path, target_column)
        for field in fields:
            if field not in combined_fields:
                combined_fields.append(field)
        work_order = work_order_from_dataset_path(path)
        for row in rows:
            # 통합 CSV는 행의 work_order를, 개별 CSV는 파일명을 그룹 기준으로 사용한다.
            row["_work_order"] = str(row.get("work_order") or work_order).strip()
        combined_rows.extend(rows)
    if not combined_rows:
        raise ValueError("No training rows were found")
    return combined_fields, combined_rows


def normalize_process_name(value):
    """Unify process labels that differ only in spacing or letter case."""
    name = re.sub(r"\s+", "", str(value or "")).casefold()
    return name or UNKNOWN_PROCESS


def build_feature_matrix(rows, fields, target_column, include_process):
    """Build numeric NC features and optional one-hot process features."""
    numeric_fields = []
    for field in fields:
        if field in IDENTIFIER_FIELDS or field == target_column:
            continue
        if any(to_float(row.get(field)) is not None for row in rows):
            numeric_fields.append(field)

    process_values = []
    if include_process:
        process_values = sorted(
            {normalize_process_name(row.get("process_folder")) for row in rows}
            | {UNKNOWN_PROCESS}
        )

    feature_names = list(numeric_fields) + [f"process_folder={value}" for value in process_values]
    matrix = []
    targets = []
    metadata = []
    for row in rows:
        values = [to_float(row.get(field)) for field in numeric_fields]
        if include_process:
            process = normalize_process_name(row.get("process_folder"))
            values.extend(1.0 if process == value else 0.0 for value in process_values)
        target = to_float(row.get(target_column))
        if target is None or target < 0:
            continue
        matrix.append(values)
        targets.append(target)
        metadata.append(
            {
                "program_id": row.get("program_id", ""),
                "program_file": row.get("program_file", ""),
                "process_folder": row.get("process_folder", ""),
                "work_order": row.get("_work_order", ""),
            }
        )

    if not matrix or not feature_names:
        raise ValueError("No usable feature rows or columns were found")
    return feature_names, matrix, targets, metadata


def apply_missing_feature_policy(feature_names, matrix, policy):
    """Keep all Features or remove columns containing any blank training value."""
    if policy == "median":
        return feature_names, matrix, []
    if policy != "drop":
        raise ValueError(f"Unknown missing_feature_policy: {policy}")

    kept_indices = [
        index
        for index in range(len(feature_names))
        if all(row[index] is not None for row in matrix)
    ]
    dropped_features = [feature for index, feature in enumerate(feature_names) if index not in kept_indices]
    if not kept_indices:
        raise ValueError("All Features contain missing values under missing_feature_policy=drop")
    return (
        [feature_names[index] for index in kept_indices],
        [[row[index] for index in kept_indices] for row in matrix],
        dropped_features,
    )


def median(values):
    """Return the median of a non-empty numeric list."""
    ordered = sorted(values)
    middle = len(ordered) // 2
    if len(ordered) % 2:
        return ordered[middle]
    return (ordered[middle - 1] + ordered[middle]) / 2.0


def fit_preprocessor(matrix):
    """Fit median imputation and standardization on training rows only."""
    column_count = len(matrix[0])
    medians = []
    means = []
    scales = []
    for column in range(column_count):
        observed = [row[column] for row in matrix if row[column] is not None]
        fill = median(observed) if observed else 0.0
        filled = [value if value is not None else fill for value in observed]
        mean = sum(filled) / len(filled) if filled else 0.0
        variance = sum((value - mean) ** 2 for value in filled) / len(filled) if filled else 0.0
        scale = math.sqrt(variance) or 1.0
        medians.append(fill)
        means.append(mean)
        scales.append(scale)
    return {"medians": medians, "means": means, "scales": scales}


def transform_matrix(matrix, preprocessor):
    """Impute and standardize a feature matrix with a fitted preprocessor."""
    medians = preprocessor["medians"]
    means = preprocessor["means"]
    scales = preprocessor["scales"]
    transformed = []
    for row in matrix:
        transformed.append(
            [
                ((value if value is not None else medians[index]) - means[index]) / scales[index]
                for index, value in enumerate(row)
            ]
        )
    return transformed


def solve_linear_system(matrix, vector):
    """Solve a regularized linear system using Gaussian elimination."""
    size = len(vector)
    augmented = [list(matrix[row]) + [vector[row]] for row in range(size)]
    for column in range(size):
        pivot = max(range(column, size), key=lambda row: abs(augmented[row][column]))
        if abs(augmented[pivot][column]) < 1e-12:
            raise ValueError("Ridge system is singular")
        augmented[column], augmented[pivot] = augmented[pivot], augmented[column]
        pivot_value = augmented[column][column]
        augmented[column] = [value / pivot_value for value in augmented[column]]
        for row in range(size):
            if row == column:
                continue
            factor = augmented[row][column]
            if factor == 0:
                continue
            augmented[row] = [
                current - factor * pivot_value
                for current, pivot_value in zip(augmented[row], augmented[column])
            ]
    return [augmented[row][-1] for row in range(size)]


def fit_ridge(matrix, targets, alpha):
    """Fit a ridge regression model with an unregularized intercept."""
    feature_count = len(matrix[0])
    size = feature_count + 1
    gram = [[0.0] * size for _ in range(size)]
    cross = [0.0] * size
    for row, target in zip(matrix, targets):
        values = [1.0] + row
        for left in range(size):
            cross[left] += values[left] * target
            for right in range(size):
                gram[left][right] += values[left] * values[right]
    for index in range(1, size):
        gram[index][index] += alpha
    return solve_linear_system(gram, cross)


def predict(matrix, coefficients):
    """Predict target values from a fitted intercept and coefficients."""
    return [coefficients[0] + sum(value * coefficient for value, coefficient in zip(row, coefficients[1:])) for row in matrix]


def load_sklearn_models():
    """Load ElasticNet and ExtraTrees classes with a clear dependency error."""
    try:
        from sklearn.ensemble import ExtraTreesRegressor
        from sklearn.linear_model import ElasticNet
    except ImportError as exc:
        raise RuntimeError(
            "ElasticNet과 ExtraTrees를 사용하려면 scikit-learn을 설치하세요: "
            "python -m pip install scikit-learn"
        ) from exc
    return ElasticNet, ExtraTreesRegressor


def regression_metrics(actual, predicted):
    """Calculate absolute, percentage and R-squared regression metrics."""
    errors = [prediction - target for target, prediction in zip(actual, predicted)]
    mae = sum(abs(error) for error in errors) / len(errors)
    rmse = math.sqrt(sum(error * error for error in errors) / len(errors))
    mean_actual = sum(actual) / len(actual)
    total_sum = sum((target - mean_actual) ** 2 for target in actual)
    r2 = 1.0 - sum(error * error for error in errors) / total_sum if total_sum else None
    nonzero_actual = [
        (target, prediction)
        for target, prediction in zip(actual, predicted)
        if abs(target) > 1e-12
    ]
    mape = (
        sum(abs((prediction - target) / target) for target, prediction in nonzero_actual)
        / len(nonzero_actual)
        * 100.0
        if nonzero_actual
        else None
    )
    smape_terms = [
        2.0 * abs(prediction - target) / (abs(target) + abs(prediction))
        for target, prediction in zip(actual, predicted)
        if abs(target) + abs(prediction) > 1e-12
    ]
    smape = sum(smape_terms) / len(smape_terms) * 100.0 if smape_terms else None
    actual_total = sum(abs(target) for target in actual)
    wape = sum(abs(error) for error in errors) / actual_total * 100.0 if actual_total else None
    return {
        "mae": mae,
        "rmse": rmse,
        "mape_percent": mape,
        "smape_percent": smape,
        "wape_percent": wape,
        "r2": r2,
    }


def make_folds(row_count, fold_count, seed):
    """Create deterministic shuffled validation folds."""
    if fold_count < 2:
        raise ValueError("folds must be at least 2")
    indices = list(range(row_count))
    random.Random(seed).shuffle(indices)
    fold_count = min(fold_count, row_count)
    return [indices[start::fold_count] for start in range(fold_count)]


def make_validation_folds(metadata, fold_count, seed, cv_mode):
    """Create row-based K-Fold or work-order-based GroupKFold validation indices."""
    if cv_mode == "kfold":
        return make_folds(len(metadata), fold_count, seed)
    if cv_mode != "group-kfold":
        raise ValueError(f"Unknown cv_mode: {cv_mode}")
    if fold_count < 2:
        raise ValueError("folds must be at least 2")

    groups = [str(row.get("work_order") or "").strip() for row in metadata]
    unique_groups = sorted(set(groups))
    if "" in unique_groups:
        raise ValueError("GroupKFold requires a work_order for every row")
    if len(unique_groups) < 2:
        raise ValueError("GroupKFold requires at least two work orders")

    from sklearn.model_selection import GroupKFold

    splitter = GroupKFold(n_splits=min(fold_count, len(unique_groups)))
    return [validation.tolist() for _, validation in splitter.split(metadata, groups=groups)]


def build_imputation_rows(matrix, metadata, feature_names, preprocessor, evaluation, fold, data_split):
    """Record every blank Feature value replaced with a training-derived median."""
    rows = []
    for values, row_metadata in zip(matrix, metadata):
        for index, value in enumerate(values):
            if value is not None:
                continue
            rows.append(
                {
                    "evaluation": evaluation,
                    "fold": fold,
                    "data_split": data_split,
                    "work_order": row_metadata.get("work_order", ""),
                    "program_id": row_metadata.get("program_id", ""),
                    "program_file": row_metadata.get("program_file", ""),
                    "process_folder": row_metadata.get("process_folder", ""),
                    "feature": feature_names[index],
                    "original_value": "",
                    "imputed_value": preprocessor["medians"][index],
                }
            )
    return rows


def evaluate_cv(matrix, targets, metadata, feature_names, folds, alpha, elasticnet_alpha, l1_ratio, extra_trees_estimators, extra_trees_min_samples_leaf, seed, cv_mode, target_unit):
    """Evaluate all models with row-based K-Fold or work-order GroupKFold."""
    ElasticNet, ExtraTreesRegressor = load_sklearn_models()
    all_indices = set(range(len(targets)))
    predictions = []
    imputation_rows = []
    folds_data = make_validation_folds(metadata, folds, seed, cv_mode)
    for fold_number, validation_indices in enumerate(folds_data, start=1):
        train_indices = sorted(all_indices - set(validation_indices))
        train_matrix = [matrix[index] for index in train_indices]
        validation_matrix = [matrix[index] for index in validation_indices]
        train_targets = [targets[index] for index in train_indices]
        validation_targets = [targets[index] for index in validation_indices]
        preprocessor = fit_preprocessor(train_matrix)
        imputation_rows.extend(
            build_imputation_rows(
                train_matrix,
                [metadata[index] for index in train_indices],
                feature_names,
                preprocessor,
                "cross_validation",
                fold_number,
                "train",
            )
        )
        imputation_rows.extend(
            build_imputation_rows(
                validation_matrix,
                [metadata[index] for index in validation_indices],
                feature_names,
                preprocessor,
                "cross_validation",
                fold_number,
                "validation",
            )
        )
        scaled_train = transform_matrix(train_matrix, preprocessor)
        scaled_validation = transform_matrix(validation_matrix, preprocessor)
        # Fold별 학습 데이터로만 전처리하여 검증 데이터 정보가 학습에 섞이지 않게 한다.
        coefficients = fit_ridge(scaled_train, train_targets, alpha)
        ridge_predictions = predict(scaled_validation, coefficients)
        elasticnet = ElasticNet(
            alpha=elasticnet_alpha,
            l1_ratio=l1_ratio,
            max_iter=20000,
            random_state=seed,
        )
        elasticnet.fit(scaled_train, train_targets)
        elasticnet_predictions = elasticnet.predict(scaled_validation).tolist()
        extra_trees = ExtraTreesRegressor(
            n_estimators=extra_trees_estimators,
            min_samples_leaf=extra_trees_min_samples_leaf,
            max_features=1.0,
            random_state=seed,
            n_jobs=-1,
        )
        extra_trees.fit(scaled_train, train_targets)
        extra_trees_predictions = extra_trees.predict(scaled_validation).tolist()
        median_prediction = median(train_targets)
        for index, actual, ridge_prediction, elasticnet_prediction, extra_trees_prediction in zip(
            validation_indices,
            validation_targets,
            ridge_predictions,
            elasticnet_predictions,
            extra_trees_predictions,
        ):
            predictions.append(
                {
                    **metadata[index],
                    "fold": fold_number,
                    f"actual_{target_unit}": actual,
                    f"baseline_median_{target_unit}": median_prediction,
                    f"ridge_{target_unit}": ridge_prediction,
                    f"elasticnet_{target_unit}": elasticnet_prediction,
                    f"extra_trees_{target_unit}": extra_trees_prediction,
                }
            )

    return predictions, imputation_rows


def write_csv(path, fieldnames, rows):
    """Write rows to a UTF-8 CSV file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def train_model(dataset_paths, output_dir, model_path, metrics_path, predictions_path, coefficients_path, config_path, target_column, include_process, folds, alpha, elasticnet_alpha, l1_ratio, extra_trees_estimators, extra_trees_min_samples_leaf, seed, cv_mode="kfold", missing_feature_policy="median"):
    """Train and evaluate the total-machining-time Model 1 PoC."""
    fields, rows = load_training_datasets(dataset_paths, target_column)
    work_orders = sorted({row.get("_work_order", "") for row in rows if row.get("_work_order", "")})
    feature_names, matrix, targets, metadata = build_feature_matrix(rows, fields, target_column, include_process)
    feature_names, matrix, dropped_features = apply_missing_feature_policy(feature_names, matrix, missing_feature_policy)
    if len(targets) < 3:
        raise ValueError("At least three valid training rows are required")
    target_unit = "minutes" if target_column == "run_minutes_total" else "seconds"

    cv_predictions, imputation_rows = evaluate_cv(
        matrix,
        targets,
        metadata,
        feature_names,
        folds,
        alpha,
        elasticnet_alpha,
        l1_ratio,
        extra_trees_estimators,
        extra_trees_min_samples_leaf,
        seed,
        cv_mode,
        target_unit,
    )
    actual_fold_count = max(row["fold"] for row in cv_predictions)
    metric_rows = []
    for model_name, prediction_field in [
        ("baseline_median", f"baseline_median_{target_unit}"),
        ("ridge", f"ridge_{target_unit}"),
        ("elasticnet", f"elasticnet_{target_unit}"),
        ("extra_trees", f"extra_trees_{target_unit}"),
    ]:
        actual = [row[f"actual_{target_unit}"] for row in cv_predictions]
        predicted = [row[prediction_field] for row in cv_predictions]
        metrics = regression_metrics(actual, predicted)
        metric_rows.append(
            {
                "model": model_name,
                "evaluation": "group_kfold_cv" if cv_mode == "group-kfold" else "shuffled_kfold_cv",
                "rows": len(actual),
                "folds": actual_fold_count,
                f"mae_{target_unit}": metrics["mae"],
                f"rmse_{target_unit}": metrics["rmse"],
                "mape_percent": metrics["mape_percent"],
                "smape_percent": metrics["smape_percent"],
                "wape_percent": metrics["wape_percent"],
                "r2": metrics["r2"],
            }
        )

    # 성능 평가 후 전체 학습 데이터로 최종 배포 모델을 다시 학습한다.
    final_preprocessor = fit_preprocessor(matrix)
    imputation_rows.extend(
        build_imputation_rows(
            matrix,
            metadata,
            feature_names,
            final_preprocessor,
            "final_model",
            "final",
            "train",
        )
    )
    scaled_matrix = transform_matrix(matrix, final_preprocessor)
    final_coefficients = fit_ridge(scaled_matrix, targets, alpha)
    ElasticNet, ExtraTreesRegressor = load_sklearn_models()
    final_elasticnet = ElasticNet(
        alpha=elasticnet_alpha,
        l1_ratio=l1_ratio,
        max_iter=20000,
        random_state=seed,
    )
    final_elasticnet.fit(scaled_matrix, targets)
    final_extra_trees = ExtraTreesRegressor(
        n_estimators=extra_trees_estimators,
        min_samples_leaf=extra_trees_min_samples_leaf,
        max_features=1.0,
        random_state=seed,
        n_jobs=-1,
    )
    final_extra_trees.fit(scaled_matrix, targets)
    model_payload = {
        "model_type": "ridge",
        "target_column": target_column,
        "feature_names": feature_names,
        "preprocessor": final_preprocessor,
        "coefficients": final_coefficients,
        "include_process": include_process,
        "alpha": alpha,
    }

    model_path.parent.mkdir(parents=True, exist_ok=True)
    with model_path.open("wb") as fh:
        pickle.dump(model_payload, fh)

    elasticnet_model_path = output_dir / "models" / "elasticnet.pkl"
    elasticnet_model_path.parent.mkdir(parents=True, exist_ok=True)
    with elasticnet_model_path.open("wb") as fh:
        pickle.dump(
            {
                "model_type": "elasticnet",
                "target_column": target_column,
                "feature_names": feature_names,
                "preprocessor": final_preprocessor,
                "model": final_elasticnet,
                "include_process": include_process,
                "alpha": elasticnet_alpha,
                "l1_ratio": l1_ratio,
            },
            fh,
        )

    extra_trees_model_path = output_dir / "models" / "extra_trees.pkl"
    with extra_trees_model_path.open("wb") as fh:
        pickle.dump(
            {
                "model_type": "extra_trees",
                "target_column": target_column,
                "feature_names": feature_names,
                "preprocessor": final_preprocessor,
                "model": final_extra_trees,
                "include_process": include_process,
                "n_estimators": extra_trees_estimators,
                "min_samples_leaf": extra_trees_min_samples_leaf,
            },
            fh,
        )

    write_csv(
        metrics_path,
        [
            "model",
            "evaluation",
            "rows",
            "folds",
            f"mae_{target_unit}",
            f"rmse_{target_unit}",
            "mape_percent",
            "smape_percent",
            "wape_percent",
            "r2",
        ],
        metric_rows,
    )
    write_csv(
        predictions_path,
        [
            "work_order",
            "program_id",
            "program_file",
            "process_folder",
            "fold",
            f"actual_{target_unit}",
            f"baseline_median_{target_unit}",
            f"ridge_{target_unit}",
            f"elasticnet_{target_unit}",
            f"extra_trees_{target_unit}",
        ],
        cv_predictions,
    )
    imputation_log_path = output_dir / "imputation_log.csv"
    write_csv(
        imputation_log_path,
        [
            "evaluation",
            "fold",
            "data_split",
            "work_order",
            "program_id",
            "program_file",
            "process_folder",
            "feature",
            "original_value",
            "imputed_value",
        ],
        imputation_rows,
    )
    write_csv(
        coefficients_path,
        ["feature", "coefficient", "absolute_coefficient"],
        sorted(
            [
                {
                    "feature": feature,
                    "coefficient": coefficient,
                    "absolute_coefficient": abs(coefficient),
                }
                for feature, coefficient in zip(feature_names, final_coefficients[1:])
            ],
            key=lambda row: row["absolute_coefficient"],
            reverse=True,
        ),
    )
    elasticnet_coefficients_path = output_dir / "weights" / "elasticnet_coefficients.csv"
    write_csv(
        elasticnet_coefficients_path,
        ["feature", "coefficient", "absolute_coefficient"],
        sorted(
            [
                {
                    "feature": feature,
                    "coefficient": coefficient,
                    "absolute_coefficient": abs(coefficient),
                }
                for feature, coefficient in zip(feature_names, final_elasticnet.coef_)
            ],
            key=lambda row: row["absolute_coefficient"],
            reverse=True,
        ),
    )
    extra_trees_importances_path = output_dir / "weights" / "extra_trees_importances.csv"
    write_csv(
        extra_trees_importances_path,
        ["feature", "importance"],
        sorted(
            [
                {"feature": feature, "importance": importance}
                for feature, importance in zip(feature_names, final_extra_trees.feature_importances_)
            ],
            key=lambda row: row["importance"],
            reverse=True,
        ),
    )
    config = {
        "datasets": [str(path) for path in dataset_paths],
        "work_orders": work_orders,
        "target_column": target_column,
        "rows": len(targets),
        "feature_count": len(feature_names),
        "features": feature_names,
        "include_process": include_process,
        "process_mode": "with_process" if include_process else "without_process",
        "missing_feature_policy": missing_feature_policy,
        "dropped_missing_features": dropped_features,
        "folds": actual_fold_count,
        "cv_mode": cv_mode,
        "alpha": alpha,
        "elasticnet_alpha": elasticnet_alpha,
        "elasticnet_l1_ratio": l1_ratio,
        "extra_trees_estimators": extra_trees_estimators,
        "extra_trees_min_samples_leaf": extra_trees_min_samples_leaf,
        "imputation_log": str(imputation_log_path),
        "cross_validation_imputation_cells": sum(row["evaluation"] == "cross_validation" for row in imputation_rows),
        "final_model_imputation_cells": sum(row["evaluation"] == "final_model" for row in imputation_rows),
        "seed": seed,
    }
    config_path.parent.mkdir(parents=True, exist_ok=True)
    config_path.write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"rows={len(targets)}")
    print(f"datasets={len(dataset_paths)}")
    print(f"work_orders={', '.join(work_orders)}")
    print(f"features={len(feature_names)}")
    print(f"target={target_column}")
    print(f"cv_mode={cv_mode}")
    print(f"model={model_path}")
    print(f"metrics={metrics_path}")
    print(f"predictions={predictions_path}")
    print(f"imputation_log={imputation_log_path}")
    print(f"coefficients={coefficients_path}")
    print(f"elasticnet_model={elasticnet_model_path}")
    print(f"extra_trees_model={extra_trees_model_path}")
    print(f"elasticnet_coefficients={elasticnet_coefficients_path}")
    print(f"extra_trees_importances={extra_trees_importances_path}")


def read_metric_rows(path):
    """Read metric rows for the process-mode comparison file."""
    with Path(path).open("r", encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


def write_process_mode_comparison(path, metric_sources):
    """Combine with-process and without-process metrics into one CSV."""
    rows = []
    metric_fields = []
    for process_mode, metric_path in metric_sources:
        source_rows = read_metric_rows(metric_path)
        if source_rows and not metric_fields:
            metric_fields = list(source_rows[0])
        rows.extend({"process_mode": process_mode, **row} for row in source_rows)
    write_csv(path, ["process_mode", *metric_fields], rows)


def main():
    """Train both process-aware and process-independent Model 1 variants."""
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--analysis-root", type=Path, default=DEFAULT_ANALYSIS_ROOT, help="작업번호 폴더들이 있는 analysis 루트")
    dataset_args = parser.add_mutually_exclusive_group()
    dataset_args.add_argument("--dataset", type=Path, help="단일 학습 CSV 경로")
    dataset_args.add_argument("--datasets", type=Path, nargs="+", help="통합 학습에 사용할 정확한 CSV 경로 목록")
    parser.add_argument("--output-dir", type=Path, default=None, help="모델 결과 저장 폴더")
    parser.add_argument("--target-column", default="run_minutes_total", help="Target 열. 기본값: run_minutes_total")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--cv-mode", choices=("kfold", "group-kfold"), default="kfold")
    parser.add_argument("--alpha", type=float, default=10.0)
    parser.add_argument("--elasticnet-alpha", type=float, default=0.1)
    parser.add_argument("--l1-ratio", type=float, default=0.5, help="ElasticNet의 L1 비율(0=Ridge, 1=Lasso)")
    parser.add_argument("--extra-trees-estimators", type=int, default=300)
    parser.add_argument("--extra-trees-min-samples-leaf", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--missing-feature-policy", choices=("median", "drop"), default="median")
    args = parser.parse_args()

    if args.dataset:
        dataset_paths = [args.dataset]
    elif args.datasets:
        dataset_paths = require_training_datasets(args.datasets)
    else:
        dataset_paths = discover_training_datasets(args.analysis_root)
        if not dataset_paths:
            raise FileNotFoundError(
                f"학습용 CSV를 찾지 못했습니다: {args.analysis_root}/model1/datasets/model1_training_*.csv"
            )
    target_column = resolve_target_column(dataset_paths, args.target_column)
    if args.dataset and args.cv_mode == "group-kfold":
        raise ValueError("단일 작업번호는 group-kfold를 사용할 수 없습니다. 전체 작업번호 통합 학습을 사용하세요")

    if args.dataset:
        run_root = (
            get_model_paths(args.analysis_root, "model1").models_root
            / "standard"
            / "by_work_order"
            / work_order_from_dataset_path(args.dataset)
            / "kfold"
        )
    else:
        run_root = (
            get_model_paths(args.analysis_root, "model1").models_root
            / "standard"
            / "global"
            / args.cv_mode
        )
    output_dir = args.output_dir or create_numbered_run_dir(run_root)
    metric_sources = []
    for include_process, process_mode in ((True, "with_process"), (False, "without_process")):
        variant_dir = output_dir / process_mode
        metric_path = variant_dir / "metrics.csv"
        train_model(
            dataset_paths,
            variant_dir,
            variant_dir / "models" / "ridge.pkl",
            metric_path,
            variant_dir / "cv_predictions.csv",
            variant_dir / "weights" / "ridge_coefficients.csv",
            variant_dir / "config.json",
            target_column,
            include_process,
            args.folds,
            args.alpha,
            args.elasticnet_alpha,
            args.l1_ratio,
            args.extra_trees_estimators,
            args.extra_trees_min_samples_leaf,
            args.seed,
            cv_mode=args.cv_mode,
            missing_feature_policy=args.missing_feature_policy,
        )
        metric_sources.append((process_mode, metric_path))
    comparison_path = output_dir / "process_mode_metrics.csv"
    write_process_mode_comparison(comparison_path, metric_sources)
    print(f"comparison={comparison_path}")


if __name__ == "__main__":
    main()
