"""Create Model 1 feature-impact and prediction diagnostic charts.

실행:
    전체 작업번호 통합 모델:
    python "C:\\Users\\admin\\Desktop\\toolpath\\code\\05_model\\visualize_model1.py"

    특정 작업번호 모델:
    python "C:\\Users\\admin\\Desktop\\toolpath\\code\\05_model\\visualize_model1.py" --dataset "C:\\Users\\admin\\Desktop\\toolpath\\분석 데이터\\model1\\datasets\\model1_training_26M2270D_F03.csv"

생성 결과:
    model1/models/model1_N/with_process/visualizations/feature_importance_summary.csv
    model1/models/model1_N/without_process/visualizations/feature_importance_summary.csv
    model1/models/model1_N/visualizations/ridge_coefficients_top20.png
    model1/models/model1_N/visualizations/elasticnet_coefficients_top20.png
    model1/models/model1_N/visualizations/extra_trees_importance_top20.png
    model1/models/model1_N/visualizations/permutation_importance_top20.png
    model1/models/model1_N/visualizations/feature_target_correlation_top20.png
    model1/models/model1_N/visualizations/actual_vs_predicted.png
    model1/models/model1_N/visualizations/residuals_vs_actual.png
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


CODE_ROOT = Path(__file__).resolve().parents[1]
MODEL_CODE_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(CODE_ROOT))
sys.path.insert(0, str(MODEL_CODE_ROOT))

from common.model_runs import latest_run_dir  # noqa: E402
from common.paths import ANALYSIS_BASE_ROOT, MODEL_ROOT as ANALYSIS_MODEL_ROOT  # noqa: E402
from train_model1 import (  # noqa: E402
    build_feature_matrix,
    discover_training_datasets,
    fit_preprocessor,
    fit_ridge,
    load_training_datasets,
    make_validation_folds,
    predict,
    read_dataset,
    transform_matrix,
    work_order_from_dataset_path,
)


def to_float(value):
    """Convert a CSV value to a finite float or None."""
    try:
        number = float(str(value or "").strip())
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def read_csv(path):
    """Read a UTF-8 CSV into dictionaries."""
    with Path(path).open("r", encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


def read_json(path):
    """Read a JSON configuration file."""
    with Path(path).open("r", encoding="utf-8") as fh:
        return json.load(fh)


def first_existing(paths):
    """Return the first existing path from a list of candidates."""
    for path in paths:
        if Path(path).exists():
            return Path(path)
    return None


def resolve_model_files(model_dir):
    """Resolve the current or legacy model-output filename prefix."""
    for prefix in (
        "model1_with_process",
        "model1_without_process",
        "model1",
        "model1_run_seconds_total",
        "model1_cut_seconds_total",
    ):
        config_path = Path(model_dir) / f"{prefix}_config.json"
        coefficients_path = Path(model_dir) / f"{prefix}_coefficients.csv"
        predictions_path = Path(model_dir) / f"{prefix}_cv_predictions.csv"
        if config_path.exists() or coefficients_path.exists() or predictions_path.exists():
            return prefix, config_path, coefficients_path, predictions_path
    raise FileNotFoundError(f"모델 결과 파일을 찾지 못했습니다: {model_dir}")


def resolve_inputs(args):
    """Resolve one-work-order or combined dataset and model paths."""
    default_model_dir = latest_run_dir(ANALYSIS_MODEL_ROOT / "models", "model1")
    if args.dataset:
        dataset_paths = [Path(args.dataset)]
        model_dir = args.model_dir or default_model_dir
        output_dir = args.output_dir or Path(model_dir) / "visualizations"
    else:
        dataset_paths = discover_training_datasets(args.analysis_root)
        if not dataset_paths:
            raise FileNotFoundError(
                f"학습용 CSV를 찾지 못했습니다: {args.analysis_root}/model1/datasets/model1_training_*.csv"
            )
        model_dir = args.model_dir or default_model_dir
        output_dir = args.output_dir or Path(model_dir) / "visualizations"
    return dataset_paths, Path(model_dir), Path(output_dir)


def write_csv(path, fieldnames, rows):
    """Write UTF-8 CSV rows."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with Path(path).open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def pearson(values_x, values_y):
    """Calculate Pearson correlation for paired numeric values."""
    if len(values_x) < 2:
        return None
    mean_x = sum(values_x) / len(values_x)
    mean_y = sum(values_y) / len(values_y)
    numerator = sum((x - mean_x) * (y - mean_y) for x, y in zip(values_x, values_y))
    denominator_x = math.sqrt(sum((x - mean_x) ** 2 for x in values_x))
    denominator_y = math.sqrt(sum((y - mean_y) ** 2 for y in values_y))
    denominator = denominator_x * denominator_y
    return numerator / denominator if denominator else 0.0


def rank_values(values):
    """Convert values to average ranks for Spearman correlation."""
    order = sorted(range(len(values)), key=lambda index: values[index])
    ranks = [0.0] * len(values)
    position = 0
    while position < len(order):
        end = position + 1
        while end < len(order) and values[order[end]] == values[order[position]]:
            end += 1
        rank = (position + 1 + end) / 2.0
        for index in order[position:end]:
            ranks[index] = rank
        position = end
    return ranks


def spearman(values_x, values_y):
    """Calculate Spearman rank correlation for paired numeric values."""
    return pearson(rank_values(values_x), rank_values(values_y))


def cv_permutation_importance(matrix, targets, feature_names, metadata, folds=5, alpha=10.0, seed=42, cv_mode="kfold"):
    """Measure cross-validated MAE increase after shuffling each feature."""
    fold_results = {feature: [] for feature in feature_names}
    fold_data = make_validation_folds(metadata, folds, seed, cv_mode)
    all_indices = set(range(len(targets)))
    for fold_number, validation_indices in enumerate(fold_data, start=1):
        train_indices = sorted(all_indices - set(validation_indices))
        train_matrix = [matrix[index] for index in train_indices]
        validation_matrix = [matrix[index] for index in validation_indices]
        train_targets = [targets[index] for index in train_indices]
        validation_targets = [targets[index] for index in validation_indices]
        preprocessor = fit_preprocessor(train_matrix)
        scaled_train = transform_matrix(train_matrix, preprocessor)
        scaled_validation = transform_matrix(validation_matrix, preprocessor)
        coefficients = fit_ridge(scaled_train, train_targets, alpha)
        base_predictions = predict(scaled_validation, coefficients)
        base_mae = sum(abs(prediction - actual) for prediction, actual in zip(base_predictions, validation_targets)) / len(validation_targets)
        for feature_index, feature_name in enumerate(feature_names):
            permuted = [row[:] for row in scaled_validation]
            values = [row[feature_index] for row in permuted]
            random.Random(seed + fold_number * 1000 + feature_index).shuffle(values)
            for row, value in zip(permuted, values):
                row[feature_index] = value
            predictions = predict(permuted, coefficients)
            permuted_mae = sum(abs(prediction - actual) for prediction, actual in zip(predictions, validation_targets)) / len(validation_targets)
            fold_results[feature_name].append(permuted_mae - base_mae)
    return {
        feature: sum(values) / len(values) if values else 0.0
        for feature, values in fold_results.items()
    }


def load_font(size):
    """Load a readable Windows font or fall back to the PIL default font."""
    for path in (r"C:\Windows\Fonts\arial.ttf", r"C:\Windows\Fonts\segoeui.ttf"):
        if Path(path).exists():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def draw_horizontal_bars(path, title, items, value_label, diverging=False):
    """Draw a horizontal bar chart for the selected features."""
    width = 1500
    row_height = 34
    top = 110
    left = 330
    right = 180
    bottom = 50
    height = top + row_height * len(items) + bottom
    image = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(image)
    title_font = load_font(28)
    label_font = load_font(18)
    draw.text((30, 24), title, fill="#222222", font=title_font)
    max_value = max(abs(value) for _, value in items) or 1.0
    center = left if diverging else left
    plot_width = width - left - right
    if diverging:
        center = left + plot_width / 2
        draw.line((center, top - 10, center, height - bottom), fill="#888888", width=1)
    for row_index, (label, value) in enumerate(items):
        y = top + row_index * row_height
        draw.text((20, y + 6), label, fill="#222222", font=label_font)
        if diverging:
            length = abs(value) / max_value * (plot_width / 2 - 8)
            x0, x1 = (center - length, center) if value < 0 else (center, center + length)
        else:
            length = abs(value) / max_value * (plot_width - 8)
            x0, x1 = left, left + length
        color = "#d95f02" if diverging and value < 0 else "#1b9e77"
        draw.rectangle((x0, y + 3, x1, y + row_height - 5), fill=color)
        draw.text((width - right + 10, y + 6), f"{value:.2f}", fill="#222222", font=label_font)
    draw.text((width - right + 10, 24), value_label, fill="#555555", font=label_font)
    image.save(path)


def draw_scatter(path, title, points, x_label, y_label, residual=False):
    """Draw an actual-versus-predicted or residual scatter chart."""
    width, height = 1200, 850
    left, top, right, bottom = 100, 80, 60, 100
    image = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(image)
    title_font = load_font(28)
    label_font = load_font(20)
    draw.text((30, 25), title, fill="#222222", font=title_font)
    x_values = [point[0] for point in points]
    y_values = [point[1] for point in points]
    if residual:
        bound = max(abs(value) for value in y_values) or 1.0
        x_min, x_max = min(x_values), max(x_values)
        y_min, y_max = -bound, bound
    else:
        bound = max(max(x_values), max(y_values)) or 1.0
        x_min, x_max = 0.0, bound
        y_min, y_max = 0.0, bound
    def project(x, y):
        px = left + (x - x_min) / (x_max - x_min or 1.0) * (width - left - right)
        py = height - bottom - (y - y_min) / (y_max - y_min or 1.0) * (height - top - bottom)
        return px, py
    if not residual:
        draw.line((*project(x_min, y_min), *project(x_max, y_max)), fill="#888888", width=2)
    else:
        draw.line((*project(x_min, 0), *project(x_max, 0)), fill="#888888", width=2)
    for x_value, y_value in points:
        px, py = project(x_value, y_value)
        draw.ellipse((px - 5, py - 5, px + 5, py + 5), fill="#377eb8")
    draw.text((width / 2 - 60, height - 55), x_label, fill="#222222", font=label_font)
    y_label_y = top + 10 if residual else height / 2 - 20
    draw.text((20, y_label_y), y_label, fill="#222222", font=label_font)
    image.save(path)


def resolve_model_variants(model_dir):
    """Find one direct model or all process-mode model subdirectories."""
    model_dir = Path(model_dir)
    try:
        resolve_model_files(model_dir)
        return [(model_dir.name, model_dir)]
    except FileNotFoundError:
        variants = []
        for child in sorted(model_dir.iterdir() if model_dir.exists() else []):
            if child.is_dir():
                try:
                    resolve_model_files(child)
                except FileNotFoundError:
                    continue
                variants.append((child.name, child))
        if not variants:
            raise FileNotFoundError(f"모델 결과 폴더를 찾지 못했습니다: {model_dir}")
        return variants


def visualize_variant(dataset_paths, model_dir, output_dir, args):
    """Create all diagnostic charts for one process-mode model."""
    model_prefix, config_path, coefficients_path, predictions_path = resolve_model_files(model_dir)
    config = read_json(config_path) if config_path.exists() else {}
    default_target = "run_seconds_total" if "seconds_total" in model_prefix else "run_minutes_total"
    target_column = config.get("target_column", default_target)
    target_unit = "minutes" if target_column == "run_minutes_total" else "seconds"
    unit_label = "min" if target_unit == "minutes" else "sec"
    include_process = config.get("include_process", False) if args.include_process is None else args.include_process
    folds = args.folds or int(config.get("folds", 5))
    alpha = args.alpha if args.alpha is not None else float(config.get("alpha", 10.0))
    cv_mode = args.cv_mode or config.get("cv_mode", "kfold")

    if len(dataset_paths) == 1:
        fields, rows = read_dataset(dataset_paths[0], target_column)
    else:
        fields, rows = load_training_datasets(dataset_paths, target_column)
    feature_names, matrix, targets, metadata = build_feature_matrix(rows, fields, target_column, include_process)
    coefficient_rows = read_csv(coefficients_path)
    coefficient_map = {row["feature"]: to_float(row["coefficient"]) or 0.0 for row in coefficient_rows}
    correlations = {}
    for feature_index, feature_name in enumerate(feature_names):
        pairs = [
            (row[feature_index], target)
            for row, target in zip(matrix, targets)
            if row[feature_index] is not None
        ]
        values_x = [pair[0] for pair in pairs]
        values_y = [pair[1] for pair in pairs]
        correlations[feature_name] = {
            "pearson_corr": pearson(values_x, values_y),
            "spearman_corr": spearman(values_x, values_y),
        }

    permutation = cv_permutation_importance(matrix, targets, feature_names, metadata, folds=folds, alpha=alpha, cv_mode=cv_mode)
    summary_rows = []
    for feature in feature_names:
        summary_rows.append(
            {
                "feature": feature,
                "standardized_coefficient": coefficient_map.get(feature, 0.0),
                "absolute_coefficient": abs(coefficient_map.get(feature, 0.0)),
                "pearson_corr": correlations[feature]["pearson_corr"],
                "spearman_corr": correlations[feature]["spearman_corr"],
                f"permutation_mae_increase_{target_unit}": permutation.get(feature, 0.0),
            }
        )
    summary_rows.sort(key=lambda row: row["absolute_coefficient"], reverse=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    summary_path = output_dir / "feature_importance_summary.csv"
    write_csv(summary_path, list(summary_rows[0].keys()), summary_rows)

    coefficient_items = sorted([(row["feature"], row["standardized_coefficient"]) for row in summary_rows], key=lambda item: abs(item[1]), reverse=True)[:20]
    permutation_items = sorted([(row["feature"], row[f"permutation_mae_increase_{target_unit}"]) for row in summary_rows], key=lambda item: item[1], reverse=True)[:20]
    correlation_items = sorted([(row["feature"], row["spearman_corr"] or 0.0) for row in summary_rows], key=lambda item: abs(item[1]), reverse=True)[:20]
    draw_horizontal_bars(output_dir / "ridge_coefficients_top20.png", "Top 20 standardized Ridge coefficients", coefficient_items, "coefficient", True)

    elasticnet_path = first_existing([
        model_dir / f"{model_prefix}_elasticnet_coefficients.csv",
        model_dir / "model1_cut_seconds_total_elasticnet_coefficients.csv",
        model_dir / "model1_run_seconds_total_elasticnet_coefficients.csv",
    ])
    if elasticnet_path:
        elasticnet_rows = read_csv(elasticnet_path)
        elasticnet_items = sorted([(row["feature"], to_float(row.get("coefficient")) or 0.0) for row in elasticnet_rows], key=lambda item: abs(item[1]), reverse=True)[:20]
        draw_horizontal_bars(output_dir / "elasticnet_coefficients_top20.png", "Top 20 ElasticNet coefficients", elasticnet_items, "coefficient", True)

    extra_trees_path = first_existing([
        model_dir / f"{model_prefix}_extra_trees_importances.csv",
        model_dir / "model1_cut_seconds_total_extra_trees_importances.csv",
        model_dir / "model1_run_seconds_total_extra_trees_importances.csv",
    ])
    if extra_trees_path:
        extra_trees_rows = read_csv(extra_trees_path)
        extra_trees_items = sorted([(row["feature"], to_float(row.get("importance")) or 0.0) for row in extra_trees_rows], key=lambda item: item[1], reverse=True)[:20]
        draw_horizontal_bars(output_dir / "extra_trees_importance_top20.png", "Top 20 ExtraTrees feature importances", extra_trees_items, "importance", False)

    draw_horizontal_bars(output_dir / "permutation_importance_top20.png", "Top 20 permutation MAE increases", permutation_items, f"MAE increase ({unit_label})", False)
    draw_horizontal_bars(output_dir / "feature_target_correlation_top20.png", "Top 20 Spearman correlations with total time", correlation_items, "correlation", True)

    prediction_rows = read_csv(predictions_path)
    actual = [to_float(row[f"actual_{target_unit}"]) for row in prediction_rows]
    predicted = [to_float(row[f"ridge_{target_unit}"]) for row in prediction_rows]
    points = [(x, y) for x, y in zip(actual, predicted) if x is not None and y is not None]
    draw_scatter(output_dir / "actual_vs_predicted.png", "Actual vs Ridge predicted total time", points, f"Actual {target_unit}", f"Predicted {target_unit}")
    residual_points = [(x, y - x) for x, y in points]
    draw_scatter(output_dir / "residuals_vs_actual.png", "Residuals by actual total time", residual_points, f"Actual {target_unit}", f"Prediction error ({unit_label})", True)
    print(f"summary={summary_path}")
    print(f"visualizations={output_dir}")
    print(f"model_dir={model_dir}")
    print(f"process_mode={config.get('process_mode', 'unknown')}")
    print(f"features={len(feature_names)}")
    print(f"rows={len(targets)}")


def main():
    """Create diagnostics for both process-mode model variants."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--analysis-root", type=Path, default=ANALYSIS_BASE_ROOT, help="작업번호별 학습 데이터가 있는 분석 데이터 루트")
    parser.add_argument("--dataset", type=Path, default=None, help="특정 model1_training_<작업번호>.csv만 시각화")
    parser.add_argument("--model-dir", type=Path, default=None, help="학습 결과 폴더 또는 한 개 Variant 폴더")
    parser.add_argument("--output-dir", type=Path, default=None, help="시각화 결과 폴더")
    parser.add_argument("--include-process", dest="include_process", action="store_true")
    parser.add_argument("--no-process", dest="include_process", action="store_false")
    parser.set_defaults(include_process=None)
    parser.add_argument("--folds", type=int, default=None)
    parser.add_argument("--alpha", type=float, default=None)
    parser.add_argument("--cv-mode", choices=("kfold", "group-kfold"), default=None)
    args = parser.parse_args()

    dataset_paths, model_dir, output_dir = resolve_inputs(args)
    variants = resolve_model_variants(model_dir)
    for variant_name, variant_dir in variants:
        variant_output = output_dir if len(variants) == 1 and variant_dir == model_dir else output_dir / variant_name
        visualize_variant(dataset_paths, variant_dir, variant_output, args)


if __name__ == "__main__":
    main()
