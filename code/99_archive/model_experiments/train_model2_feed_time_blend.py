# CMD
# python -B "D:\toolpath\code\99_archive\model_experiments\train_model2_feed_time_blend.py"

r"""Train the 50:50 ExtraTrees blend with and without process variables.

Run from the project root: python -B code/99_archive/model_experiments/train_model2_feed_time_blend.py
The four comparison rows share the cached feed times and validation splits.
"""

from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
from sklearn.linear_model import HuberRegressor

import train_model2_feed_time_residual as residual
from common.model2_training import RAPID_DISTANCE_SCALE_MM, VALIDATION_MODES, load_inputs as load_reviewed_inputs


OUTPUT = residual.MODELS_ROOT / "blend_262"
WEIGHT = 0.5


def fit_components(matrix, actual, feed_time, rapid_distance, config):
    """예상 이송시간 기준 모델과 급속 거리 보정 기준 모델을 학습한다."""
    # shortcut: estimate a distance adjustment from training rows until the actual rapid setting is available.
    rapid_units = rapid_distance / RAPID_DISTANCE_SCALE_MM
    regression = HuberRegressor().fit(rapid_units[:, None], actual - feed_time)
    coefficient = max(0.0, float(regression.coef_[0]))
    rapid_baseline = feed_time + coefficient * rapid_units
    return {
        "feed_only": residual.fit_adjustment(matrix, actual, feed_time, config),
        "with_rapid": residual.fit_adjustment(matrix, actual, rapid_baseline, config),
        "rapid_minutes_per_100k_mm": coefficient,
    }


def predict_components(fits, matrix, feed_time, rapid_distance):
    """두 모델의 최종 시간과 고정 50:50 평균을 반환한다."""
    rapid_minutes = fits["rapid_minutes_per_100k_mm"] * (rapid_distance / RAPID_DISTANCE_SCALE_MM)
    first_model, first_preprocessor = fits["feed_only"]
    second_model, second_preprocessor = fits["with_rapid"]
    first_adjustment, first = residual.predict_total(first_model, first_preprocessor, matrix, feed_time)
    second_adjustment, second = residual.predict_total(
        second_model, second_preprocessor, matrix, feed_time + rapid_minutes
    )
    return rapid_minutes, first_adjustment, second_adjustment, first, second, WEIGHT * first + (1 - WEIGHT) * second


def load_inputs():
    """Load the inputs for the selected historical feed-time reference."""
    return load_reviewed_inputs(residual.REFERENCE)


def cross_validate(process_mode, matrix, feature_count, metadata, actual, feed_time, rapid_distance, splits, config):
    """공정 변수 구성 하나를 동일한 두 분할 방식에서 검증한다."""
    predictions = []
    metrics = []
    for mode, validation_folds in splits.items():
        predicted = np.full(len(actual), np.nan)
        for fold, validation in enumerate(validation_folds, 1):
            training = sorted(set(range(len(actual))) - set(validation))
            fits = fit_components(
                [matrix[i] for i in training], actual[training], feed_time[training], rapid_distance[training], config
            )
            rapid, adjustment_a, adjustment_b, first, second, blended = predict_components(
                fits, [matrix[i] for i in validation], feed_time[validation], rapid_distance[validation]
            )
            predicted[validation] = blended
            for j, i in enumerate(validation):
                error = float(blended[j] - actual[i])
                predictions.append({
                    "process_mode": process_mode, "validation": mode, **metadata[i], "fold": fold,
                    "actual_minutes": float(actual[i]),
                    residual.TIME_FEATURE: float(feed_time[i]),
                    "rapid_distance_mm": float(rapid_distance[i]),
                    "rapid_minutes_per_100k_mm": fits["rapid_minutes_per_100k_mm"],
                    "estimated_rapid_adjustment_minutes": float(rapid[j]),
                    "residual_feed_only_minutes": float(adjustment_a[j]),
                    "residual_with_rapid_minutes": float(adjustment_b[j]),
                    "prediction_feed_only_minutes": float(first[j]),
                    "prediction_with_rapid_minutes": float(second[j]),
                    "predicted_minutes": float(blended[j]),
                    "error_minutes": error, "absolute_error_minutes": abs(error),
                })
        if not np.isfinite(predicted).all():
            raise ValueError(f"Incomplete validation predictions: {mode}")
        score = residual.score_row("blend_50_50", actual, predicted, feature_count, len(validation_folds))
        metrics.append({"process_mode": process_mode, "validation": mode, **score})
    return metrics, predictions


def main():
    """네 조합의 성능표·예측표와 공정 포함·제외 모델을 한 폴더에 저장한다."""
    config, metadata, actual, feed_time, rapid_distance, splits, matrices = load_inputs()
    metrics, predictions = [], []
    models = {}
    for process_mode, (features, matrix) in matrices.items():
        scores, estimates = cross_validate(
            process_mode, matrix, len(features), metadata, actual, feed_time, rapid_distance, splits, config
        )
        metrics.extend(scores)
        predictions.extend(estimates)
        models[process_mode] = {
            **fit_components(matrix, actual, feed_time, rapid_distance, config),
            "features": features,
            "process_features": [name for name in features if name.startswith("process_folder=")],
            "time_feature": residual.TIME_FEATURE,
            "target_column": config["target_column"],
            "rapid_distance_scale_mm": RAPID_DISTANCE_SCALE_MM,
            "weights": [WEIGHT, 1 - WEIGHT],
            "rows": len(actual),
        }
    OUTPUT.mkdir(parents=True, exist_ok=True)
    residual.write_csv(OUTPUT / "metrics.csv", list(metrics[0]), metrics)
    residual.write_csv(OUTPUT / "cv_predictions.csv", list(predictions[0]), predictions)
    for process_mode, model in models.items():
        with (OUTPUT / f"blend_extra_trees_{process_mode}.pkl").open("wb") as file:
            pickle.dump(model, file, protocol=pickle.HIGHEST_PROTOCOL)
    print("| 공정 변수 | 검증 방식 | 변수 수 | WAPE | MAE(분) |\n|---|---|---:|---:|---:|")
    for row in metrics:
        process = "포함" if row["process_mode"] == "with_process" else "제외"
        mode = "Group K-Fold" if row["validation"] == "group-kfold" else "K-Fold"
        print(f"| {process} | {mode} | {row['features']} | {row['wape_percent']:.3f}% | {row['mae_minutes']:.2f} |")
    print(f"output={OUTPUT}")


if __name__ == "__main__":
    main()
