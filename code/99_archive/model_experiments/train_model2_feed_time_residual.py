# CMD
# python -B "D:\toolpath\code\99_archive\model_experiments\train_model2_feed_time_residual.py"

r"""예상 이송시간에 ExtraTrees 보정값을 더하는 모델을 학습한다.

실행: python -B code/99_archive/model_experiments/train_model2_feed_time_residual.py
입력: feed_time_262의 설정, 예상 이송시간, 기존 교차검증 예측
출력: residual_262의 성능표, 예측표, 전체 데이터로 학습한 모델
"""

from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

import numpy as np
from sklearn.ensemble import ExtraTreesRegressor


CODE_ROOT = Path(__file__).resolve().parents[2]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from common.model2_training import (  # noqa: E402
    FEED_TIME_REFERENCE, MODELS_ROOT, REFERENCE_VARIANT, TIME_FEATURE,
    cached_feed_time_minutes, program_key, read_program_index, score_row,
)

REFERENCE = FEED_TIME_REFERENCE
OUTPUT = MODELS_ROOT / "residual_262"
sys.path.insert(0, str(CODE_ROOT / "05_model" / "model1"))

from train_model1 import (  # noqa: E402
    build_feature_matrix,
    fit_preprocessor,
    load_training_datasets,
    make_validation_folds,
    transform_matrix,
    write_csv,
)


def fit_adjustment(matrix, actual, feed_time, config):
    """예상 이송시간과 실제 가동시간의 차이를 학습한다."""
    preprocessor = fit_preprocessor(matrix)
    model = ExtraTreesRegressor(
        n_estimators=config["n_estimators"],
        min_samples_leaf=config["min_samples_leaf"],
        max_features=1.0,
        random_state=config["seed"],
        n_jobs=1,
    )
    model.fit(transform_matrix(matrix, preprocessor), actual - feed_time)
    return model, preprocessor


def predict_total(model, preprocessor, matrix, feed_time):
    """보정값과 0분 하한을 적용한 총 가동시간을 반환한다."""
    adjustment = model.predict(transform_matrix(matrix, preprocessor))
    return adjustment, np.maximum(0.0, feed_time + adjustment)


def main():
    """기존 분할을 재현하고 예측 결과와 최종 보정 모델을 저장한다."""
    config = json.loads((REFERENCE / "config.json").read_text(encoding="utf-8-sig"))
    if config["missing_feature_policy"] != "median":
        raise ValueError("Expected median imputation in the reference experiment")
    target = config["target_column"]
    datasets = [Path(path) for path in config["datasets"]]
    fields, rows = load_training_datasets(datasets, target)
    source_features, source_matrix, targets, metadata = build_feature_matrix(rows, fields, target, False)
    features = config["variants"][REFERENCE_VARIANT]
    if features[-1] != TIME_FEATURE or TIME_FEATURE in features[:-1]:
        raise ValueError("Expected one feed-time feature at the end of the reference input list")
    selected = [source_features.index(field) for field in features[:-1]]
    cache = read_program_index(REFERENCE / "feed_time_features.csv")
    reference = read_program_index(REFERENCE / "cv_predictions.csv", REFERENCE_VARIANT)
    keys = [program_key(row) for row in metadata]
    if len(keys) != config["rows"] or len(set(keys)) != len(keys) or set(keys) != set(cache) or set(keys) != set(reference):
        raise ValueError("Programs differ between datasets, feed-time cache, and saved predictions")
    feed_time = np.asarray([cached_feed_time_minutes(cache[key]) for key in keys])
    if not np.all(np.isfinite(feed_time) & (feed_time >= 0)):
        raise ValueError("Every program must have a finite, nonnegative cached feed-time value")

    actual = np.asarray(targets)
    matrix = [[row[i] for i in selected] + [float(value)] for row, value in zip(source_matrix, feed_time)]
    direct = np.asarray([float(reference[key]["predicted_minutes"]) for key in keys])
    predicted = np.full(len(keys), np.nan)
    predictions = []
    splits = make_validation_folds(metadata, config["folds"], config["seed"], config["cv_mode"])
    for fold, validation in enumerate(splits, 1):
        training = sorted(set(range(len(keys))) - set(validation))
        for i in validation:
            saved = reference[keys[i]]
            if fold != int(saved["fold"]) or actual[i] != float(saved["actual_minutes"]):
                raise ValueError(f"Reference fold or actual value differs: {keys[i]}")
        model, preprocessor = fit_adjustment(
            [matrix[i] for i in training], actual[training], feed_time[training], config
        )
        adjustment, estimates = predict_total(model, preprocessor, [matrix[i] for i in validation], feed_time[validation])
        predicted[validation] = estimates
        for i, correction in zip(validation, adjustment):
            error = float(predicted[i] - actual[i])
            predictions.append({
                **metadata[i],
                "fold": fold,
                "actual_minutes": float(actual[i]),
                TIME_FEATURE: float(feed_time[i]),
                "required_adjustment_minutes": float(actual[i] - feed_time[i]),
                "predicted_adjustment_minutes": float(correction),
                "direct_extra_trees_minutes": float(direct[i]),
                "predicted_minutes": float(predicted[i]),
                "error_minutes": error,
                "absolute_error_minutes": abs(error),
            })
    if len(predictions) != len(keys) or not np.isfinite(predicted).all():
        raise ValueError("Incomplete cross-validation predictions")

    metrics = [
        score_row("direct_extra_trees", actual, direct, len(features), len(splits)),
        score_row("residual_extra_trees", actual, predicted, len(features), len(splits)),
    ]
    final_model, final_preprocessor = fit_adjustment(matrix, actual, feed_time, config)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    write_csv(OUTPUT / "metrics.csv", list(metrics[0]), metrics)
    write_csv(OUTPUT / "cv_predictions.csv", list(predictions[0]), predictions)
    with (OUTPUT / "residual_extra_trees.pkl").open("wb") as file:
        pickle.dump({
            "model": final_model, "preprocessor": final_preprocessor, "features": features,
            "time_feature": TIME_FEATURE, "target_column": target,
            "reference_config": config, "rows": len(keys),
        }, file, protocol=pickle.HIGHEST_PROTOCOL)
    for row in metrics:
        print(f"{row['model']}: WAPE={row['wape_percent']:.4f}%, MAE={row['mae_minutes']:.4f} min")
    print(f"output={OUTPUT}")


if __name__ == "__main__":
    main()
