# CMD
# python -B "D:\toolpath\code\common\run_toolpath_pipeline.py" --mode model2-linear

"""현재 전처리 결과로 Model 2를 학습하고 실행 폴더에 성능과 설정을 저장한다."""

from __future__ import annotations

import argparse
import json
import pickle
import sys
import warnings
from pathlib import Path

import numpy as np
from sklearn import __version__ as sklearn_version
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import HuberRegressor
from sklearn.preprocessing import StandardScaler

CODE_ROOT = Path(__file__).resolve().parents[2]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from common import model2_training as training  # noqa: E402
from common.model_runs import create_run_dir  # noqa: E402
from common.paths import ANALYSIS_BASE_ROOT, get_model_paths  # noqa: E402
from train_model1 import fit_preprocessor, transform_matrix  # noqa: E402

MODEL_NAME = training.LINEAR_MODEL_NAME
SIZE_FEATURES = ("motion_block_count", "total_move_distance")
RAPID_WEIGHT = 0.5
CRITERION = "absolute_error"
MINIMUM_PREDICTED_MINUTES = 0.0
PRIMARY_PROCESS_MODE = "without_process"
PRIMARY_VALIDATION = "kfold"


def rapid_minutes(distance, coefficient):
    """급속 이동거리로 50% 급속 보정시간을 계산한다."""
    return (RAPID_WEIGHT * coefficient) * (distance / training.RAPID_DISTANCE_SCALE_MM)


def fit_model(features, matrix, actual, feed, rapid, config):
    """가동시간 잔차를 규모 기반 선형 보정과 ExtraTrees 보정으로 나눠 학습한다."""
    units = rapid / training.RAPID_DISTANCE_SCALE_MM
    rapid_fit = HuberRegressor().fit(units[:, None], actual - feed)
    rapid_coefficient = max(0.0, float(rapid_fit.coef_[0]))
    baseline = feed + rapid_minutes(rapid, rapid_coefficient)
    target = actual - baseline

    size_cols = [features.index(name) for name in SIZE_FEATURES]
    size_values = np.asarray([[row[i] for i in size_cols] for row in matrix], dtype=float)
    if not np.isfinite(size_values).all() or (size_values < 0).any():
        raise ValueError("Expected finite, nonnegative motion block counts and movement distances")
    scaler = StandardScaler().fit(size_values)
    scaled_size = scaler.transform(size_values)
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        linear_model = HuberRegressor(max_iter=500).fit(scaled_size, target)
    remaining = target - linear_model.predict(scaled_size)

    preprocessor = fit_preprocessor(matrix)
    tree_model = ExtraTreesRegressor(
        criterion=CRITERION,
        n_estimators=config["n_estimators"],
        min_samples_leaf=config["min_samples_leaf"],
        max_features=1.0,
        random_state=config["seed"],
        n_jobs=1,
    )
    tree_model.fit(transform_matrix(matrix, preprocessor), remaining)
    return {
        "features": list(features),
        "size_features": list(SIZE_FEATURES),
        "size_columns": size_cols,
        "size_scaler": scaler,
        "linear_model": linear_model,
        "tree_model": tree_model,
        "preprocessor": preprocessor,
        "rapid_coefficient": rapid_coefficient,
        "rapid_hyperparameters": rapid_fit.get_params(),
        "rapid_distance_scale_mm": training.RAPID_DISTANCE_SCALE_MM,
        "rapid_weight": RAPID_WEIGHT,
        "time_feature": training.TIME_FEATURE,
        "target_column": config["target_column"],
        "rows": len(actual),
    }


def predict_model(model, matrix, feed, rapid):
    """기준시간, 선형 보정, ExtraTrees 잔차를 적용한 총 가동시간을 계산한다."""
    size_values = np.asarray([[row[i] for i in model["size_columns"]] for row in matrix], dtype=float)
    linear = model["linear_model"].predict(model["size_scaler"].transform(size_values))
    tree = model["tree_model"].predict(transform_matrix(matrix, model["preprocessor"]))
    rapid_offset = (model["rapid_weight"] * model["rapid_coefficient"]) * (
        rapid / model["rapid_distance_scale_mm"]
    )
    total = np.maximum(MINIMUM_PREDICTED_MINUTES, feed + rapid_offset + linear + tree)
    return rapid_offset, linear, tree, total


def evaluate(process_mode, features, matrix, metadata, actual, feed, rapid, splits, config):
    """현재 학습 데이터의 교차검증 지표와 프로그램별 예측을 구한다."""
    scores, estimates = [], []
    all_indices = np.arange(len(actual))
    for validation, folds in splits.items():
        predictions = np.full(len(actual), np.nan)
        for fold, indices in enumerate(folds, 1):
            valid = np.asarray(indices, dtype=int)
            train = np.setdiff1d(all_indices, valid, assume_unique=True)
            model = fit_model(
                features, [matrix[i] for i in train], actual[train], feed[train], rapid[train], config,
            )
            offsets, linear, tree, total = predict_model(
                model, [matrix[i] for i in valid], feed[valid], rapid[valid],
            )
            predictions[valid] = total
            for j, i in enumerate(valid):
                error = float(total[j] - actual[i])
                estimates.append({
                    "process_mode": process_mode,
                    "validation": validation,
                    **metadata[i],
                    "fold": fold,
                    "actual_minutes": float(actual[i]),
                    training.TIME_FEATURE: float(feed[i]),
                    "rapid_distance_mm": float(rapid[i]),
                    "rapid_minutes_per_100k_mm": model["rapid_coefficient"],
                    "rapid_correction_minutes": float(offsets[j]),
                    "baseline_minutes": float(feed[i] + offsets[j]),
                    "linear_correction_minutes": float(linear[j]),
                    "extra_trees_residual_minutes": float(tree[j]),
                    "predicted_minutes": float(total[j]),
                    "error_minutes": error,
                    "absolute_error_minutes": abs(error),
                })
        if not np.isfinite(predictions).all():
            raise ValueError(f"Incomplete validation predictions: {process_mode}/{validation}")
        score = training.score_row(MODEL_NAME, actual, predictions, len(features), len(folds))
        scores.append({"process_mode": process_mode, "validation": validation, **score})
    return scores, estimates


def write_performance_report(output, model, scores, work_orders, config):
    """대표 검증 결과와 실제 학습 설정을 한 JSON 파일로 저장한다."""
    score = next(
        score for score in scores
        if score["process_mode"] == PRIMARY_PROCESS_MODE and score["validation"] == PRIMARY_VALIDATION
    )
    features = model["features"]
    tree_params = model["tree_model"].get_params()
    execution_params = {name: tree_params.pop(name) for name in ("n_jobs", "verbose")}
    report = {
        "metadata": {
            "model_name": "Model 2",
            "model_version": f"{training.LINEAR_RUN_FOLDER}/{output.name}",
            "algorithm": score["model"],
            "scikit_learn_version": sklearn_version,
            "evaluation_stage": "pre_deployment_validation",
            "prediction_unit": "work_order × program_id",
            "target_column": model["target_column"],
            "output_column": "predicted_minutes",
            "time_unit": "minutes",
            "minimum_predicted_minutes": MINIMUM_PREDICTED_MINUTES,
            "training_data": {
                "dataset_version": Path(config["analysis_root"]).name,
                "program_count": model["rows"],
                "work_orders": sorted(work_orders),
            },
            "validation": {
                "method": score["validation"],
                "folds": score["folds"],
                "random_state": config["seed"],
            },
            "inputs": {
                "include_process_feature": False,
                "feature_count": len(features),
                "feature_order": features,
            },
            "model_components": {
                "baseline": {
                    "feed_time_feature": model["time_feature"],
                    "zero_feed_time_when_no_blocks_can_be_timed": True,
                },
                "rapid_movement_adjustment": {
                    "estimator": "HuberRegressor",
                    "hyperparameters": model["rapid_hyperparameters"],
                    "weight": model["rapid_weight"],
                    "distance_scale_mm": model["rapid_distance_scale_mm"],
                },
                "linear_residual_adjustment": {
                    "estimator": type(model["linear_model"]).__name__,
                    "features": model["size_features"],
                    "scaling": type(model["size_scaler"]).__name__,
                    "hyperparameters": model["linear_model"].get_params(),
                },
                "tree_residual_adjustment": {
                    "estimator": type(model["tree_model"]).__name__,
                    "missing_value_imputation": "training_median",
                    "all_missing_fill_value": 0,
                    "scaling": "standardization",
                    "hyperparameters": tree_params,
                    "execution_parameters": execution_params,
                },
            },
        },
        "metrics": {
            name: score[name] for name in (
                "mae_minutes", "rmse_minutes", "mape_percent", "smape_percent", "wape_percent", "r2",
            )
        },
    }
    path = output / "model2_performance_metrics.json"
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def main():
    """검증을 실행하고 전체 학습 모델과 지표·예측 CSV를 지정 폴더에 저장한다."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--analysis-root", type=Path, default=ANALYSIS_BASE_ROOT, help="현재 NC 파싱 결과가 있는 analysis 폴더")
    parser.add_argument("--datasets", type=Path, nargs="+", required=True, help="Model 2 학습용 CSV 경로 목록")
    parser.add_argument("--output", type=Path, help="새 결과 폴더 경로. 생략 시 run_N 아래 저장")
    args = parser.parse_args()
    output = args.output.resolve() if args.output else None
    if output is not None and output.exists():
        parser.error(f"이미 있는 경로입니다. --output으로 새 폴더를 지정하세요. {output}")

    config, metadata, actual, feed, rapid, splits, matrices = training.load_pipeline_inputs(
        args.datasets, args.analysis_root,
    )

    scores, estimates, models = [], [], {}
    for mode, (features, matrix) in matrices.items():
        mode_scores, mode_estimates = evaluate(
            mode, features, matrix, metadata, actual, feed, rapid, splits, config,
        )
        scores.extend(mode_scores)
        estimates.extend(mode_estimates)
        models[mode] = fit_model(features, matrix, actual, feed, rapid, config)
        print(f"검증 완료 {mode}", flush=True)

    if output is None:
        models_root = get_model_paths(Path(config["analysis_root"]), "model2").models_root
        output = create_run_dir(models_root / training.LINEAR_RUN_FOLDER, "run")
    else:
        output.mkdir(parents=True, exist_ok=False)
    training.write_csv(output / "metrics.csv", list(scores[0]), scores)
    training.write_csv(output / "cv_predictions.csv", list(estimates[0]), estimates)
    for mode, model in models.items():
        with (output / f"{MODEL_NAME}_{mode}.pkl").open("xb") as file:
            pickle.dump(model, file, protocol=pickle.HIGHEST_PROTOCOL)
    (output / "config.json").write_text(json.dumps({
        "model": MODEL_NAME,
        "rows": len(actual),
        "primary_process_mode": PRIMARY_PROCESS_MODE,
        "size_features": SIZE_FEATURES,
        "rapid_weight": RAPID_WEIGHT,
        "rapid_distance_scale_mm": training.RAPID_DISTANCE_SCALE_MM,
        "tree_criterion": CRITERION,
        "fold_source": "current_training_datasets",
        "feed_time_cache": config["feed_time_cache"],
        "training_config": config,
        "features": {mode: names for mode, (names, _) in matrices.items()},
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    write_performance_report(
        output, models[PRIMARY_PROCESS_MODE], scores,
        {row["work_order"] for row in metadata}, config,
    )
    for score in scores:
        print(f"{score['process_mode']} {score['validation']} "
              f"WAPE={score['wape_percent']:.3f}% MAE={score['mae_minutes']:.2f}분")
    print(f"output={output}")


if __name__ == "__main__":
    main()
