r"""전체 프로그램에서 기존 Model 2와 주축 회전속도 특성의 선택 적용을 비교한다.

python -B "D:\toolpath\code\04_analysis\compare_model2_peak_spindle_fallback.py"
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from compare_model2_longest_feed_run import ANALYSIS_BASE_ROOT, load_inputs, summarize
from compare_model2_peak_spindle_rpm import FEATURE, WINDOW_MINUTES, compute_peak_spindle_rpm
from train_model2_linear_residual import fit_model, predict_model


OUTPUT = Path("C:/Users/admin/Downloads/model2_peak_spindle_fallback_comparison.json")
VARIANT = "with_peak_spindle_rpm_or_baseline"


def fit_predict(features, matrix, actual, feed, rapid, train, valid, config):
    """지정된 학습 행으로 Model 2를 적합해 검증 행의 가동시간을 예측한다."""
    model = fit_model(
        features, [matrix[i] for i in train], actual[train], feed[train], rapid[train], config,
    )
    return predict_model(model, [matrix[i] for i in valid], feed[valid], rapid[valid])[3]


def compare(analysis_root: Path) -> dict:
    """동일한 작업번호 분할에서 전체 기준 모델과 특성 선택 적용을 비교한다."""
    inputs, diagnostics = load_inputs(analysis_root, compute_peak_spindle_rpm)
    config, metadata, actual, feed, rapid, splits, matrices = inputs
    features, matrix = matrices["without_process"]
    folds = splits.get("group-kfold")
    if not folds:
        raise ValueError("작업번호 단위 교차검증에는 작업번호가 두 개 이상 필요합니다.")

    peak = [row[FEATURE] for row in diagnostics]
    available = np.array([value is not None for value in peak], dtype=bool)
    if not available.any():
        raise ValueError("5분 최대 평균 주축 회전속도를 계산할 수 있는 프로그램이 없습니다.")
    extended = [[*row, value] for row, value in zip(matrix, peak, strict=True)]
    indices = np.arange(len(actual))
    predictions = []

    for fold, valid in enumerate(folds, 1):
        valid = np.asarray(valid, dtype=int)
        train = np.setdiff1d(indices, valid)
        baseline = fit_predict(features, matrix, actual, feed, rapid, train, valid, config)
        routed = baseline.copy()
        use_peak = available[valid]
        if use_peak.any():
            peak_train = train[available[train]]
            if len(peak_train) < 2:
                raise ValueError(f"분할 {fold}에 특성 추가 모델을 학습할 행이 부족합니다.")
            routed[use_peak] = fit_predict(
                [*features, FEATURE], extended, actual, feed, rapid, peak_train, valid[use_peak], config,
            )
        if not np.isfinite(baseline).all() or not np.isfinite(routed).all():
            raise ValueError(f"분할 {fold}에 유한하지 않은 예측값이 있습니다.")
        for pos, i in enumerate(valid):
            actual_minutes = float(actual[i])
            base_minutes, routed_minutes = float(baseline[pos]), float(routed[pos])
            predictions.append({
                "work_order": diagnostics[i]["work_order"],
                "program_id": metadata[i]["program_id"],
                "fold": fold,
                FEATURE: peak[i],
                "prediction_source": "peak_spindle_model" if use_peak[pos] else "baseline",
                "actual_minutes": actual_minutes,
                "baseline_predicted_minutes": base_minutes,
                "augmented_predicted_minutes": routed_minutes,
                "delta_absolute_error_minutes": (
                    abs(routed_minutes - actual_minutes) - abs(base_minutes - actual_minutes)
                ),
            })
        print(f"fold={fold} rows={len(valid)} peak_model={int(use_peak.sum())}", flush=True)

    keys = {(row["work_order"], row["program_id"]) for row in predictions}
    if len(predictions) != len(actual) or len(keys) != len(actual):
        raise ValueError("프로그램별 검증 예측이 누락되었거나 중복되었습니다.")
    if sum(row["prediction_source"] == "baseline" for row in predictions) != int((~available).sum()):
        raise ValueError("기존 모델로 대체한 행 수가 특성 결측 행 수와 일치하지 않습니다.")

    by_order = {}
    for job in sorted({row["work_order"] for row in predictions}):
        group = [row for row in predictions if row["work_order"] == job]
        by_order[job] = {
            **summarize(group, len(features), VARIANT),
            "fallback_rows": sum(row["prediction_source"] == "baseline" for row in group),
        }
    config.update(cv_mode="group-kfold", folds=len(folds),
                  validation_folds={"group-kfold": len(folds)}, spindle_window_minutes=WINDOW_MINUTES)
    return {
        "settings": config,
        "feature": FEATURE,
        "process_mode": "without_process",
        "peak_model_rows": int(available.sum()),
        "fallback_rows": int((~available).sum()),
        "overall": summarize(predictions, len(features), VARIANT),
        "by_work_order": by_order,
        "predictions": predictions,
    }


def main() -> None:
    """비교 결과를 새 JavaScript Object Notation(JSON) 파일에 저장한다."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--analysis-root", type=Path, default=ANALYSIS_BASE_ROOT)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    if args.output.exists() or args.output.suffix.lower() != ".json":
        parser.error(f"새 JSON 출력 경로를 지정하세요. {args.output}")
    report = compare(args.analysis_root.resolve())
    payload = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)
    with args.output.open("x", encoding="utf-8") as file:
        file.write(payload + "\n")
    print(f"output={args.output}")


if __name__ == "__main__":
    main()
