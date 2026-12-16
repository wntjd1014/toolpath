r"""예상 주축 회전수가 있는 프로그램만 골라 가동시간 예측 효과를 비교한다.

python -B "D:\toolpath\code\04_analysis\compare_model2_spindle_revolutions.py"
--heat-report와 --output으로 입력 JSON과 결과 JSON 경로를 바꿀 수 있다.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

CODE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE_ROOT))
sys.path.insert(0, str(CODE_ROOT / "05_model" / "model2"))
from common import model2_training as training
from common.paths import ANALYSIS_BASE_ROOT
from analyze_spindle_heat import REVOLUTIONS
from train_model2_linear_residual import evaluate


DOWNLOADS = Path("C:/Users/admin/Downloads")
METRICS = ("mae_minutes", "rmse_minutes", "wape_percent")


def read_spindle_features(path):
    """온도 검증 JSON에서 프로그램별 NC 기반 계산값을 읽는다."""
    report = json.loads(path.read_text(encoding="utf-8-sig"))
    features = {}
    for order in report["work_orders"]:
        for row in order["programs"]:
            key = training.program_key({**row, "work_order": order["work_order"]})
            value = row[REVOLUTIONS]
            if key in features or not all(key):
                raise ValueError(f"Duplicate or blank spindle feature key: {key}")
            if value is not None and (not math.isfinite(value) or value < 0):
                raise ValueError(f"Invalid spindle feature: {key}")
            features[key] = row
    return features


def load_comparison_inputs(analysis_root, heat_report):
    """전체 데이터의 특성 구조를 읽고 예상 회전수가 있는 행의 위치를 반환한다."""
    root = training.reviewed_model2_root(analysis_root)
    datasets = training.require_training_datasets(sorted(root.glob(f"{training.MODEL2_DATASET_PREFIX}*.csv")))
    fields, rows = training.load_training_datasets(datasets, training.PIPELINE_TARGET)
    keys = [(row["_work_order"].upper(), training.normalize_program_id(row["program_id"])) for row in rows]
    spindle = read_spindle_features(heat_report)
    cache_path = root / "feed_time_features.csv"
    cache = training.read_program_index(cache_path)
    for key, row in zip(keys, rows, strict=True):
        if key not in spindle or key not in cache:
            raise ValueError(f"Missing program in spindle report or Model 2 feed cache: {key}")
        entry = cache[key]
        source = Path(entry["source_path"])
        stamp = source.stat()
        if (source.resolve() != Path(spindle[key]["blocks_path"]).resolve()
                or stamp.st_size != int(entry["source_size_bytes"])
                or stamp.st_mtime_ns != int(entry["source_mtime_ns"])
                or float(row["motion_block_count"]) != int(entry["motion_block_count"])
                or (row["feed_distance"] and not math.isclose(
                    float(row["feed_distance"]), float(entry["numeric_feed_distance"]),
                    rel_tol=1e-8, abs_tol=1e-6,
                ))
                or not math.isclose(
                    spindle[key]["program_feed_time_minutes"], training.cached_feed_time_minutes(entry),
                    rel_tol=1e-8, abs_tol=1e-6,
                )):
            raise ValueError(f"Spindle report, Model 2 input or feed cache disagree: {key}")
    selected = [i for i, key in enumerate(keys) if spindle[key][REVOLUTIONS] is not None]
    if len({keys[i][0] for i in selected}) < 2:
        raise ValueError("Expected computed spindle estimates for at least two work orders")
    feed = [training.cached_feed_time_minutes(cache[key]) for key in keys]
    # 전체 입력에서 특성 이름을 확정해 선택된 행에서 전부 비어 있는 특성도 유지한다.
    inputs = training.prepare_training_inputs(
        fields, rows, analysis_root, datasets, cache_path, feed_minutes=feed,
    )
    return inputs, selected, [spindle[keys[i]][REVOLUTIONS] for i in selected]


def compare_scores(baseline, augmented):
    """모델별 지표와 신규 변수 추가 후 변화량을 계산한다."""
    return {"baseline": baseline, "with_spindle_revolutions": augmented,
            "delta": {key: augmented[key] - baseline[key] for key in METRICS}}


def compare(analysis_root, heat_report):
    """같은 검증 분할에서 변수를 하나 추가한 Model 2의 성능을 비교한다."""
    inputs, selected, spindle = load_comparison_inputs(analysis_root, heat_report)
    config, metadata, actual, feed, rapid, _, matrices = inputs
    excluded_count = len(actual) - len(selected)
    features, full_matrix = matrices["without_process"]
    matrix = [full_matrix[i] for i in selected]
    metadata = [{**metadata[i], "work_order": metadata[i]["work_order"].strip().upper()}
                for i in selected]
    actual, feed, rapid = actual[selected], feed[selected], rapid[selected]
    folds = training.make_validation_folds(
        metadata, training.PIPELINE_FOLDS, config["seed"], "group-kfold",
    )
    splits = {"group-kfold": folds}
    config = {**config, "rows": len(actual), "cv_mode": "group-kfold", "folds": len(folds),
              "validation_folds": {"group-kfold": len(folds)}}
    print(f"rows={len(actual)} excluded_missing_spindle_rows={excluded_count}", flush=True)
    extended = [[*row, value] for row, value in zip(matrix, spindle, strict=True)]
    results = []
    for name, columns, values in (
        ("baseline", features, matrix),
        ("with_spindle_revolutions", [*features, REVOLUTIONS], extended),
    ):
        scores, predictions = evaluate("without_process", columns, values, metadata, actual, feed, rapid, splits, config)
        results.append((scores[0], predictions))
        print(f"{name}: MAE={scores[0]['mae_minutes']:.3f} min WAPE={scores[0]['wape_percent']:.3f}%", flush=True)

    (base_score, base_rows), (new_score, new_rows) = results
    rows = []
    for base, new in zip(base_rows, new_rows, strict=True):
        for field in ("work_order", "program_id", "fold", "actual_minutes"):
            if base[field] != new[field]:
                raise ValueError(f"Validation rows are not aligned: {field}")
        rows.append({field: base[field] for field in ("work_order", "program_id", "fold", "actual_minutes")} | {
            "baseline_predicted_minutes": base["predicted_minutes"],
            "spindle_predicted_minutes": new["predicted_minutes"],
            "delta_absolute_error_minutes": new["absolute_error_minutes"] - base["absolute_error_minutes"],
        })
    per_order = {}
    for order in sorted({row["work_order"] for row in rows}):
        group = [row for row in rows if row["work_order"] == order]
        y = np.array([row["actual_minutes"] for row in group])
        base = np.array([row["baseline_predicted_minutes"] for row in group])
        new = np.array([row["spindle_predicted_minutes"] for row in group])
        folds = len({row["fold"] for row in group})
        per_order[order] = compare_scores(
            training.score_row("baseline", y, base, len(features), folds),
            training.score_row("with_spindle_revolutions", y, new, len(features) + 1, folds),
        )
    return {
        "settings": config, "source_heat_report": str(heat_report),
        "feature": REVOLUTIONS, "validation": "group-kfold", "process_mode": "without_process",
        "missing_spindle_rows": 0,
        "excluded_missing_spindle_rows": excluded_count,
        "overall": compare_scores(base_score, new_score),
        "by_work_order": per_order, "predictions": rows,
    }


def main():
    """비교 실험을 실행하고 다운로드 폴더에 새 결과 JSON을 저장한다."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--heat-report", type=Path, default=DOWNLOADS / "spindle_heat_r2.json")
    parser.add_argument("--analysis-root", type=Path, default=ANALYSIS_BASE_ROOT)
    parser.add_argument("--output", type=Path, default=DOWNLOADS / "model2_spindle_comparison_complete_cases.json")
    args = parser.parse_args()
    if args.output.suffix.lower() != ".json" or args.output.exists():
        parser.error(f"Specify a new JSON output path: {args.output}")
    report = compare(args.analysis_root, args.heat_report)
    payload = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)
    with args.output.open("x", encoding="utf-8") as file:
        file.write(payload + "\n")
    print(f"output={args.output}")


if __name__ == "__main__":
    main()
