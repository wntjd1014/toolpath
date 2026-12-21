r"""최장 연속 이송 예상시간을 추가한 Model 2를 작업번호 단위로 비교한다.

python -B "D:\toolpath\code\04_analysis\compare_model2_longest_feed_run.py"
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

CODE_ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(CODE_ROOT), str(CODE_ROOT / "05_model" / "model2")]
from common import model2_training as training
from common.paths import ANALYSIS_BASE_ROOT
from common.program_ids import normalize_program_id
from train_model2_linear_residual import evaluate


FEATURE = "longest_continuous_feed_minutes"
OUTPUT = Path("C:/Users/admin/Downloads/model2_longest_feed_run_comparison.json")
BREAK_EVENTS = {"TOOL_CALL", "PROGRAM_CALL", "CALL_LABEL", "CYCLE_CALL"}
STOP_CODES = {0, 1, 2, 5, 6, 30, 99}
METRICS = ("mae_minutes", "rmse_minutes", "wape_percent")
ALIGNMENT_FIELDS = ("work_order", "program_id", "fold", "actual_minutes")


def longest_feed_run(blocks):
    """원본 줄 순서에 따라 연속 이송 구간의 최장 예상시간과 계산 내역을 구한다."""
    events = blocks.with_name(blocks.name.removesuffix("_blocks.csv") + "_events.csv")
    breaks = np.array(sorted({
        int(row["line_no"]) for row in training.read_csv(events)
        if row["event_type"] in BREAK_EVENTS
        or (row["m_code"] and float(row["m_code"]) in STOP_CODES)
    }), dtype=int)
    fields = ["line_no", "move_distance", "move_distance_status", "feed_rate_effective"]
    longest = tail = total_minutes = 0.0
    timed_blocks = excluded_blocks = segments = 0
    previous_line, previous_group = -1, None
    for chunk in pd.read_csv(blocks, usecols=fields, encoding="utf-8-sig", dtype=str, chunksize=150_000):
        if chunk.empty:
            continue
        lines = chunk["line_no"].to_numpy(int)
        if lines[0] <= previous_line or np.any(np.diff(lines) <= 0):
            raise ValueError(f"NC blocks must be in strictly ascending line order: {blocks}")
        previous_line = lines[-1]
        distance, feed = (
            pd.to_numeric(chunk[col], errors="coerce").to_numpy(float)
            for col in ("move_distance", "feed_rate_effective")
        )
        # F MAX는 숫자 변환에서 제외된다. 거리 0인 유효 블록은 구간을 유지한다.
        valid = (chunk["move_distance_status"].ne("rotary_only").to_numpy()
                 & np.isfinite(distance) & (distance >= 0) & np.isfinite(feed) & (feed > 0))
        indices = np.flatnonzero(valid)
        excluded_blocks += len(lines) - len(indices)
        if len(indices) == 0:
            tail, previous_group = 0.0, None
            continue
        minutes = distance[indices] / feed[indices]
        # 같은 줄에 있는 정지 명령도 해당 이동을 전후 구간에서 분리한다.
        event_group = np.searchsorted(breaks, lines[indices], side="left") + np.searchsorted(
            breaks, lines[indices], side="right"
        )
        starts = np.r_[0, np.flatnonzero((np.diff(indices) > 1) | (np.diff(event_group) != 0)) + 1]
        times = np.add.reduceat(minutes, starts)
        continued = indices[0] == 0 and event_group[0] == previous_group
        if continued:
            times[0] += tail
        segments += len(times) - int(continued)
        longest = max(longest, float(times.max()))
        timed_blocks += int(np.count_nonzero(minutes > 0))
        total_minutes += float(minutes.sum())
        tail, previous_group = (
            (float(times[-1]), int(event_group[-1])) if valid[-1] else (0.0, None)
        )
    if not 0 <= longest <= total_minutes + 1e-8 * max(total_minutes, 1.0):
        raise ValueError(f"Invalid longest segment duration: {blocks}")
    # shortcut: 정적 블록 순서를 사용한다. 호출·반복 실행 경로와 가감속은 추후 확인한다.
    return {FEATURE: longest if timed_blocks else None, "feed_minutes": total_minutes,
            "timed_blocks": timed_blocks, "excluded_blocks": excluded_blocks, "segments": segments}


def load_inputs(analysis_root, compute_feature=longest_feed_run):
    """검토된 Model 2 입력을 읽고 각 프로그램의 새 특성을 계산한다."""
    root = training.reviewed_model2_root(analysis_root)
    paths = training.require_training_datasets(sorted(root.glob(f"{training.MODEL2_DATASET_PREFIX}*.csv")))
    fields, rows = training.load_training_datasets(paths, training.PIPELINE_TARGET)
    keys = [(row["_work_order"].strip().upper(), normalize_program_id(row["program_id"])) for row in rows]
    sources = training.parsed_block_sources(analysis_root, {key[0] for key in keys})
    cache_path = root / "feed_time_features.csv"
    cache = training.read_program_index(cache_path)
    diagnostics, feed = [], []
    for index, (key, row) in enumerate(zip(keys, rows, strict=True), 1):
        if key not in sources or key not in cache:
            raise ValueError(f"Missing parsed blocks or feed-time cache for {key}")
        source, entry = sources[key], cache[key]
        stamp = source.stat()
        if (source.resolve() != Path(entry["source_path"]).resolve()
                or stamp.st_size != int(entry["source_size_bytes"])
                or stamp.st_mtime_ns != int(entry["source_mtime_ns"])
                or int(entry["motion_block_count"]) != float(row["motion_block_count"])):
            raise ValueError(f"Model 2 feed-time cache does not match parsed blocks for {key}")
        details = compute_feature(source)
        baseline_minutes = training.cached_feed_time_minutes(entry)
        if "feed_minutes" in details and not math.isclose(
            details["feed_minutes"], baseline_minutes, rel_tol=1e-8, abs_tol=1e-6,
        ):
            raise ValueError(f"Calculated feed time does not match the Model 2 baseline for {key}")
        diagnostics.append({"work_order": key[0], "program_id": key[1], **details})
        feed.append(baseline_minutes)
        if index % 10 == 0 or index == len(keys):
            print(f"NC {index}/{len(keys)}", flush=True)
    inputs = training.prepare_training_inputs(fields, rows, analysis_root, paths, cache_path, feed_minutes=feed)
    return inputs, diagnostics


def summarize(predictions, features, variant="with_longest_feed_run"):
    """기준·추가 모델의 지표와 프로그램별 오차 변화 분포를 요약한다."""
    actual = np.array([row["actual_minutes"] for row in predictions])
    baseline = np.array([row["baseline_predicted_minutes"] for row in predictions])
    augmented = np.array([row["augmented_predicted_minutes"] for row in predictions])
    folds = len({row["fold"] for row in predictions})
    base = training.score_row("baseline", actual, baseline, features, folds)
    new = training.score_row(variant, actual, augmented, features + 1, folds)
    deltas = np.sort([row["delta_absolute_error_minutes"] for row in predictions])
    top = min(5, int(np.count_nonzero(deltas < -1e-9)), len(deltas) - 1)
    improved, worsened = int((deltas < -1e-9).sum()), int((deltas > 1e-9).sum())
    return {
        "baseline": base, variant: new,
        "delta": {metric: new[metric] - base[metric] for metric in METRICS},
        "improved": improved, "worsened": worsened, "unchanged": len(deltas) - improved - worsened,
        "median_delta_absolute_error_minutes": float(np.median(deltas)),
        "top_improvements_excluded": top,
        "mean_delta_after_excluding_top_improvements_minutes": float(deltas[top:].mean()),
    }


def compare(analysis_root, *, compute_feature=longest_feed_run, feature=FEATURE,
            variant="with_longest_feed_run", keep_missing=False, report_all_missing=False):
    """같은 프로그램·작업번호 분할에서 기존 모델과 신규 특성 추가 모델을 비교한다."""
    inputs, diagnostics = load_inputs(analysis_root, compute_feature)
    config, metadata, actual, feed, rapid, original_splits, matrices = inputs
    features, matrix = matrices["without_process"]
    missing_count = sum(row[feature] is None for row in diagnostics)
    if missing_count == len(diagnostics):
        if report_all_missing:
            return {
                "status": "feature_unavailable", "settings": config, "feature": feature,
                "missing_feature_rows": missing_count, "program_features": diagnostics,
            }
        raise ValueError(f"No programs with calculable {feature}")
    selected = [i for i, row in enumerate(diagnostics) if keep_missing or row[feature] is not None]
    if len({diagnostics[i]["work_order"] for i in selected}) < 2:
        raise ValueError(f"At least two work orders with calculable {feature} are required")
    matrix = [matrix[i] for i in selected]
    metadata = [{**metadata[i], "work_order": diagnostics[i]["work_order"]} for i in selected]
    actual, feed, rapid = actual[selected], feed[selected], rapid[selected]
    folds = (original_splits["group-kfold"] if keep_missing else training.make_validation_folds(
        metadata, training.PIPELINE_FOLDS, config["seed"], "group-kfold",
    ))
    splits = {"group-kfold": folds}
    config.update(rows=len(actual), cv_mode="group-kfold", folds=len(folds),
                  validation_folds={"group-kfold": len(folds)})
    extended = [[*row, diagnostics[i][feature]] for row, i in zip(matrix, selected, strict=True)]
    _, baseline = evaluate("without_process", features, matrix, metadata, actual, feed, rapid, splits, config)
    _, augmented = evaluate("without_process", [*features, feature], extended, metadata, actual, feed, rapid, splits, config)

    predictions = []
    for base, new in zip(baseline, augmented, strict=True):
        if any(base[field] != new[field] for field in ALIGNMENT_FIELDS):
            raise ValueError("Model validation predictions have different program or fold assignments")
        predictions.append({field: base[field] for field in ALIGNMENT_FIELDS} | {
            "baseline_predicted_minutes": base["predicted_minutes"],
            "augmented_predicted_minutes": new["predicted_minutes"],
            "delta_absolute_error_minutes": new["absolute_error_minutes"] - base["absolute_error_minutes"],
        })
    by_order = {
        job: summarize([row for row in predictions if row["work_order"] == job], len(features), variant)
        for job in sorted({row["work_order"] for row in predictions})
    }
    return {"settings": config, "feature": feature, "excluded_feature_rows": len(diagnostics) - len(selected),
            "missing_feature_rows": missing_count,
            "overall": summarize(predictions, len(features), variant), "by_work_order": by_order,
            "predictions": predictions, "program_features": diagnostics}


def main():
    """비교 결과를 새 JavaScript Object Notation(JSON) 파일로 저장한다."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--analysis-root", type=Path, default=ANALYSIS_BASE_ROOT)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    if args.output.exists() or args.output.suffix.lower() != ".json":
        parser.error(f"Specify a new JSON output path: {args.output}")
    result = compare(args.analysis_root.resolve())
    payload = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)
    with args.output.open("x", encoding="utf-8") as file:
        file.write(payload + "\n")
    print(f"output={args.output}")


if __name__ == "__main__":
    main()
