"""절감량 보정 상한을 작업번호 단위 중첩 교차검증으로 평가한다.

실행: python -B "D:/toolpath/code/06_bell/compare_bell_continuous_savings_cap.py"
출력: bell/test/bell_continuous_savings_cap_v06/
"""

import argparse
import math
from pathlib import Path
from tempfile import TemporaryDirectory

from compare_bell_continuous_connection_calibration import compare_connections
from compare_bell_continuous_interaction_calibration import compare_fold as compare_interaction
from compare_bell_continuous_savings_calibration import (
    ACTUAL,
    BASELINE,
    ROOT,
    WORK_ORDERS,
    compare_fold as compare_savings,
    read_inputs,
)
from estimate_bell_time import normalize_id, write_rows


# 상한 없음도 학습 단계에서 선택할 수 있도록 후보에 포함한다.
CAPS = (None, *(step / 200 for step in range(11)))
UNCAPPED = "savings_adjusted_minutes"


def predict_with_cap(row, cap):
    """상호작용 예측시간의 일정 비율로 절감량 보정의 절댓값을 제한한다."""
    if cap is None:
        return row[UNCAPPED]
    bound = row[BASELINE] * cap
    delta = min(max(row["savings_delta_minutes"], -bound), bound)
    return row[BASELINE] + delta


def inner_predictions(programs, holdout):
    """내부 학습 대상 세 작업번호로 모든 보정을 다시 적합한다."""
    # 저장 예측에는 외부 평가 작업의 실측이 들어갈 수 있으므로 내부 회차에서 재사용하지 않는다.
    connections, _ = compare_connections(programs, holdout)
    by_id = {normalize_id(row["program_id"]): row for row in connections}
    updated = dict(programs)
    updated[holdout] = []
    for row in programs[holdout]:
        predicted = by_id[normalize_id(row["program_id"])]["connection_adjusted_minutes"]
        updated[holdout].append({
            **row,
            "connection_adjusted_minutes": predicted,
            "signed_error_minutes": predicted - row[ACTUAL],
        })

    interaction, _ = compare_interaction(updated, holdout)
    updated[holdout] = [
        {**row, BASELINE: result[BASELINE]}
        for row, result in zip(updated[holdout], interaction, strict=True)
    ]
    predictions, _ = compare_savings(updated, holdout)
    return predictions


def select_cap(programs, outer_holdout):
    """외부 학습 작업번호 4개의 내부 검증 예측으로 상한을 선택한다."""
    training = {job: rows for job, rows in programs.items() if job != outer_holdout}
    predictions = [row for job in training for row in inner_predictions(training, job)]
    actual = math.fsum(row[ACTUAL] for row in predictions)
    scores = [
        (cap, 100 * math.fsum(abs(predict_with_cap(row, cap) - row[ACTUAL]) for row in predictions) / actual)
        for cap in CAPS
    ]
    # 점수 동률이면 가장 먼저 배치한 상한 없음이 우선한다.
    return min(scores, key=lambda item: item[1]), scores[0][1]


def summarize(rows, job="ALL", fit=None):
    """상한 적용 전후의 전체 또는 작업번호별 오차를 계산한다."""
    actual = math.fsum(row[ACTUAL] for row in rows)
    result = {
        "work_order": job,
        "compared_programs": len(rows),
        ACTUAL: actual,
        **dict.fromkeys(("training_work_orders", "selected_cap_pct", "inner_uncapped_wape_pct", "inner_selected_wape_pct")),
        **(fit or {}),
        "capped_programs": sum(row["cap_applied"] for row in rows),
    }
    for name, field in (("uncapped", UNCAPPED), ("capped", "capped_savings_minutes")):
        errors = [row[field] - row[ACTUAL] for row in rows]
        abs_error = math.fsum(map(abs, errors))
        result.update({
            f"{name}_wape_pct": 100 * abs_error / actual,
            f"{name}_signed_error_pct": 100 * math.fsum(errors) / actual,
            f"{name}_absolute_error_minutes": abs_error,
            f"{name}_underprediction_minutes": math.fsum(-error for error in errors if error < 0),
        })
    for metric, suffix in (
        ("wape_pct", "wape_pp"), ("signed_error_pct", "signed_error_pp"),
        ("absolute_error_minutes", "absolute_error_minutes"),
        ("underprediction_minutes", "underprediction_minutes"),
    ):
        result[f"delta_{suffix}"] = result[f"capped_{metric}"] - result[f"uncapped_{metric}"]
    return result


def main():
    """동일 321개에서 외부 평가 5회의 상세와 비교 요약을 저장한다."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    tests = ROOT / "bell/test"
    output = args.output_dir or tests / "bell_continuous_savings_cap_v06"
    if output.exists():
        parser.error(f"출력 폴더가 이미 있습니다. {output}")

    programs = {job: read_inputs(tests, job) for job in WORK_ORDERS}
    details = {}
    reports = []
    for job in WORK_ORDERS:
        (cap, inner_selected), inner_uncapped = select_cap(programs, job)
        records, fit = compare_savings(programs, job)
        cap_pct = "none" if cap is None else 100 * cap
        for row in records:
            predicted = predict_with_cap(row, cap)
            row.update(
                selected_cap_pct=cap_pct,
                cap_applied=int(not math.isclose(predicted, row[UNCAPPED], rel_tol=0, abs_tol=1e-9)),
                capped_savings_minutes=predicted,
                capped_error_minutes=predicted - row[ACTUAL],
            )
            assert cap is None or abs(predicted - row[BASELINE]) <= cap * row[BASELINE] + 1e-8
        details[job] = records
        reports.append(summarize(records, job, {
            "training_work_orders": fit["training_work_orders"],
            "selected_cap_pct": cap_pct,
            "inner_uncapped_wape_pct": inner_uncapped,
            "inner_selected_wape_pct": inner_selected,
        }))

    overall = summarize([row for records in details.values() for row in records])
    if overall["compared_programs"] != 321 or not math.isclose(
        overall["uncapped_wape_pct"], 5.347623, rel_tol=0, abs_tol=2e-6
    ):
        raise ValueError("기존 절감량 모델의 321개 표본 또는 WAPE 5.348%가 재현되지 않았습니다.")

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        stage = Path(temp) / "result"
        stage.mkdir()
        for job, records in details.items():
            folder = stage / job
            folder.mkdir()
            write_rows(folder / "program_comparison.csv", records, tuple(records[0]))
        write_rows(stage / "wape_summary.csv", [overall, *reports], tuple(overall))
        stage.rename(output)

    for row in (overall, *reports):
        if row["work_order"] in {"ALL", "26M3210D_F03", "26M4230D_F03", "26M4800D_F03"}:
            print(f"{row['work_order']} | WAPE {row['uncapped_wape_pct']:.3f}% → "
                  f"{row['capped_wape_pct']:.3f}% | 합산 오차율 "
                  f"{row['uncapped_signed_error_pct']:+.3f}% → {row['capped_signed_error_pct']:+.3f}% | "
                  f"과소예측 합계 변화 {row['delta_underprediction_minutes']:+.2f}분")
    print(output / "wape_summary.csv")


if __name__ == "__main__":
    main()
