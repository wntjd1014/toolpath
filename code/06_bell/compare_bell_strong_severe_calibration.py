"""작업번호 단위 교차검증으로 strong·severe 비율의 추가 보정을 비교한다.

실행: python -B "D:/toolpath/code/06_bell/compare_bell_strong_severe_calibration.py"
출력: bell/test/bell_continuous_strong_severe_calibration_v06/

외부 학습 작업번호 4개 각각에 대해 나머지 3개로 기존 모델을 다시 적합한다.
그 내부 검증 예측의 잔차로 추가 계수를 추정하므로 외부 평가 실측은 사용하지 않는다.
가감속 비율이 없거나 NC 해시가 일치하지 않으면 기존 예측을 유지한다.
"""

import argparse
import hashlib
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

from compare_bell_continuous_savings_calibration import (
    ACTUAL, ROOT, WORK_ORDERS, compare_fold, read_inputs,
)
from compare_bell_continuous_savings_cap import inner_predictions
from estimate_bell_time import normalize_id, write_rows


BASE = "savings_adjusted_minutes"
FEATURES = ("strong_ratio", "severe_ratio", "strong_severe_ratio")


def identity(value):
    """공급사 경로의 FORCE 접두어를 제거해 프로그램 경로를 정규화한다."""
    key = normalize_id(value).replace("\\", "/")
    return key[6:] if key.casefold().startswith("force/") else key


def read_ratios(job):
    """NC 해시가 일치하는 성공 기록에서 샘플링 구간별 비율을 읽는다."""
    root = ROOT / "data" / job
    files = list((root / "가감속 계산 data").rglob("compact_results.json"))
    if len(files) != 1:
        raise ValueError(f"{job}: compact_results.json이 {len(files)}개입니다.")
    records = json.loads(files[0].read_text(encoding="utf-8-sig"))["records"]
    result = {}
    for row in records:
        raw = str(row.get("source_relative_path") or "").replace("\\", "/")
        clean = raw[6:] if raw.casefold().startswith("force/") else raw
        parts = Path(clean).parts
        if not parts or any(part in ("..", ".") for part in parts) or Path(clean).is_absolute():
            raise ValueError(f"{job}: 잘못된 NC 경로 {raw}")
        key = identity(raw)
        if key in result:
            raise ValueError(f"{job}: 중복 프로그램 경로 {raw}")
        result[key] = {"ratio_status": "unavailable", **dict.fromkeys(FEATURES)}
        candidates = {root / "nc data" / raw, root / "nc data" / clean}
        existing = [candidate for candidate in candidates if candidate.is_file()]
        if len(existing) > 1:
            raise ValueError(f"{job}: 원본 NC 경로가 모호합니다: {raw}")
        if not existing or not row.get("nc_sha256"):
            result[key]["ratio_status"] = "nc_or_hash_missing"
            continue
        path = existing[0]
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if digest.casefold() != str(row["nc_sha256"]).casefold():
            result[key]["ratio_status"] = "hash_mismatch"
            continue
        if row.get("status") != "success":
            result[key]["ratio_status"] = "analysis_failed"
            continue
        try:
            count = int(row["sampled_segment_count"])
            strong = int(row["segment_strong_count"])
            severe = int(row["segment_severe_count"])
        except (KeyError, TypeError, ValueError):
            result[key]["ratio_status"] = "invalid_counts"
            continue
        if count <= 0 or min(strong, severe) < 0 or strong + severe > count:
            result[key]["ratio_status"] = "invalid_counts"
            continue
        result[key] = {
            "ratio_status": "available", "strong_ratio": strong / count,
            "severe_ratio": severe / count, "strong_severe_ratio": (strong + severe) / count,
        }
    return result


def fit_extra(rows, feature):
    """내부 검증 잔차로 추가 보정 계수와 학습 범위를 추정한다."""
    eligible = [row for row in rows if row.get(feature) is not None]
    if len(eligible) < 2:
        raise ValueError(f"{feature}: 보정 계수 추정에 필요한 학습 데이터 부족")
    weight = math.fsum(row[BASE] ** 2 for row in eligible)
    center = math.fsum(row[BASE] ** 2 * row[feature] for row in eligible) / weight
    denominator = math.fsum((row[BASE] * (row[feature] - center)) ** 2 for row in eligible)
    if denominator <= 0:
        raise ValueError(f"{feature}: 학습 비율의 변동이 없습니다.")
    slope = math.fsum(row[BASE] * (row[feature] - center) * (row[ACTUAL] - row[BASE])
                      for row in eligible) / denominator
    return center, slope, min(row[feature] for row in eligible), max(row[feature] for row in eligible), len(eligible)


def summarize(rows, job, scope, model):
    """공통 표본 또는 전체 표본의 WAPE·합산 오차·MAE를 계산한다."""
    actual = math.fsum(row[ACTUAL] for row in rows)
    errors = [row[model] - row[ACTUAL] for row in rows]
    return {
        "work_order": job, "scope": scope, "model": model, "program_count": len(rows),
        "actual_minutes": actual,
        "wape_pct": 100 * math.fsum(abs(value) for value in errors) / actual,
        "signed_error_pct": 100 * math.fsum(errors) / actual,
        "mae_minutes": math.fsum(abs(value) for value in errors) / len(rows),
        "absolute_error_minutes": math.fsum(abs(value) for value in errors),
        "underprediction_minutes": math.fsum(-value for value in errors if value < 0),
        "worsened_program_count": sum(abs(row[model] - row[ACTUAL]) > abs(row[BASE] - row[ACTUAL]) + 1e-9 for row in rows),
    }


def main():
    """외부 평가 5회와 내부 검증을 수행하고 신규 결과 폴더에 저장한다."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    tests = ROOT / "bell" / "test"
    output = args.output_dir or tests / "bell_continuous_strong_severe_calibration_v06"
    if output.exists():
        parser.error(f"출력 폴더가 이미 있습니다: {output}")
    programs = {job: read_inputs(tests, job) for job in WORK_ORDERS}
    for job in WORK_ORDERS:
        ratios = read_ratios(job)
        for row in programs[job]:
            row.update(ratios.get(identity(row["program_id"]), {"ratio_status": "not_found", **dict.fromkeys(FEATURES)}))

    all_rows, fits = [], []
    for holdout in WORK_ORDERS:
        training = {job: rows for job, rows in programs.items() if job != holdout}
        # 외부 평가 작업을 제외한 내부 검증에서 기존 모델을 매번 재적합한다.
        inner = [row for job in training for row in inner_predictions(training, job)]
        models = {feature: fit_extra(inner, feature) for feature in FEATURES}
        evaluated, _ = compare_fold(programs, holdout)
        for feature, (center, slope, lower, upper, count) in models.items():
            fits.append({"holdout": holdout, "feature": feature, "training_programs": count,
                         "center": center, "coefficient": slope, "min_ratio": lower, "max_ratio": upper})
        for row in evaluated:
            for feature, (center, slope, lower, upper, _) in models.items():
                value = row.get(feature)
                # shortcut: 학습 범위 밖의 비율은 끝점으로 제한하며 신규 작업 검증 시 재평가한다.
                used = min(max(value, lower), upper) if value is not None else None
                row[f"{feature}_used"] = used
                row[f"{feature}_adjusted_minutes"] = row[BASE] * (1 + slope * (used - center)) if used is not None else row[BASE]
                if not math.isfinite(row[f"{feature}_adjusted_minutes"]) or row[f"{feature}_adjusted_minutes"] <= 0:
                    raise ValueError(f"{holdout}/{row['program_id']}: {feature} 예측시간 오류")
            all_rows.append({"work_order": holdout, **row})

    reports = []
    for job in ("ALL", *WORK_ORDERS):
        job_rows = [row for row in all_rows if job == "ALL" or row["work_order"] == job]
        for scope, rows in (("all", job_rows), ("common", [row for row in job_rows if row["ratio_status"] == "available"])):
            if rows:
                for model in (BASE, *(f"{feature}_adjusted_minutes" for feature in FEATURES)):
                    reports.append(summarize(rows, job, scope, model))
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        stage = Path(temp) / "result"
        stage.mkdir()
        write_rows(stage / "program_comparison.csv", all_rows, tuple(all_rows[0]))
        write_rows(stage / "wape_summary.csv", reports, tuple(reports[0]))
        write_rows(stage / "fold_coefficients.csv", fits, tuple(fits[0]))
        stage.rename(output)
    print(f"결과: {output}")


if __name__ == "__main__":
    main()
