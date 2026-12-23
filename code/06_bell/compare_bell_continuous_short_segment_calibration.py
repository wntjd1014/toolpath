"""짧은 Bell 계산 구간 비중을 추가해 작업번호 단위로 교차 검증한다.

입력: bell/test/bell_continuous/의 기존 비교 CSV와 analysis/<작업번호>/nc data의 파싱 CSV
출력: bell/test/bell_continuous_short_segment_calibration_v06/<작업번호>/ 및 통합 요약
집계 재사용: bell/test/bell_continuous_short_segment_cache/<작업번호>/의 길이 기준별 CSV
기본 짧은 구간 기준: 병합 후 길이 0.10 mm 이하. --short-mm로 지정할 수 있다.
"""

import argparse
import csv
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import estimate_bell_time as bell
from compare_bell_continuous_connection_calibration import TRAINING_FIELDS, compare_connections, read_programs
from compare_bell_continuous_segment_calibration import ROOT, WORK_ORDERS, fit_segment_adjustment


COUNT_FIELDS = (
    "work_order", "program_id", "short_segment_threshold_mm", "planned_segments",
    "short_segment_count", "short_segment_ratio", "source_signature",
)


def source_signature(root, *paths):
    """파싱 파일과 Bell 구간 병합 코드의 파일 경로·크기·변경 시각을 기록한다."""
    files = []
    for path in paths:
        info = path.stat()
        files.append((path.relative_to(root).as_posix(), info.st_size, info.st_mtime_ns,
                      info.st_ctime_ns, info.st_ino))
    # shortcut: 대용량 원본을 다시 읽는 대신 파일 메타데이터로 판별한다.
    return json.dumps(files, ensure_ascii=False, separators=(",", ":"))


def read_counts(path):
    """집계 CSV가 없거나 형식이 일치하지 않으면 빈 집계를 반환한다."""
    try:
        with path.open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream, strict=True)
            if reader.fieldnames != list(COUNT_FIELDS):
                return {}
            counts = {}
            for row in reader:
                if None in row or any(value is None for value in row.values()):
                    return {}
                key = bell.normalize_id(row["program_id"])
                if not key or key in counts:
                    return {}
                counts[key] = row
            return counts
    except (FileNotFoundError, UnicodeError, csv.Error):
        return {}


def cached_count(saved, job, threshold, total, signature):
    """입력과 집계 조건이 일치하는 행에서 짧은 구간 수를 읽는다."""
    if (saved.get("work_order"), saved.get("short_segment_threshold_mm"),
            saved.get("planned_segments"), saved.get("source_signature")) != (
            job, threshold, str(total), signature):
        return None
    try:
        count = int(saved["short_segment_count"])
        if 0 <= count <= total and float(saved["short_segment_ratio"]) == count / total:
            return count
    except (KeyError, ValueError):
        pass
    return None


def read_job(root, csv_path, job, short_mm, cache_root):
    """프로그램별 집계를 재사용하고 달라진 NC 파일만 다시 읽는다."""
    programs = read_programs(csv_path, job)
    paths = bell.find_programs(root / "analysis" / job / "nc data")
    threshold = repr(short_mm)
    cache = cache_root / job / f"short_segment_counts_{threshold}mm.csv"
    saved = read_counts(cache)
    rule = Path(bell.__file__).resolve()
    rule_signature = source_signature(rule.parent, rule)
    entries = []
    reused = 0
    for index, row in enumerate(programs, 1):
        name = row["program_id"]
        key = bell.normalize_id(name)
        if key not in paths:
            raise ValueError(f"{job}/{name}: 대응하는 NC 파싱 파일이 없습니다.")
        _, blocks = paths[key]
        stem = blocks.name.removesuffix(bell.BLOCK_SUFFIX)
        events_path = blocks.with_name(stem + "_nc_events.csv")
        signature = rule_signature + "|" + source_signature(root, blocks, events_path)
        total = row["planned_segments"]
        count = cached_count(saved.get(key, {}), job, threshold, total, signature)
        if count is None:
            print(f"[{job}] 짧은 구간 집계 {index}/{len(programs)} {name}", flush=True)
            events, _, _ = bell.read_events(events_path)
            parsed_name, segments, _, _ = bell.read_segments(blocks, events, 0.0, keep_blocks=False)
            if parsed_name.casefold() != stem.casefold() or len(segments) != total:
                raise ValueError(f"{job}/{name}: NC 파일명 또는 계산 구간 수가 저장된 Bell 결과와 다릅니다.")
            count = sum(segment.length <= short_mm for segment in segments)
            del segments
            if signature != rule_signature + "|" + source_signature(root, blocks, events_path):
                raise ValueError(f"{job}/{name}: 집계 도중 NC 파싱 파일이 변경됐습니다.")
        else:
            reused += 1
        ratio = count / total
        row.update(short_segment_count=count, short_segment_ratio=ratio)
        entries.append({
            "work_order": job, "program_id": name, "short_segment_threshold_mm": threshold,
            "planned_segments": total, "short_segment_count": count, "short_segment_ratio": repr(ratio),
            "source_signature": signature,
        })

    if reused != len(programs):
        cache.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=cache.parent) as temp:
            staged = Path(temp) / cache.name
            bell.write_rows(staged, entries, COUNT_FIELDS)
            staged.replace(cache)
    print(f"[{job}] 짧은 구간 집계 재사용 {reused}/{len(programs)} | {cache}", flush=True)
    return programs


def compare_short_segments(programs, holdout):
    """네 작업번호의 현재 보정 잔차로 비중의 효과를 추정하고 남은 작업에 적용한다."""
    baseline, info = compare_connections(programs, holdout)
    training = [row for job, rows in programs.items() if job != holdout for row in rows]
    sum_ratio = baseline[0]["sum_ratio_factor"]
    segment_center, segment_slope, _, _ = fit_segment_adjustment(training, sum_ratio)
    connection_center = info["connection_ratio_center"]
    connection_slope = info["connection_ratio_slope"]
    weight = math.fsum(row["original_minutes"] for row in training)
    center = math.fsum(row["original_minutes"] * row["short_segment_ratio"] for row in training) / weight
    lower = min(row["short_segment_ratio"] for row in training)
    upper = max(row["short_segment_ratio"] for row in training)

    covariance, variance = [], []
    for row in training:
        predicted = row["original_minutes"]
        factor = (sum_ratio
                  + segment_slope * (math.log(row["planned_segments"]) - segment_center)
                  + connection_slope * (row["connection_ratio"] - connection_center))
        offset = row["short_segment_ratio"] - center
        covariance.append(offset * (row["v06_actual_minutes"] - predicted * factor))
        variance.append(predicted * offset ** 2)
    spread = math.fsum(variance)
    slope = math.fsum(covariance) / spread if spread > 0 else 0.0

    holdout_by_id = {bell.normalize_id(row["program_id"]): row for row in programs[holdout]}
    details = []
    for row in baseline:
        features = holdout_by_id[bell.normalize_id(row["program_id"])]
        ratio = features["short_segment_ratio"]
        # shortcut: 학습 범위 밖의 비중에는 가장 가까운 끝점의 보정을 적용한다.
        used = min(max(ratio, lower), upper)
        factor = row["connection_adjusted_factor"] + slope * (used - center)
        predicted = row["original_minutes"] * factor
        if not math.isfinite(predicted) or predicted <= 0:
            raise ValueError(f"{holdout}/{row['program_id']}: 추가 보정 후 예측시간이 유효하지 않습니다.")
        details.append({
            **row,
            "short_segment_ratio": ratio,
            "short_segment_ratio_used": used,
            "outside_short_segment_training_range": int(used != ratio),
            "short_segment_adjusted_factor": factor,
            "short_segment_adjusted_minutes": predicted,
            "short_segment_adjusted_error_minutes": predicted - row["v06_actual_minutes"],
        })
    return details, {
        **info,
        "short_segment_ratio_center": center,
        "short_segment_ratio_slope": slope,
        "short_segment_ratio_min": lower,
        "short_segment_ratio_max": upper,
    }


def summarize(rows, short_mm, job="", training=None):
    """동일한 v06 실측에서 현재 보정과 추가 보정의 오차 지표를 집계한다."""
    actual = math.fsum(row["v06_actual_minutes"] for row in rows)
    summary = {
        "scope": "work_order" if job else "overall",
        "work_order": job,
        "short_segment_threshold_mm": short_mm,
        "compared_programs": len(rows),
        "v06_actual_minutes": actual,
        "outside_short_segment_training_range_programs": sum(
            row["outside_short_segment_training_range"] for row in rows
        ),
    }
    for method in ("connection_adjusted", "short_segment_adjusted"):
        errors = [row[f"{method}_error_minutes"] for row in rows]
        summary[f"{method}_total_minutes"] = math.fsum(row[f"{method}_minutes"] for row in rows)
        summary[f"{method}_wape_pct"] = 100 * math.fsum(map(abs, errors)) / actual
        summary[f"{method}_signed_error_pct"] = 100 * math.fsum(errors) / actual
    summary["short_segment_minus_current_wape_pp"] = (
        summary["short_segment_adjusted_wape_pct"] - summary["connection_adjusted_wape_pct"]
    )
    summary.update(dict.fromkeys((*TRAINING_FIELDS, "short_segment_ratio_center", "short_segment_ratio_slope",
                                  "short_segment_ratio_min", "short_segment_ratio_max")))
    summary.update(training or {})
    return summary


def self_check():
    """합성 예시에서 짧은 구간 보정과 평가 실측 미사용을 확인한다."""
    with TemporaryDirectory() as temp:
        path = Path(temp) / "counts.csv"
        entry = dict(zip(COUNT_FIELDS, ("test", "C", "0.1", 100, 80, "0.8", "stamp"), strict=True))
        bell.write_rows(path, [entry], COUNT_FIELDS)
        saved = read_counts(path)[bell.normalize_id("C")]
        assert cached_count(saved, "test", "0.1", 100, "stamp") == 80
        assert cached_count(saved, "test", "0.2", 100, "stamp") is None
        assert cached_count(saved, "test", "0.1", 100, "changed") is None

    common = {"planned_segments": 100, "connection_ratio": 0.3, "original_minutes": 10.0}
    programs = {
        "train": [
            {**common, "program_id": "A", "short_segment_ratio": 0.0, "v06_actual_minutes": 10.0},
            {**common, "program_id": "B", "short_segment_ratio": 0.5, "v06_actual_minutes": 8.0},
        ],
        "test": [{**common, "program_id": "C", "short_segment_ratio": 0.8, "v06_actual_minutes": 7.0}],
    }
    rows, fitted = compare_short_segments(programs, "test")
    assert math.isclose(rows[0]["connection_adjusted_minutes"], 9.0)
    assert math.isclose(rows[0]["short_segment_adjusted_minutes"], 8.0)
    assert rows[0]["short_segment_ratio"] == 0.8
    assert rows[0]["outside_short_segment_training_range"] == 1
    overall = summarize(rows, 0.10)
    report = summarize(rows, 0.10, "test", fitted)
    assert overall.keys() == report.keys() and overall["training_work_orders"] is None
    programs["test"][0]["v06_actual_minutes"] = 700.0
    changed, changed_fit = compare_short_segments(programs, "test")
    assert changed_fit == fitted
    assert changed[0]["short_segment_adjusted_minutes"] == rows[0]["short_segment_adjusted_minutes"]


def main():
    """지정한 작업번호 또는 전체를 평가하고 작업번호별 결과를 저장한다."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=ROOT)
    parser.add_argument("--continuous-root", type=Path)
    parser.add_argument("--work-order", choices=WORK_ORDERS, help="평가할 작업번호 하나. 생략하면 다섯 회차를 평가")
    parser.add_argument("--output-dir", type=Path, help="작업번호별 결과를 저장할 실험 방식 폴더")
    parser.add_argument("--short-mm", type=float, default=0.10)
    parser.add_argument("--self-check", action="store_true")
    args = parser.parse_args()
    if args.self_check:
        self_check()
        return
    if not math.isfinite(args.short_mm) or args.short_mm <= 0:
        parser.error("--short-mm는 유한한 양수여야 합니다.")

    tests = args.project_root / "bell/test"
    inputs = args.continuous_root or tests / "bell_continuous"
    output_root = args.output_dir or tests / "bell_continuous_short_segment_calibration_v06"
    output = output_root / args.work_order if args.work_order else output_root
    if output.exists():
        parser.error(f"출력 폴더가 이미 있습니다. {output}")

    programs = {
        job: read_job(args.project_root, inputs / f"bell_continuous_{job}_v06/program_comparison.csv",
                      job, args.short_mm, tests / "bell_continuous_short_segment_cache")
        for job in WORK_ORDERS
    }
    holdouts = (args.work_order,) if args.work_order else WORK_ORDERS
    folds = {job: compare_short_segments(programs, job) for job in holdouts}
    reports = [summarize(rows, args.short_mm, job, info) for job, (rows, info) in folds.items()]

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        stage = Path(temp) / "result"
        stage.mkdir()
        for report in reports:
            job = report["work_order"]
            rows, _ = folds[job]
            folder = stage / job
            folder.mkdir()
            bell.write_rows(folder / "program_comparison.csv", rows, tuple(rows[0]))
            bell.write_rows(folder / "wape_summary.csv", [report], tuple(report))
        if args.work_order:
            (stage / args.work_order).rename(output)
        else:
            overall = summarize([row for rows, _ in folds.values() for row in rows], args.short_mm)
            bell.write_rows(stage / "wape_summary.csv", [overall, *reports], tuple(reports[0]))
            stage.rename(output)
    print(output, flush=True)


if __name__ == "__main__":
    main()
