"""기존 NC 파싱·보정 CSV에서 일반 이송 감속 지령과 보정 후 오차를 대조한다.

실행: python -B code/06_bell/audit_bell_feed_deceleration.py
입력: analysis/<작업번호>/nc data, bell/test/bell_continuous_connection_calibration_v06
출력: bell/test/bell_feed_deceleration_audit_v06/<작업번호>/ 및 전체 요약
"""

import argparse
import math
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory

import estimate_bell_time as bell
from compare_bell_continuous_calibration import ROOT, WORK_ORDERS
from compare_bell_continuous_wape_calibration import EXPECTED_COUNTS
from compare_bell_telemetry import rows as csv_rows


def feed_statistics(blocks, events):
    """일반 이송 이동거리와 연속 블록 사이 지령 하락폭을 집계한다."""
    previous = None
    event = next(events, None)
    tolerance = 0.0
    distance = drop_total = 0.0
    pairs = drops = 0
    for row in blocks:
        line = int(row["line_no"])
        while event and event[0] <= line:
            _, kind, value = event
            if kind == "break":
                previous = None
            else:
                tolerance = value if value is not None else 0.0
            event = next(events, None)

        frame = row["coordinate_frame_id"]
        if (row["motion_type"] != "L" or row["move_distance_status"] != "computed"
                or not frame or row["a_commanded"] == "1" or row["c_commanded"] == "1"):
            previous = None
            continue
        delta = tuple(bell.number(row[f"delta_{axis}"]) for axis in "xyz")
        if None in delta:
            previous = None
            continue
        length = math.hypot(*delta)
        feed = bell.number(row["feed_rate_effective"])
        if feed is None or feed <= 0:
            previous = None
            continue
        if length <= bell.EPS:
            if row["cycle_call"] == "1":
                previous = None
            continue

        distance += length
        direction = tuple(value / length for value in delta)
        if previous and previous[0] == frame:
            _, prior_feed, prior_direction, prior_tolerance = previous
            difference = math.dist(prior_direction, direction)
            sin_half = min(1.0, difference * 0.5)
            corner_stops = difference > 1e-8 and (
                min(prior_tolerance, tolerance) <= 0
                or math.sqrt(max(0.0, 1 - sin_half**2)) <= bell.EPS
            )
            if not corner_stops:
                pairs += 1
                if prior_feed > feed:
                    drops += 1
                    drop_total += prior_feed - feed
        previous = None if row["cycle_call"] == "1" else (frame, feed, direction, tolerance)
    return {
        "feed_distance_mm": distance,
        "eligible_feed_pairs": pairs,
        "feed_drop_count": drops,
        "feed_drop_sum_mm_min": drop_total,
        "feed_drop_intensity_mm_min_per_mm": drop_total / distance if pairs else None,
    }


def read_job(project, calibration, job):
    """저장된 평가 행을 같은 작업번호의 파싱 파일과 연결한다."""
    source = calibration / job / "program_comparison.csv"
    fields = ("work_order", "program_id", "v06_actual_minutes", "connection_adjusted_minutes")
    saved = list(csv_rows(source, *fields))
    if len(saved) != EXPECTED_COUNTS[job]:
        raise ValueError(f"{source}: v06 행 수 {len(saved)}, 예상 {EXPECTED_COUNTS[job]}")
    paths = bell.find_programs(project / "analysis" / job / "nc data")
    seen = set()
    details = []
    for index, row in enumerate(saved, 1):
        name = row["program_id"]
        key = bell.normalize_id(name)
        actual = bell.number(row["v06_actual_minutes"])
        predicted = bell.number(row["connection_adjusted_minutes"])
        if row["work_order"] != job or key in seen or not actual or actual < 0 or not predicted or predicted < 0:
            raise ValueError(f"{source}: 작업번호, 프로그램 또는 시간 오류 {name}")
        if key not in paths:
            raise ValueError(f"{job}/{name}: 대응하는 NC 파싱 파일이 없습니다.")
        seen.add(key)
        print(f"[{job}] {index}/{len(saved)} {name}", flush=True)
        _, path = paths[key]
        stem = path.name.removesuffix(bell.BLOCK_SUFFIX)
        events, _, _ = bell.read_events(path.with_name(stem + "_nc_events.csv"))
        features = feed_statistics(csv_rows(path, *bell.BLOCK_FIELDS), iter(events))
        error = predicted - actual
        details.append({
            "work_order": job, "program_id": name,
            "process_folder": name.replace("\\", "/").rpartition("/")[0],
            **features, "v06_actual_minutes": actual, "connection_adjusted_minutes": predicted,
            "signed_error_minutes": error, "signed_error_pct": 100 * error / actual,
            "error_direction": "over" if error > 0 else "under" if error < 0 else "exact",
            "absolute_error_minutes": abs(error),
        })
    return details


def summarize(job, groups, cutoff, overall_error):
    """강도 그룹별 오차 방향·가중 오차율·전체 절대오차 기여도를 계산한다."""
    total_error = math.fsum(row["absolute_error_minutes"] for row in groups["all"])
    results = []
    for group, rows in groups.items():
        absolute_error = math.fsum(row["absolute_error_minutes"] for row in rows)
        signed_error = math.fsum(row["signed_error_minutes"] for row in rows)
        actual = math.fsum(row["v06_actual_minutes"] for row in rows)
        results.append({
            "work_order": job, "intensity_group": group, "job_median_intensity": cutoff,
            "programs": len(rows), "over_programs": sum(row["error_direction"] == "over" for row in rows),
            "under_programs": sum(row["error_direction"] == "under" for row in rows),
            "exact_programs": sum(row["error_direction"] == "exact" for row in rows),
            "actual_minutes": actual, "signed_error_minutes": signed_error,
            "signed_error_pct": 100 * signed_error / actual if actual else None,
            "absolute_error_minutes": absolute_error, "wape_pct": 100 * absolute_error / actual if actual else None,
            "job_absolute_error_share_pct": 100 * absolute_error / total_error if total_error and job else None,
            "overall_absolute_error_share_pct": 100 * absolute_error / overall_error if overall_error else None,
        })
    return results


def self_check():
    """F MAX와 정지 이벤트를 건너서 하락을 세지 않는지 확인한다."""
    block = dict(motion_type="L", coordinate_frame_id="W2", move_distance_status="computed",
                 a_commanded="0", c_commanded="0", delta_x="1", delta_y="0", delta_z="0", cycle_call="0")
    feeds = ("6000", "F MAX", "5000", "4000", "3000", "1000")
    blocks = [{**block, "line_no": n, "feed_rate_effective": feed} for n, feed in enumerate(feeds, 1)]
    result = feed_statistics(blocks, iter([(5, "break", None)]))
    assert result["eligible_feed_pairs"] == 2 and result["feed_drop_count"] == 2
    assert result["feed_drop_sum_mm_min"] == 3000
    assert result["feed_drop_intensity_mm_min_per_mm"] == 600


def main():
    """작업번호 5개의 프로그램 상세와 강도별 요약을 별도 폴더에 저장한다."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=ROOT)
    parser.add_argument("--calibration-root", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--self-check", action="store_true")
    args = parser.parse_args()
    if args.self_check:
        self_check()
        return
    tests = args.project_root / "bell/test"
    calibration = args.calibration_root or tests / "bell_continuous_connection_calibration_v06"
    output = args.output_dir or tests / "bell_feed_deceleration_audit_v06"
    if output.exists():
        parser.error(f"출력 폴더가 이미 있습니다. {output}")

    jobs = {job: read_job(args.project_root, calibration, job) for job in WORK_ORDERS}
    all_rows = [row for rows in jobs.values() for row in rows]
    overall_error = math.fsum(row["absolute_error_minutes"] for row in all_rows)
    summary = summarize("", {"all": all_rows}, None, overall_error)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        stage = Path(temp) / "result"
        stage.mkdir()
        for job, rows in jobs.items():
            intensities = [row["feed_drop_intensity_mm_min_per_mm"] for row in rows
                           if row["feed_drop_intensity_mm_min_per_mm"] is not None]
            cutoff = median(intensities) if intensities else None
            groups = {"all": rows, "above_median": [], "at_or_below_median": [], "no_eligible_pairs": []}
            for row in rows:
                intensity = row["feed_drop_intensity_mm_min_per_mm"]
                if intensity is None:
                    group = "no_eligible_pairs"
                else:
                    group = "above_median" if intensity > cutoff else "at_or_below_median"
                groups[group].append(row)
                row["intensity_group"] = group
                row["overall_absolute_error_share_pct"] = (
                    100 * row["absolute_error_minutes"] / overall_error if overall_error else None
                )
            report = summarize(job, groups, cutoff, overall_error)
            summary.extend(report)
            folder = stage / job
            folder.mkdir()
            bell.write_rows(folder / "program_comparison.csv", rows, tuple(rows[0]))
            bell.write_rows(folder / "summary.csv", report, tuple(report[0]))
        bell.write_rows(stage / "summary.csv", summary, tuple(summary[0]))
        stage.rename(output)
    print(output, flush=True)


if __name__ == "__main__":
    main()
