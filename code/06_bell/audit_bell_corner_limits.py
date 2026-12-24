"""NC 파싱 CSV에서 코너 제한 강도를 구해 저장된 상호작용 보정 오차와 대조한다.

실행: python -B code/06_bell/audit_bell_corner_limits.py
입력: analysis/<작업번호>/nc data 및 bell/test/bell_continuous_interaction_calibration_v06
출력: bell/test/bell_corner_limit_audit_v06/summary.csv 및 작업번호별 상세
"""

import argparse
import math
from itertools import pairwise
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory

import estimate_bell_time as bell
from audit_bell_feed_deceleration import summarize
from compare_bell_continuous_calibration import ROOT, WORK_ORDERS
from compare_bell_continuous_wape_calibration import EXPECTED_COUNTS
from compare_bell_telemetry import rows as csv_rows


def corner_statistics(moves):
    """일반 이송 경계의 상대 속도 제한을 집계하고 통과속도 0인 경계를 제외한다."""
    strength = 0.0
    eligible = limited = 0
    for left, right in pairwise(moves):
        if left.rapid or right.rapid or right.stop_before:
            continue
        cap = bell.corner_cap(left, right)
        if cap <= 0:
            continue
        reduction = 1 - cap / min(left.limit, right.limit)
        eligible += 1
        if reduction > 0:
            limited += 1
            strength += reduction
    return {
        "eligible_feed_boundaries": eligible,
        "corner_limited_boundaries": limited,
        "corner_limited_boundary_share_pct": 100 * limited / eligible if eligible else None,
        "corner_limit_strength_pct": 100 * strength / eligible if eligible else None,
    }


def read_job(project, calibration, job):
    """상호작용 보정에 포함된 프로그램만 찾아 같은 Bell 계산 구간을 읽는다."""
    source = calibration / job / "program_comparison.csv"
    fields = ("work_order", "program_id", "planned_segments", "v06_actual_minutes",
              "interaction_adjusted_minutes", "interaction_adjusted_error_minutes")
    saved = list(csv_rows(source, *fields))
    if len(saved) != EXPECTED_COUNTS[job]:
        raise ValueError(f"{source}: v06 표본 {len(saved)}개, 예상 {EXPECTED_COUNTS[job]}개")
    paths = bell.find_programs(project / "analysis" / job / "nc data")
    seen = set()
    details = []
    for index, row in enumerate(saved, 1):
        name = row["program_id"]
        key = bell.normalize_id(name)
        actual = bell.number(row["v06_actual_minutes"])
        predicted = bell.number(row["interaction_adjusted_minutes"])
        error = bell.number(row["interaction_adjusted_error_minutes"])
        if (row["work_order"] != job or not key or key in seen or actual is None or actual <= 0
                or predicted is None or predicted <= 0 or error is None
                or not math.isclose(predicted - actual, error, rel_tol=0, abs_tol=0.000003)):
            raise ValueError(f"{source}: 프로그램 식별자 또는 보정 수치 오류 ({name})")
        if key not in paths:
            raise ValueError(f"{job}/{name}: 대응하는 NC 파싱 파일이 없습니다.")
        seen.add(key)
        print(f"[{job}] {index}/{len(saved)} {name}", flush=True)
        _, blocks = paths[key]
        stem = blocks.name.removesuffix(bell.BLOCK_SUFFIX)
        events, _, _ = bell.read_events(blocks.with_name(stem + "_nc_events.csv"))
        parsed_name, moves, _, _ = bell.read_segments(blocks, events, 0.0, keep_blocks=False)
        if parsed_name.casefold() != stem.casefold() or len(moves) != int(row["planned_segments"]):
            raise ValueError(f"{job}/{name}: NC 파일명 또는 계산 구간 수가 저장된 결과와 다릅니다.")
        features = corner_statistics(moves)
        del moves
        details.append({
            "work_order": job, "program_id": name, "planned_segments": int(row["planned_segments"]),
            **features, "v06_actual_minutes": actual, "interaction_adjusted_minutes": predicted,
            "signed_error_minutes": error, "signed_error_pct": 100 * error / actual,
            "error_direction": "over" if error > 0 else "under" if error < 0 else "exact",
            "absolute_error_minutes": abs(error),
        })
    return details


def group_programs(records, overall_error):
    """작업번호별 중앙값으로 강도를 나누고 프로그램별 전체 절대오차 기여도를 붙인다."""
    values = [row["corner_limit_strength_pct"] for row in records
              if row["corner_limit_strength_pct"] is not None]
    cutoff = median(values) if values else None
    groups = {"all": records, "above_median": [], "at_or_below_median": [], "no_eligible_boundaries": []}
    for row in records:
        strength = row["corner_limit_strength_pct"]
        if strength is None:
            group = "no_eligible_boundaries"
        else:
            group = "above_median" if strength > cutoff else "at_or_below_median"
        groups[group].append(row)
        row["intensity_group"] = group
        row["overall_absolute_error_share_pct"] = (
            100 * row["absolute_error_minutes"] / overall_error if overall_error else None
        )
    return groups, cutoff


def self_check():
    """직선의 0% 포함과 급속·명시적 정지·코너 정지 경계 제외를 확인한다."""
    straight = bell.Segment((1, 0, 0), 10, 4, 8, False, "W2", 1, False, 2)
    turn = bell.Segment((0, 1, 0), 10, 4, 8, False, "W2", 1, False, 2)
    rapid = bell.Segment((1, 0, 0), 10, 4, 8, True, "W2", 1, False, 2)
    stop = bell.Segment((1, 0, 0), 10, 4, 8, False, "W2", 1, True, 2)
    reverse = bell.Segment((-1, 0, 0), 10, 4, 8, False, "W2", 1, False, 2)
    result = corner_statistics([straight, straight, turn, rapid, turn, stop, reverse])
    assert result["eligible_feed_boundaries"] == 2 and result["corner_limited_boundaries"] == 1
    assert math.isclose(result["corner_limit_strength_pct"], 50 * (1 - bell.corner_cap(straight, turn) / 10))
    assert corner_statistics([straight, rapid])["corner_limit_strength_pct"] is None


def main():
    """작업번호별 프로그램 상세와 강도별 오차 비교표를 저장한다."""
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
    calibration = args.calibration_root or tests / "bell_continuous_interaction_calibration_v06"
    output = args.output_dir or tests / "bell_corner_limit_audit_v06"
    if output.exists():
        parser.error(f"출력 폴더가 이미 있습니다. {output}")

    jobs = {job: read_job(args.project_root, calibration, job) for job in WORK_ORDERS}
    all_rows = [row for rows in jobs.values() for row in rows]
    overall_error = math.fsum(row["absolute_error_minutes"] for row in all_rows)
    summary = summarize("", {"all": all_rows}, None, overall_error)
    summary[0]["job_median_corner_limit_strength_pct"] = summary[0].pop("job_median_intensity")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        stage = Path(temp) / "result"
        stage.mkdir()
        for job, rows in jobs.items():
            groups, cutoff = group_programs(rows, overall_error)
            report = summarize(job, groups, cutoff, overall_error)
            for row in report:
                row["job_median_corner_limit_strength_pct"] = row.pop("job_median_intensity")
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
