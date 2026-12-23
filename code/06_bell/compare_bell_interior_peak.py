"""기존 가속·감속 연결에서 최고속도 위치를 직선 내부까지 넓혀 비교한다.

GPU 단일: python3 -B /home/aivill/toolpath/code/06_bell/compare_bell_interior_peak.py --work-order 26M4230D_F03
GPU 전체: 위 명령의 --work-order 대신 --all-work-orders
결과: bell/test/bell_interior_peak_v06/<작업번호>/{program_comparison,wape_summary}.csv
"""

import argparse
from collections import defaultdict
import csv
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import compare_bell_accel_decel as boundary
import estimate_bell_continuous_job as current
import estimate_bell_time as bell
from compare_bell_continuous_no_time_gate import WORK_ORDERS


def interior_at_speed(rising, falling, overlap, peak):
    """같은 직선에서 양쪽 곡선이 만날 수 있으면 시간과 연결 경계 수를 반환한다."""
    up = boundary.side_placement(rising, peak)
    down = boundary.side_placement(falling, peak)
    if up is None or down is None or peak <= 0:
        return None
    up_duration, up_start, up_slack, up_carried = up
    down_duration, down_start, down_slack, down_carried = down

    # 양쪽이 같은 직선을 통째로 포함해 계산했으므로 중복 거리를 한 번 뺀다.
    split_min = max(0.0, overlap - up_slack)
    split_max = min(overlap, down_slack)
    if split_min > split_max or split_max <= bell.EPS or split_min >= overlap - bell.EPS:
        return None
    if not (up_carried + down_carried):
        return None
    seconds = up_duration + down_duration + max(0.0, up_slack + down_slack - overlap) / peak
    if up_start:
        seconds += up_start / rising[0]
    if down_start:
        seconds += down_start / falling[0]
    return seconds, up_carried + down_carried


def interior_candidate(moves, speeds, first, segment, last):
    """선택한 직선 내부에서 제약을 만족하는 최고속도 후보를 찾는다."""
    overlap = moves[segment].length
    rising = boundary.ramp_side(moves[first:segment + 1], speeds[first])
    falling = boundary.ramp_side(moves[segment:last][::-1], speeds[last], reverse=True)
    low, high = max(speeds[first], speeds[last]), moves[segment].limit
    if high <= low:
        return None

    def evaluate(peak):
        """해당 최고속도를 사용하는 내부 전환 후보를 계산한다."""
        return interior_at_speed(rising, falling, overlap, peak)

    # 연결 경계 수는 속도에 따라 달라지므로 거리 제약과 분리해서 이분 탐색한다.
    def fits(peak):
        """양쪽 속도 전환을 직선 내부에 배치할 거리가 충분한지 확인한다."""
        up = boundary.side_placement(rising, peak)
        down = boundary.side_placement(falling, peak)
        if up is None or down is None:
            return False
        lo, hi = max(0.0, overlap - up[2]), min(overlap, down[2])
        return lo <= hi and hi > bell.EPS and lo < overlap - bell.EPS

    if not fits(low):
        return None
    if fits(high):
        return evaluate(high)
    for _ in range(18):
        if high - low <= bell.SPEED_ABS_TOL_MM_S:
            break
        middle = (low + high) / 2
        if fits(middle):
            low = middle
        else:
            high = middle
    return evaluate(low)


def refine_peak(moves, speeds, first, pivot, last, reference):
    """기존 전환 경계 양옆 직선을 시험하고 이동시간이 짧아질 때만 교체한다."""
    # shortcut: 이미 채택된 가속·감속 묶음과 전환점 양옆 두 직선만 탐색한다.
    for segment in (pivot - 1, pivot):
        candidate = interior_candidate(moves, speeds, first, segment, last)
        if candidate is not None and candidate[0] < reference[0] - bell.EPS:
            reference = candidate
    return reference


def motion_time(moves):
    """기존 묶음 선택과 제약을 재사용해 직선 내부 전환을 적용한다."""
    return boundary.motion_time(moves, refine_peak=refine_peak)


def read_reference(path):
    """저장된 경계 전환 결과를 중복 없이 프로그램 ID별로 읽는다."""
    required = {"work_order", "program_id", "v06_actual_minutes", "shared_dwell_minutes",
                "current_total_minutes", "accel_decel_total_minutes", "accel_decel_carried_boundaries"}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if missing := required - set(reader.fieldnames or ()):
            raise ValueError(f"{path}: 필수 열 누락 {sorted(missing)}")
        rows = {}
        for row in reader:
            key = bell.normalize_id(row["program_id"])
            if not key or key in rows:
                raise ValueError(f"{path}: 비어 있거나 중복된 프로그램 ID {key}")
            rows[key] = row
    return rows


def compare_job(root, job, continuous_root, reference_path):
    """같은 v06 표본과 드웰로 경계 전환과 직선 내부 전환을 비교한다."""
    baseline = read_reference(reference_path)
    predicted = boundary.compare_job(root, job, continuous_root, predict_motion=motion_time)
    if baseline.keys() != {bell.normalize_id(row["program_id"]) for row in predicted}:
        raise ValueError(f"{job}: 경계 전환과 비교할 프로그램 표본이 다릅니다.")

    rows = []
    for row in predicted:
        name = row["program_id"]
        old = baseline[bell.normalize_id(name)]
        actual = row["v06_actual_minutes"]
        saved_time = bell.number(old["accel_decel_total_minutes"])
        fields = ("v06_actual_minutes", "shared_dwell_minutes", "current_total_minutes")
        if (old["work_order"] != job or saved_time is None or saved_time <= 0
                or any((value := bell.number(old[field])) is None
                       or not math.isclose(value, row[field], abs_tol=1e-6, rel_tol=0) for field in fields)):
            raise ValueError(f"{job}: 저장된 경계 전환 결과의 실측, 드웰 또는 기준값이 다릅니다. {name}")
        rows.append({
            "work_order": job, "program_id": name, "process_folder": row["process_folder"],
            "v06_actual_minutes": actual, "shared_dwell_minutes": row["shared_dwell_minutes"],
            "boundary_total_minutes": saved_time, "interior_total_minutes": row["accel_decel_total_minutes"],
            "boundary_error_minutes": saved_time - actual, "interior_error_minutes": row["accel_decel_error_minutes"],
            "boundary_carried_boundaries": int(old["accel_decel_carried_boundaries"]),
            "interior_carried_boundaries": row["accel_decel_carried_boundaries"],
        })
    return rows


def summarize(scope, job, process, rows):
    """동일 표본에서 두 전환 방식의 시간, 오차와 연결 경계 수를 집계한다."""
    actual = math.fsum(row["v06_actual_minutes"] for row in rows)
    result = {"scope": scope, "work_order": job, "process_folder": process,
              "compared_programs": len(rows), "v06_actual_minutes": actual}
    for model in ("boundary", "interior"):
        errors = [row[f"{model}_error_minutes"] for row in rows]
        result[f"{model}_total_minutes"] = math.fsum(row[f"{model}_total_minutes"] for row in rows)
        result[f"{model}_wape_pct"] = 100 * math.fsum(map(abs, errors)) / actual
        result[f"{model}_signed_error_pct"] = 100 * math.fsum(errors) / actual
        result[f"{model}_carried_boundaries"] = sum(row[f"{model}_carried_boundaries"] for row in rows)
    result["interior_minus_boundary_wape_pp"] = result["interior_wape_pct"] - result["boundary_wape_pct"]
    return result


def self_check():
    """겹치는 직선 길이가 양쪽 시간에 한 번만 들어가는지 확인한다."""
    move = bell.Segment((1, 0, 0), 10, 1200, 15000, False, "W", 0.01, False, 1.0)
    side = boundary.ramp_side([move, move], 1.0)
    ramp = boundary.side_profile(side, 10.0)
    overlap = interior_at_speed(side, side, 1.0, 10.0)
    assert interior_at_speed(side, side, 5.0, 10.0) is None
    if overlap is not None:
        assert math.isclose(overlap[0], 2 * ramp[0] - 0.1)
    carry_side = (0.0, 1.0, ((0.01, 10.0),), 1200.0, 15000.0)
    assert interior_at_speed(carry_side, carry_side, 1.0, 10.0)[1] == 2


def main():
    """저장된 경계 전환을 기준으로 작업번호별 비교 CSV를 저장한다."""
    parser = argparse.ArgumentParser(description=__doc__)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--work-order", nargs="+", choices=WORK_ORDERS)
    selection.add_argument("--all-work-orders", action="store_true")
    parser.add_argument("--project-root", type=Path, default=current.ROOT)
    parser.add_argument("--continuous-root", type=Path)
    parser.add_argument("--boundary-root", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--self-check", action="store_true")
    args = parser.parse_args()
    if args.self_check:
        self_check()
        return

    jobs = WORK_ORDERS if args.all_work_orders else args.work_order or ("26M4230D_F03",)
    if len(set(jobs)) != len(jobs):
        parser.error("같은 작업번호를 중복 지정할 수 없습니다.")
    tests = args.project_root / "bell/test"
    continuous_root = args.continuous_root or tests / "bell_continuous"
    boundary_root = args.boundary_root or tests / "bell_accel_decel_v06"
    output_root = args.output_dir or tests / "bell_interior_peak_v06"
    for job in jobs:
        reference = boundary_root / job / "program_comparison.csv"
        if not reference.is_file():
            parser.error(f"저장된 경계 전환 비교표가 없습니다. {reference}")
        if (output_root / job).exists():
            parser.error(f"결과 폴더가 이미 있습니다. {output_root / job}")

    for job in jobs:
        rows = compare_job(args.project_root, job, continuous_root, boundary_root / job / "program_comparison.csv")
        groups = defaultdict(list)
        for row in rows:
            groups[row["process_folder"]].append(row)
        summaries = [summarize("work_order", job, "", rows)]
        summaries.extend(summarize("process", job, name, group) for name, group in sorted(groups.items()))
        output_root.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=output_root) as temp:
            stage = Path(temp) / "result"
            stage.mkdir()
            bell.write_rows(stage / "program_comparison.csv", rows, tuple(rows[0]))
            bell.write_rows(stage / "wape_summary.csv", summaries, tuple(summaries[0]))
            stage.rename(output_root / job)
        print(output_root / job, flush=True)


if __name__ == "__main__":
    main()
