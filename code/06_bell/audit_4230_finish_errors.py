"""기존 Bell 결과에서 26M4230D_F03 3축정삭의 과대예측 범위를 좁힌다.

python3 -B /home/aivill/toolpath/code/06_bell/audit_4230_finish_errors.py

시간은 저장된 Bell 누적시간과 원본 run_seconds_inc로 비교한다.
블록별 실측시간과 감속 원인은 추정하지 않는다. 위치 정합은 로그 라벨 수준이다.
"""

import argparse
from collections import defaultdict
from itertools import groupby, pairwise
import json
import math
from pathlib import Path

import compare_bell_telemetry as cmp
import estimate_bell_time as bell
from audit_bell_minimum_time import write_csv


JOB = "26M4230D_F03"


def select_windows(run, min_coverage, count):
    """커버리지를 충족한 3축정삭 프로그램에서 초 단위 과대예측 상위 구간을 고른다."""
    coverage = {}
    for row in cmp.rows(run / "telemetry/bell_match_summary.csv", "work_order", "scope",
                        "program_id", "compared_to_target_pct"):
        program = cmp.key(row["program_id"])
        process = program.rsplit("/", 1)[0].rsplit("/", 1)[-1].replace(" ", "")
        rate = cmp.number(row["compared_to_target_pct"])
        if (row["work_order"] == JOB and row["scope"] == "program" and process == "3축정삭"
                and rate is not None and rate >= min_coverage):
            coverage[program] = rate
    candidates = []
    fields = ("work_order", "program_id", "cycle_no", "status", "start_epoch", "end_epoch",
              "start_label", "end_label", "actual_run_seconds", "bell_seconds", "error_seconds")
    for row in cmp.rows(run / "telemetry/bell_runtime_windows.csv", *fields):
        program = cmp.key(row["program_id"])
        error = cmp.number(row["error_seconds"])
        if row["work_order"] == JOB and program in coverage and row["status"] == "matched" and error and error > 0:
            candidates.append({**{k: row[k] for k in fields if k != "status"},
                               "coverage_pct": coverage[program], "error_seconds": error})
    if not candidates:
        raise ValueError("커버리지 기준을 충족하는 3축정삭 과대예측 구간이 없습니다.")
    return sorted(candidates, key=lambda row: -row["error_seconds"])[:count]


def load_runtime(root, run, windows, log_dir, review):
    """기존 회차 선택·경계 규칙을 재사용해 대상 회차의 원본 가동 로그를 확보한다."""
    paths = cmp.read_bell_paths(run)
    _, cycles = cmp.read_selection(
        JOB, review, root / "analysis" / JOB / "validation/program_cycle_details.csv", paths,
    )
    wanted = {(cmp.key(w["program_id"]), w["cycle_no"]) for w in windows}
    fields = ("id", "machine_id", "epoch", "work_order_no", "program_name",
              "program_line", "run_seconds_inc", "delta_seconds")
    for row in cmp.rows(log_dir / "runtime_samples.csv", *fields):
        name = cmp.key(row["program_name"]).rsplit("/", 1)[-1]
        if row["work_order_no"].strip() != JOB or name not in cycles:
            continue
        epoch = int(row["epoch"])
        hits = [c for c in cycles[name] if c.start <= epoch <= c.end]
        if len(hits) == 1 and (cmp.key(hits[0].program.name), hits[0].number) in wanted:
            hits[0].runtime.append(row)
    runtime = {}
    for candidates in cycles.values():
        for cycle in candidates:
            identity = (cmp.key(cycle.program.name), cycle.number)
            if identity in wanted:
                runtime[identity] = cmp.cycle_runtime(cycle)
    return paths, runtime


def load_feeds(run, windows):
    """기존 좌표 라벨 매칭 결과의 이송속도 샘플을 읽는다."""
    scopes = defaultdict(list)
    for w in windows:
        scopes[cmp.key(w["program_id"]), w["cycle_no"]].append(
            (int(w["start_epoch"]), int(w["end_epoch"]))
        )
    result = defaultdict(set)
    speeds = ("actual_feed_mm_min", "target_feed_mm_min", "override_feed_percent")
    for row in cmp.rows(run / "telemetry/bell_telemetry_match.csv", "work_order", "program_id",
                        "cycle_no", "machine_id", "epoch", "nc_label", "status", *speeds):
        identity = cmp.key(row["program_id"]), row["cycle_no"]
        if row["work_order"] != JOB or row["status"] != "matched" or identity not in scopes:
            continue
        epoch = int(row["epoch"])
        if any(start <= epoch <= end for start, end in scopes[identity]):
            result[(*identity, row["machine_id"], epoch, cmp.label(row["nc_label"]))].add(
                tuple(cmp.number(row[k]) for k in speeds)
            )
    return result


def compare_window(window, runtime, blocks, feeds, max_gap):
    """연속한 가동 로그 시각 사이의 저장 Bell 시간과 실측 증가분을 비교한다."""
    identity = cmp.key(window["program_id"]), window["cycle_no"]
    start, end = (int(window[f"{side}_epoch"]) for side in ("start", "end"))
    lo, hi = (int(window[f"{side}_label"]) for side in ("start", "end"))
    selected = [r for r in runtime if start <= int(r["epoch"]) <= end]
    groups = [list(g) for _, g in groupby(selected, key=lambda r: int(r["epoch"]))]
    points = list(cmp.runtime_points(selected))
    actual = math.fsum(p.run_seconds for p in points if p.epoch > start)
    if (not points or (points[0].epoch, points[-1].epoch) != (start, end)
            or (points[0].last_label, points[-1].last_label) != (lo, hi)
            or not math.isclose(actual, float(window["actual_run_seconds"]), abs_tol=1e-6, rel_tol=0)):
        return "original_window_not_reproduced", []
    if (lo not in blocks or hi not in blocks or not math.isclose(
            blocks[hi][0] - blocks[lo][0], float(window["bell_seconds"]), abs_tol=1e-6, rel_tol=0)):
        return "saved_bell_window_not_reproduced", []

    details = []
    for i, (left, right) in enumerate(pairwise(points)):
        a, b = left.last_label, right.last_label
        elapsed = right.epoch - left.epoch
        inc = [cmp.number(r["run_seconds_inc"]) for r in groups[i + 1]]
        unique = all(len({cmp.label(r["program_line"]) for r in g}) == 1 for g in groups[i:i + 2])
        predicted = error = None
        if a is None or b is None or not unique:
            status = "ambiguous_runtime_label"
        elif max(elapsed, right.delta_seconds) > max_gap:
            status = "sample_gap"
        elif b <= a or left.line_reversal or right.line_reversal:
            status = "no_forward_progress"
        elif any(v is None or v < 0 for v in inc) or not 0 < right.run_seconds <= elapsed:
            status = "runtime_increment_unconfirmed"
        elif a not in blocks or b not in blocks or blocks[b][0] < blocks[a][0]:
            status = "saved_bell_boundary_missing_or_invalid"
        else:
            predicted = blocks[b][0] - blocks[a][0]
            error = predicted - right.run_seconds
            status = "matched_log_labels"
        row = {"start_epoch": left.epoch, "end_epoch": right.epoch, "start_label": a, "end_label": b,
               "elapsed_seconds": elapsed, "logged_seconds": right.run_seconds,
               "bell_seconds": predicted, "error_seconds": error, "status": status}
        for side, point, n in (("start", left, a), ("end", right, b)):
            sample = feeds.get((*identity, selected[0]["machine_id"], point.epoch, n), set())
            for field, value in zip(("actual_feed", "target_feed", "override_percent"),
                                    next(iter(sample)) if len(sample) == 1 else (None,) * 3):
                row[f"{side}_{field}"] = value
            for field, value in zip(("bell_entry", "bell_exit", "bell_peak"), blocks.get(n, (None,) * 4)[1:]):
                row[f"{side}_{field}"] = value
        details.append(row)
    return "checked", details


def fill_nc_context(path, spans):
    """과대예측 상위 범위의 양 끝과 가장 낮은 저장 경계 속도 주변의 NC 명령을 붙인다."""
    wanted = {n + offset for s in spans for n in (s["start_label"], s["end_label"], s["slow_label"])
              if n is not None for offset in (-1, 0, 1)}
    commands = {}
    for r in cmp.rows(path, "nc_label", "raw_text", "feed_rate_effective"):
        n = cmp.label(r["nc_label"])
        if n in wanted:
            commands[n] = (r["raw_text"], r["feed_rate_effective"]) if n not in commands else (None, None)
    for s in spans:
        for side in ("start", "end", "slow"):
            n = s[f"{side}_label"]
            s[f"{side}_nc"], s[f"{side}_nc_feed"] = commands.get(n, (None, None))
            s[f"{side}_previous_nc"] = commands.get(n - 1, (None, None))[0] if n is not None else None
            s[f"{side}_next_nc"] = commands.get(n + 1, (None, None))[0] if n is not None else None


def main():
    """기존 결과와 원본 로그로 과대예측 구간·인접 샘플 범위 CSV를 작성한다."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--bell-run", type=Path)
    parser.add_argument("--log-dir", type=Path)
    parser.add_argument("--review", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--min-coverage", type=float, default=80.0)
    parser.add_argument("--top-windows", type=int, default=10)
    parser.add_argument("--top-spans", type=int, default=3)
    parser.add_argument("--max-gap-seconds", type=int, default=10)
    args = parser.parse_args()
    if not 0 <= args.min_coverage <= 100 or min(args.top_windows, args.top_spans, args.max_gap_seconds) <= 0:
        parser.error("커버리지는 0~100, 나머지 진단 옵션은 양수여야 합니다.")
    root = args.project_root
    test = root / "bell/test"
    run = args.bell_run or test / "bell_corner_supplier_v06/corner_1.0" / JOB / "run_001"
    review = args.review or root / "analysis/targets/review" / f"target_review_{JOB}.csv"
    settings = json.loads((run / "estimate/bell_settings.json").read_text(encoding="utf-8-sig"))
    if any(settings[k] != 1.0 for k in ("acceleration_scale", "jerk_scale", "corner_speed_scale")):
        parser.error("가속도·저크·코너가 모두 1.0배인 기존 Bell 결과를 지정하세요.")
    windows = select_windows(run, args.min_coverage, args.top_windows)
    paths, runtime = load_runtime(root, run, windows, args.log_dir or cmp.resolve_log_dir(root / "data", JOB), review)
    feeds = load_feeds(run, windows)
    parsed = bell.find_programs(root / "analysis" / JOB / "nc data")
    by_program = defaultdict(list)
    for rank, w in enumerate(windows, 1):
        w["window_rank"] = rank
        by_program[cmp.key(w["program_id"])].append(w)

    all_intervals, all_spans = [], []
    for program, selected in by_program.items():
        blocks, _ = cmp.read_blocks(paths[program][1])
        spans = []
        for w in selected:
            raw, status = runtime.get((program, w["cycle_no"]), ([], "selected_cycle_missing"))
            status, intervals = compare_window(w, raw, blocks, feeds, args.max_gap_seconds) if status == "matched" else (status, [])
            w["diagnosis_status"] = status
            matched = [r for r in intervals if r["status"] == "matched_log_labels"]
            w["compared_intervals"] = len(matched)
            w["excluded_intervals"] = len(intervals) - len(matched)
            w["compared_logged_seconds"] = math.fsum(r["logged_seconds"] for r in matched)
            w["compared_error_seconds"] = math.fsum(r["error_seconds"] for r in matched)
            w["compared_share_pct"] = 100 * w["compared_logged_seconds"] / float(w["actual_run_seconds"])
            identity = {k: w[k] for k in ("work_order", "program_id", "cycle_no", "window_rank")}
            all_intervals.extend({**identity, **r} for r in intervals)
            positive = sorted((r for r in matched if r["error_seconds"] > 0),
                              key=lambda r: -r["error_seconds"])
            for r in positive[:args.top_spans]:
                a, b = r["start_label"], r["end_label"]
                slow = min((n for n in blocks if a <= n <= b), key=lambda n: min(blocks[n][1:3]))
                spans.append({**identity, **r, "slow_label": slow, "slow_bell_entry": blocks[slow][1],
                              "slow_bell_exit": blocks[slow][2], "cause": "unconfirmed"})
        if spans:
            fill_nc_context(parsed[program][1], spans)
        all_spans.extend(spans)

    output = args.output_dir or test / "bell_4230_finish_errors"
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "finish_windows.csv", windows)
    write_csv(output / "finish_sample_intervals.csv", all_intervals or [{"status": "no_reproduced_windows"}])
    write_csv(output / "finish_nc_context.csv", all_spans or [{"status": "no_positive_matched_intervals"}])


if __name__ == "__main__":
    main()
