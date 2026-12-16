r"""예상 주축 회전수와 가공 중 온도 상승의 관계를 검증한다.

실행 예:
    python -B "D:\toolpath\code\04_analysis\analyze_spindle_heat.py" --work-order 26M3210D_F03
    python -B "D:\toolpath\code\04_analysis\analyze_spindle_heat.py" --all

--program-id 16R2/SR2.H 로 한 프로그램을 점검할 수 있다.
필요 패키지: numpy, pandas. 각 작업번호의 분석 결과는 하나의 JSON에 기록한다.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.model2_training import MODEL2_DATASET_PREFIX, parsed_block_sources, read_csv, reviewed_model2_root
from common.paths import WORK_ROOT, get_dataset_paths
from common.program_ids import normalize_program_id


SENSORS = ("spindle_motor_temp", "spindle_bearing_temp")
REVOLUTIONS = "estimated_spindle_feed_revolutions"
START_CODES = {3, 4, 13, 14}
STOP_CODES = {2, 5, 30}


def estimate_spindle_revolutions(blocks: Path, *, high_rpm: float | None = None) -> dict:
    """주축 가동 이송 블록의 예상 회전수와 요청 시 고속 이송시간을 합산한다."""
    events = read_csv(blocks.with_name(blocks.name.removesuffix("_blocks.csv") + "_events.csv"))
    switches = sorted(
        (int(row["line_no"]), float(row["m_code"]) in START_CODES)
        for row in events
        if row["m_code"] and float(row["m_code"]) in START_CODES | STOP_CODES
    )
    switch_lines = np.array([line for line, _ in switches])
    states = np.array([-1, *(int(on) for _, on in switches)])
    total_time = known_time = unknown_time = stopped_time = revolutions = high_time = 0.0
    fields = ["line_no", "move_distance", "move_distance_status", "feed_rate_effective",
              "spindle_speed_effective"]
    for chunk in pd.read_csv(blocks, usecols=fields, dtype=str, chunksize=150_000):
        distance, feed, rpm = (pd.to_numeric(chunk[col], errors="coerce").to_numpy(float)
                               for col in ("move_distance", "feed_rate_effective", "spindle_speed_effective"))
        timed = (chunk["move_distance_status"].ne("rotary_only").to_numpy()
                 & np.isfinite(distance) & (distance > 0) & np.isfinite(feed) & (feed > 0))
        minutes = distance[timed] / feed[timed]
        state = states[np.searchsorted(switch_lines, chunk.loc[timed, "line_no"].to_numpy(int), side="right")]
        rpm = rpm[timed]
        known = (state == 1) & np.isfinite(rpm) & (rpm > 0)
        total_time += float(minutes.sum())
        known_time += float(minutes[known].sum())
        unknown_time += float(minutes[(state != 0) & ~known].sum())
        stopped_time += float(minutes[state == 0].sum())
        revolutions += float((minutes[known] * rpm[known]).sum())
        if high_rpm is not None:
            high_time += float(minutes[known & (rpm >= high_rpm)].sum())
    # shortcut: M-code는 같은 블록부터 적용하며, 서브프로그램 전개 및 설비별 전용 M-code는 후속 검증 대상이다.
    result = {
        REVOLUTIONS: revolutions if known_time else None,
        "program_feed_time_minutes": total_time,
        "spindle_feed_minutes_with_rpm": known_time,
        "spindle_feed_minutes_unknown": unknown_time,
        "spindle_feed_minutes_stopped": stopped_time,
        "spindle_feed_time_coverage": (known_time + stopped_time) / total_time if total_time else None,
    }
    if high_rpm is not None:
        result["high_spindle_feed_minutes"] = high_time if known_time else None
    return result


def controller_path(series: pd.Series) -> pd.Series:
    """컨트롤러의 프로그램 경로를 공통 형식으로 변환한다."""
    return series.fillna("").map(normalize_program_id)


def collect_execution_temperatures(paths, programs: dict, ambiguous: set, edge_seconds: int) -> list:
    """설비·프로그램 경로·시간으로 실행별 온도를 연결하고 채널별 상승량을 계산한다."""
    execution_cols = ["id", "machine_id", "program_name", "work_order_no", "started_epoch",
                      "ended_epoch", "last_seen_epoch", "run_seconds", "end_reason"]
    sample_cols = ["machine_id", "program_no", "work_order_no", "epoch", *SENSORS]
    runtime = paths.runtime_csv_root
    executions = pd.read_csv(runtime / "runtime_program_executions.csv", usecols=execution_cols, dtype=str)
    telemetry = pd.read_csv(runtime / "machining_telemetry.csv", usecols=sample_cols, dtype=str)
    job = paths.dataset_name.upper()
    executions = executions.loc[executions["work_order_no"].str.strip().str.upper().eq(job)].copy()
    telemetry = telemetry.loc[telemetry["work_order_no"].str.strip().str.upper().eq(job)].copy()
    for frame, program_col in ((executions, "program_name"), (telemetry, "program_no")):
        frame["program"] = controller_path(frame[program_col])
        frame["machine"] = frame["machine_id"].fillna("").str.strip().str.casefold()
    executions["start"] = pd.to_numeric(executions["started_epoch"], errors="coerce")
    executions["end"] = pd.to_numeric(executions["ended_epoch"], errors="coerce").fillna(
        pd.to_numeric(executions["last_seen_epoch"], errors="coerce"))
    for col in ("epoch", *SENSORS):
        telemetry[col] = pd.to_numeric(telemetry[col], errors="coerce")
    groups = {key: group.sort_values("epoch") for key, group in
              telemetry.dropna(subset=["epoch"]).groupby(["machine", "program"], sort=False)}
    results = []
    for key, group in executions.groupby(["machine", "program"], sort=False):
        basename = key[1].rsplit("/", 1)[-1]
        if basename not in programs and basename not in ambiguous:
            continue
        samples = groups.get(key)
        epochs = samples["epoch"].to_numpy(float) if samples is not None else np.empty(0)
        overlapping = set()
        latest_end = -np.inf
        latest_id = None
        for e in group.sort_values("start").itertuples():
            if not (np.isfinite(e.start) and np.isfinite(e.end) and e.end > e.start):
                continue
            if e.start < latest_end:
                overlapping.update((latest_id, e.id))
            if e.end > latest_end:
                latest_end, latest_id = e.end, e.id
        for e in group.itertuples():
            result = {"work_order": job, "execution_id": e.id, "program_id": programs.get(basename),
                      "controller_program": key[1], "machine_id": key[0], "end_reason": e.end_reason,
                      "run_seconds": float(e.run_seconds) if pd.notna(e.run_seconds) else None,
                      "spindle_motor_temp_delta": None, "spindle_bearing_temp_delta": None}
            results.append(result)
            if basename in ambiguous:
                result["status"] = "ambiguous_nc_basename"
                continue
            if not key[0] or not (np.isfinite(e.start) and np.isfinite(e.end) and e.end > e.start):
                result["status"] = "invalid_execution_interval"
                continue
            if e.id in overlapping:
                result["status"] = "overlapping_execution"
                continue
            if not result["run_seconds"] or result["run_seconds"] <= 0:
                result["status"] = "no_reported_run"
                continue
            lo, hi = np.searchsorted(epochs, [e.start, e.end], side="left")
            result.update(start_epoch=float(e.start), end_epoch=float(e.end), sample_count=int(hi - lo))
            window = samples.iloc[lo:hi] if hi > lo else None
            for sensor in SENSORS:
                valid = window.loc[np.isfinite(window[sensor]) & window[sensor].ne(0)] if window is not None else None
                count = 0 if valid is None else valid["epoch"].nunique()
                result[f"{sensor}_valid_timestamps"] = int(count)
                if count < 5:
                    result[f"{sensor}_status"] = "fewer_than_5_timestamps"
                    continue
                first, last = float(valid["epoch"].iloc[0]), float(valid["epoch"].iloc[-1])
                if first - e.start > edge_seconds or e.end - last > edge_seconds:
                    result[f"{sensor}_status"] = "execution_boundary_gap"
                    continue
                start = float(valid.loc[valid["epoch"].eq(first), sensor].median())
                peak = float(valid[sensor].max())
                result.update({f"{sensor}_start": start, f"{sensor}_peak": peak,
                               f"{sensor}_delta": peak - start, f"{sensor}_status": "ok"})
            result["status"] = "ok" if any(result[f"{s}_delta"] is not None for s in SENSORS) else "insufficient_temperature"
    return results


def summarize_relationship(programs: list, executions: list) -> list:
    """프로그램별 중앙값으로 순위 상관과 예상 이송시간·시작온도를 보정한 순위 상관을 계산한다."""
    summaries = []
    for sensor in SENSORS:
        delta, start = f"{sensor}_delta", f"{sensor}_start"
        valid = [r for r in executions if r[delta] is not None]
        summary = {"sensor": sensor, "executions": len(valid), "programs": 0,
                   "spearman": None, "adjusted_rank_correlation": None}
        summaries.append(summary)
        if not valid:
            continue
        observed = pd.DataFrame(valid).groupby("program_id", as_index=False)[[delta, start]].median()
        joined = pd.DataFrame(programs).merge(observed, on="program_id").dropna(subset=[REVOLUTIONS])
        summary["programs"] = len(joined)
        if len(joined) < 5:
            continue
        ranks = joined[[REVOLUTIONS, delta, "program_feed_time_minutes", start]].rank().to_numpy()
        association = pd.DataFrame(ranks[:, :2]).corr().iloc[0, 1]
        summary["spearman"] = float(association) if np.isfinite(association) else None
        controls = np.column_stack((np.ones(len(ranks)), ranks[:, 2:]))
        residual = ranks[:, :2] - controls @ np.linalg.lstsq(controls, ranks[:, :2], rcond=None)[0]
        if (residual.std(axis=0) > 1e-9).all():
            summary["adjusted_rank_correlation"] = float(np.corrcoef(residual.T)[0, 1])
    return summaries


def analyze_work_order(work_order: str, program_id: str | None, edge_seconds: int) -> dict:
    """Model 2 학습 프로그램에 대해 NC 예상 회전수와 온도 진단을 계산한다."""
    paths = get_dataset_paths(work_order)
    dataset = reviewed_model2_root(paths.analysis_base_root) / f"{MODEL2_DATASET_PREFIX}{work_order}.csv"
    sources = parsed_block_sources(paths.analysis_base_root, [work_order])
    ids = [normalize_program_id(row["program_id"]) for row in read_csv(dataset)]
    if len(set(ids)) != len(ids) or "" in ids:
        raise ValueError(f"Invalid or duplicate program IDs: {dataset}")
    selected = [item for item in ids if program_id is None or item == program_id]
    if not selected:
        raise ValueError(f"No matching program in {dataset}: {program_id}")
    # 동명 파일은 학습에서 제외된 NC까지 포함해 판정한다.
    names: dict[str, list[str]] = {}
    for _, item in sources:
        names.setdefault(item.rsplit("/", 1)[-1], []).append(item)
    ambiguous = {name for name, candidates in names.items()
                 if len(candidates) > 1 and any(item in selected for item in candidates)}
    programs = []
    for idx, item in enumerate(selected, 1):
        source = sources.get((work_order, item))
        if not source:
            raise FileNotFoundError(f"Parsed NC blocks missing: {work_order}/{item}")
        programs.append({"program_id": item, "blocks_path": str(source), **estimate_spindle_revolutions(source)})
        if idx % 10 == 0 or idx == len(selected):
            print(f"{work_order}: NC {idx}/{len(selected)}", flush=True)
    unique = {item.rsplit("/", 1)[-1]: item for item in selected if item.rsplit("/", 1)[-1] not in ambiguous}
    executions = collect_execution_temperatures(paths, unique, ambiguous, edge_seconds)
    return {"work_order": work_order, "programs": programs, "executions": executions,
            "relationships": summarize_relationship(programs, executions)}


def main() -> None:
    """작업번호와 출력 위치를 받아 온도 검증 결과를 새 JSON 파일에 저장한다."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    scope = parser.add_mutually_exclusive_group(required=True)
    scope.add_argument("--work-order")
    scope.add_argument("--all", action="store_true")
    parser.add_argument("--program-id")
    parser.add_argument("--edge-seconds", type=int, default=30)
    parser.add_argument("--output", type=Path, default=Path("C:/Users/admin/Downloads/spindle_heat_analysis.json"))
    args = parser.parse_args()
    if args.edge_seconds <= 0 or args.output.suffix.lower() != ".json":
        parser.error("Use a positive --edge-seconds and a .json --output")
    if args.output.exists():
        parser.error(f"Output already exists. Set a new --output: {args.output}")
    if args.all:
        paths = get_dataset_paths("unused", work_root=WORK_ROOT)
        datasets = reviewed_model2_root(paths.analysis_base_root)
        orders = sorted(p.stem.removeprefix(MODEL2_DATASET_PREFIX) for p in datasets.glob(f"{MODEL2_DATASET_PREFIX}*.csv"))
    else:
        orders = [args.work_order.strip().upper()]
    if not orders:
        parser.error("No reviewed Model 2 datasets found")
    program_id = normalize_program_id(args.program_id) if args.program_id else None
    results = [analyze_work_order(order, program_id, args.edge_seconds) for order in orders]
    report = {"edge_seconds": args.edge_seconds, "min_valid_timestamps": 5, "work_orders": results}
    serialized = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)
    with args.output.open("x", encoding="utf-8") as stream:
        stream.write(serialized + "\n")
    print(f"output={args.output}")


if __name__ == "__main__":
    main()
