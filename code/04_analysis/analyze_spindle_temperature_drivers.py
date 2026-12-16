r"""실측 주축 부하·회전속도·냉각 상태와 이후 온도 변화의 관계를 분석한다.

python -B "D:\toolpath\code\04_analysis\analyze_spindle_temperature_drivers.py"

실행마다 5분 관측 구간에서 부하·회전속도·냉각 비율을 계산하고,
관측 종료 0·60·120초 뒤부터 5분간 모터·베어링 온도 변화를 비교한다.
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.paths import get_dataset_paths
from common.program_ids import normalize_program_id


OUTPUT = Path("C:/Users/admin/Downloads/spindle_temperature_drivers_26M3210D_F03.json")
SENSORS = ("spindle_motor_temp", "spindle_bearing_temp")
COOLANT_FLAGS = ("coolant_external_on", "coolant_internal_on", "coolant_air_on")
DRIVERS = ("spindle_load_running_mean", "spindle_rpm_mean", *(f"{c}_ratio" for c in COOLANT_FLAGS))
LAGS_SECONDS = (0, 60, 120)
BIN_SECONDS = 5
MIN_BIN_COVERAGE = 0.8
MIN_CONTROLLED_EXECUTIONS = 10


def load_logs(work_order: str):
    """작업번호에 속한 가공 샘플과 프로그램 실행 이력을 읽는다."""
    root = get_dataset_paths(work_order).runtime_csv_root
    sample_path = root / "machining_telemetry.csv"
    execution_path = root / "runtime_program_executions.csv"
    sample_cols = ["work_order_no", "machine_id", "program_no", "epoch",
                   "spindle_load", "spindle_rpm", "coolant_mode", *COOLANT_FLAGS, *SENSORS]
    execution_cols = ["id", "work_order_no", "machine_id", "program_name",
                      "started_epoch", "ended_epoch", "last_seen_epoch", "run_seconds", "end_reason"]
    samples = pd.read_csv(sample_path, usecols=sample_cols, dtype=str)
    executions = pd.read_csv(execution_path, usecols=execution_cols, dtype=str)
    for df, program_col in ((samples, "program_no"), (executions, "program_name")):
        df.drop(df.index[~df["work_order_no"].str.strip().str.upper().fillna("").eq(work_order)], inplace=True)
        df["machine"] = df["machine_id"].fillna("").str.strip().str.casefold()
        df["program"] = df[program_col].fillna("").map(normalize_program_id)
    for col in ("epoch", "spindle_load", "spindle_rpm", *COOLANT_FLAGS, *SENSORS):
        samples[col] = pd.to_numeric(samples[col], errors="coerce")
        samples[col] = samples[col].where(np.isfinite(samples[col]))
    for sensor in SENSORS:
        samples[sensor] = samples[sensor].where(samples[sensor].ne(0))
    for col in COOLANT_FLAGS:
        samples[col] = samples[col].where(samples[col].isin((0, 1)))
    samples["spindle_load"] = samples["spindle_load"].where(samples["spindle_load"].ge(0))
    samples["spindle_rpm"] = samples["spindle_rpm"].where(samples["spindle_rpm"].ge(0))
    executions["start"] = pd.to_numeric(executions["started_epoch"], errors="coerce")
    executions["end"] = pd.to_numeric(executions["ended_epoch"], errors="coerce").fillna(
        pd.to_numeric(executions["last_seen_epoch"], errors="coerce")
    )
    executions["run_seconds"] = pd.to_numeric(executions["run_seconds"], errors="coerce")
    if samples.empty or executions.empty:
        raise ValueError(f"작업번호에 해당하는 로그가 없습니다. {work_order}")
    return samples, executions, (str(sample_path), str(execution_path))


def sample_diagnostics(samples: pd.DataFrame) -> dict:
    """센서 결측과 모터 정지·가동 중 부하 0 기록을 요약한다."""
    load, rpm = samples["spindle_load"], samples["spindle_rpm"]
    return {
        "rows": len(samples),
        "missing_or_invalid": {col: int(samples[col].isna().sum())
                               for col in ("spindle_load", "spindle_rpm", *COOLANT_FLAGS, *SENSORS)},
        "running_rows_with_load": int((rpm.gt(0) & load.notna()).sum()),
        "running_rows_zero_load": int((rpm.gt(0) & load.eq(0)).sum()),
        "stopped_rows_zero_load": int((rpm.eq(0) & load.eq(0)).sum()),
        "coolant_modes": dict(Counter(samples["coolant_mode"].fillna("").str.strip().replace("", "(missing)"))),
    }


def overlapping_execution_ids(executions: pd.DataFrame) -> set:
    """같은 설비·프로그램에서 시간이 겹치는 실행을 모두 표시한다."""
    overlapping = set()
    for _, group in executions.groupby(["machine", "program"], sort=False):
        latest_end, latest_id = -np.inf, None
        for row in group.sort_values("start").itertuples():
            if row.start < latest_end:
                overlapping.update((latest_id, row.id))
            if row.end > latest_end:
                latest_end, latest_id = row.end, row.id
    return overlapping


def exposure_features(window: pd.DataFrame, start: float, seconds: int) -> dict:
    """5초 단위로 샘플을 정리해 부하·회전속도·냉각 상태를 요약한다."""
    # shortcut: 5초 이내 관측값의 평균을 사용한다. 수집 주기가 크게 다른 설비에서는 빈 크기를 재검토한다.
    bins = ((window["epoch"] - start) // BIN_SECONDS).astype(int)
    data = window.groupby(bins)[["spindle_load", "spindle_rpm", *COOLANT_FLAGS]].mean()
    expected = seconds / BIN_SECONDS
    needed = int(np.ceil(expected * MIN_BIN_COVERAGE))
    running = data["spindle_rpm"].gt(0)
    run_load = data.loc[running, "spindle_load"]
    rpm_valid = data["spindle_rpm"].notna().sum()
    result = {
        "exposure_bin_coverage": float(len(data) / expected),
        "running_bin_count": int(running.sum()),
        "running_load_bin_count": int(run_load.notna().sum()),
        "running_zero_load_bins": int(run_load.eq(0).sum()),
        "spindle_rpm_mean": float(data["spindle_rpm"].mean()) if rpm_valid >= needed else None,
        "spindle_running_ratio": float(running.sum() / rpm_valid) if rpm_valid >= needed else None,
        "spindle_load_running_mean": (
            float(run_load.mean())
            if running.sum() >= needed and run_load.notna().sum() >= MIN_BIN_COVERAGE * running.sum()
            else None
        ),
    }
    for flag in COOLANT_FLAGS:
        result[f"{flag}_ratio"] = float(data[flag].mean()) if data[flag].notna().sum() >= needed else None
    return result


def temperature_change(samples: pd.DataFrame, start: float, end: float) -> dict:
    """응답 구간 시작·종료의 15초 온도 중앙값 차이를 센서별로 계산한다."""
    result = {}
    needed = int(np.ceil((end - start) / BIN_SECONDS * MIN_BIN_COVERAGE))
    for sensor in SENSORS:
        observed = samples.loc[samples[sensor].notna(), ["epoch", sensor]]
        first = observed.loc[observed["epoch"].lt(start + 15), sensor]
        last = observed.loc[observed["epoch"].ge(end - 15), sensor]
        bins = ((observed["epoch"] - start) // BIN_SECONDS).nunique()
        usable = bins >= needed and len(first) >= 2 and len(last) >= 2
        result[f"{sensor}_start"] = float(first.median()) if usable else None
        result[f"{sensor}_delta"] = float(last.median() - first.median()) if usable else None
    return result


def build_windows(samples, executions, exposure_seconds, response_seconds):
    """실행 내부의 고정 길이 구간에서 설명 변수와 이후 온도 변화를 연결한다."""
    valid = (
        executions["id"].notna() & executions["machine"].ne("") & executions["program"].ne("")
        & np.isfinite(executions["start"]) & np.isfinite(executions["end"])
        & executions["end"].gt(executions["start"])
    )
    intervals = executions.loc[valid]
    overlapping = overlapping_execution_ids(intervals)
    sample_groups = {key: group.sort_values("epoch") for key, group in
                     samples.dropna(subset=["epoch"]).groupby(["machine", "program"], sort=False)}
    stride = exposure_seconds + max(LAGS_SECONDS) + response_seconds
    rows = []
    status = Counter(invalid_interval=int((~valid).sum()))
    for execution in intervals.itertuples():
        trace = sample_groups.get((execution.machine, execution.program))
        if execution.id in overlapping:
            status["overlapping_execution"] += 1
            continue
        if not np.isfinite(execution.run_seconds) or execution.run_seconds <= 0:
            status["no_reported_run"] += 1
            continue
        if trace is None:
            status["no_matching_telemetry"] += 1
            continue
        if execution.end - execution.start < stride:
            status["too_short_for_all_lags"] += 1
            continue
        epochs = trace["epoch"].to_numpy()
        before = len(rows)
        for start in range(int(np.ceil(execution.start)), int(execution.end) - stride + 1, stride):
            mid = start + exposure_seconds
            lo, hi = np.searchsorted(epochs, [start, mid])
            drivers = exposure_features(trace.iloc[lo:hi], start, exposure_seconds)
            if drivers["exposure_bin_coverage"] < MIN_BIN_COVERAGE:
                continue
            for lag in LAGS_SECONDS:
                a, b = mid + lag, mid + lag + response_seconds
                lo, hi = np.searchsorted(epochs, [a, b])
                temps = temperature_change(trace.iloc[lo:hi], a, b)
                if all(temps[f"{sensor}_delta"] is None for sensor in SENSORS):
                    continue
                rows.append({
                    "execution_id": execution.id, "machine_id": execution.machine,
                    "program": execution.program,
                    "end_reason": execution.end_reason if pd.notna(execution.end_reason) else None,
                    "exposure_start_epoch": start, "lag_seconds": lag, **drivers, **temps,
                })
        status["with_windows" if len(rows) > before else "insufficient_sample_coverage"] += 1
    return rows, dict(status)


def driver_associations(windows: pd.DataFrame) -> list:
    """실행별 대표값으로 온도 변화와 각 변수의 순위 상관을 계산한다."""
    if windows.empty:
        return []
    result = []
    scopes = {"all": windows, "program_change": windows.loc[windows["end_reason"].eq("program_change")]}
    for scope, data in scopes.items():
        for lag, group in data.groupby("lag_seconds"):
            for sensor in SENSORS:
                delta, start = f"{sensor}_delta", f"{sensor}_start"
                for driver in DRIVERS:
                    controls = [start]
                    if driver != "spindle_rpm_mean":
                        controls.append("spindle_rpm_mean")
                    if driver in DRIVERS[2:]:
                        controls.append("spindle_load_running_mean")
                    cols = [driver, delta, *controls]
                    complete = group.dropna(subset=cols)
                    values = complete.groupby("execution_id")[cols].median()
                    row = {"scope": scope, "lag_seconds": int(lag), "sensor": sensor, "driver": driver,
                           "windows": len(complete), "executions": len(values), "controls": controls,
                           "spearman": None, "adjusted_rank_correlation": None}
                    result.append(row)
                    if len(values) < MIN_CONTROLLED_EXECUTIONS or (values[[driver, delta]].nunique() < 2).any():
                        continue
                    ranks = values.rank().to_numpy()
                    row["spearman"] = float(np.corrcoef(ranks[:, :2].T)[0, 1])
                    covariates = np.column_stack((np.ones(len(ranks)), ranks[:, 2:]))
                    residual = ranks[:, :2] - covariates @ np.linalg.lstsq(covariates, ranks[:, :2], rcond=None)[0]
                    if (residual.std(axis=0) > 1e-9).all():
                        row["adjusted_rank_correlation"] = float(np.corrcoef(residual.T)[0, 1])
    return result


def main() -> None:
    """분석 구간을 지정하고 집계·구간별 결과를 새 파일에 저장한다."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--work-order", default="26M3210D_F03")
    parser.add_argument("--exposure-minutes", type=int, default=5)
    parser.add_argument("--response-minutes", type=int, default=5)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    job = args.work_order.strip().upper()
    if not job or any(c in job for c in ("/", "\\", ":", ".")):
        parser.error("작업번호를 확인하세요.")
    output = args.output or OUTPUT.with_name(f"spindle_temperature_drivers_{job}.json")
    if min(args.exposure_minutes, args.response_minutes) < 1:
        parser.error("구간 길이는 1분 이상이어야 합니다.")
    if output.suffix.lower() != ".json" or output.exists():
        parser.error(f"사용 가능한 새 JSON 경로를 지정하세요. {output}")

    samples, executions, sources = load_logs(job)
    windows, status = build_windows(samples, executions, args.exposure_minutes * 60, args.response_minutes * 60)
    report = {
        "work_order": job, "sources": sources,
        "settings": {"exposure_minutes": args.exposure_minutes, "response_minutes": args.response_minutes,
                     "lag_seconds": LAGS_SECONDS, "bin_seconds": BIN_SECONDS, "min_bin_coverage": MIN_BIN_COVERAGE,
                     "temperature_endpoint_seconds": 15, "min_executions_for_correlation": MIN_CONTROLLED_EXECUTIONS},
        "telemetry": sample_diagnostics(samples), "execution_status_counts": status,
        "associations": driver_associations(pd.DataFrame(windows)), "windows": windows,
    }
    payload = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)
    with output.open("x", encoding="utf-8") as file:
        file.write(payload + "\n")
    print(f"windows={len(windows)} output={output}")


if __name__ == "__main__":
    main()
