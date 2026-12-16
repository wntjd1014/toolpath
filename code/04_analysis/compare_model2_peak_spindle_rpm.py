r"""예상 이송시간 기준 최대 5분 평균 주축 회전속도의 예측 효과를 비교한다.

python -B "D:\toolpath\code\04_analysis\compare_model2_peak_spindle_rpm.py"
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from compare_model2_longest_feed_run import ANALYSIS_BASE_ROOT, compare
from analyze_spindle_heat import START_CODES, STOP_CODES
from common.model2_training import read_csv


FEATURE = "peak_5min_time_weighted_spindle_rpm"
WINDOW_MINUTES = 5.0
OUTPUT = Path("C:/Users/admin/Downloads/model2_peak_spindle_rpm_comparison.json")


def peak_window_rpm(minutes: np.ndarray, rpm: np.ndarray) -> float | None:
    """블록 경계 전후의 모든 후보에서 완전한 5분 구간의 최대 평균을 구한다."""
    ends = np.r_[0.0, np.cumsum(minutes)]
    last_start = ends[-1] - WINDOW_MINUTES
    if last_start < 0:
        return None

    revolutions = np.r_[0.0, np.cumsum(minutes * np.nan_to_num(rpm, nan=0.0))]
    # 미확인 회전 구간을 포함하는 창은 제외한다.
    unknown = np.isnan(rpm)
    starts = np.sort(np.r_[
        ends[ends <= last_start],
        ends[ends >= WINDOW_MINUTES] - WINDOW_MINUTES,
    ])
    stops = starts + WINDOW_MINUTES
    if np.any(unknown):
        unknown_starts = ends[:-1][unknown]
        unknown_ends = ends[1:][unknown]
        usable = (
            np.searchsorted(unknown_starts, stops - 1e-9, side="left")
            == np.searchsorted(unknown_ends, starts + 1e-9, side="right")
        )
        starts, stops = starts[usable], stops[usable]
    if not len(starts):
        return None
    averages = (np.interp(stops, ends, revolutions) - np.interp(starts, ends, revolutions)) / WINDOW_MINUTES
    peak = float(averages.max())
    if not 0.0 <= peak <= float(np.nanmax(rpm)) + 1e-6:
        raise ValueError("5분 평균 회전속도가 블록 회전속도 범위를 벗어났습니다.")
    return peak


def compute_peak_spindle_rpm(blocks: Path) -> dict:
    """블록별 예상 이송시간과 주축 상태로 프로그램의 최대 5분 평균을 계산한다."""
    events = blocks.with_name(blocks.name.removesuffix("_blocks.csv") + "_events.csv")
    transitions = []
    for row in read_csv(events):
        code = float(row["m_code"]) if row["m_code"] else None
        if code in START_CODES | STOP_CODES:
            transitions.append((int(row["line_no"]), int(code in START_CODES)))
    transitions.sort(key=lambda item: item[0])
    switch_lines = np.array([line for line, _ in transitions], dtype=int)
    states = np.array([-1, *(state for _, state in transitions)])
    fields = ["line_no", "move_distance", "move_distance_status",
              "feed_rate_effective", "spindle_speed_effective"]
    durations, speeds = [], []
    for chunk in pd.read_csv(blocks, usecols=fields, encoding="utf-8-sig",
                             dtype=str, chunksize=150_000):
        distance, feed, rpm = (
            pd.to_numeric(chunk[col], errors="coerce").to_numpy(float)
            for col in ("move_distance", "feed_rate_effective", "spindle_speed_effective")
        )
        timed = (chunk["move_distance_status"].ne("rotary_only").to_numpy()
                 & np.isfinite(distance) & (distance > 0) & np.isfinite(feed) & (feed > 0))
        if not timed.any():
            continue
        lines = chunk.loc[timed, "line_no"].to_numpy(int)
        state = states[np.searchsorted(switch_lines, lines, side="right")]
        rpm = rpm[timed]
        known = (state == 1) & np.isfinite(rpm) & (rpm > 0)
        durations.append(distance[timed] / feed[timed])
        speeds.append(np.where(state == 0, 0.0, np.where(known, rpm, np.nan)))

    minutes = np.concatenate(durations) if durations else np.empty(0)
    rpm = np.concatenate(speeds) if speeds else np.empty(0)
    # shortcut: 급속 이동·회전축 단독 이동·대기 등은 예상 이송 시간축에 포함되지 않는다.
    return {
        FEATURE: peak_window_rpm(minutes, rpm),
        "feed_minutes": float(minutes.sum()),
        "unknown_spindle_feed_minutes": float(minutes[np.isnan(rpm)].sum()),
        "timed_blocks": len(minutes),
    }


def main() -> None:
    """같은 작업번호 분할로 두 모델을 비교하고 결과를 새 파일에 저장한다."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--analysis-root", type=Path, default=ANALYSIS_BASE_ROOT)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    if args.output.exists() or args.output.suffix.lower() != ".json":
        parser.error(f"새 JSON 출력 경로를 지정하세요. {args.output}")
    result = compare(
        args.analysis_root.resolve(), compute_feature=compute_peak_spindle_rpm,
        feature=FEATURE, variant="with_peak_spindle_rpm",
    )
    result["settings"]["spindle_window_minutes"] = WINDOW_MINUTES
    payload = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)
    with args.output.open("x", encoding="utf-8") as file:
        file.write(payload + "\n")
    print(f"output={args.output}")


if __name__ == "__main__":
    main()
