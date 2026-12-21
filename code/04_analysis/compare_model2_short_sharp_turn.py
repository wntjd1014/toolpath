r"""짧은 이동 직후 급방향 전환이 있는 구간의 예상 이송시간 비율을 비교한다.

python -B "D:\toolpath\code\04_analysis\compare_model2_short_sharp_turn.py"
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from compare_model2_longest_feed_run import ANALYSIS_BASE_ROOT, BREAK_EVENTS, STOP_CODES, compare
from common.model2_training import read_csv

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "03_build"))
from build_nc_engineered_features import DIRECTION_CHANGE_COSINE, SHORT_MOVE_THRESHOLD


FEATURE = "short_sharp_turn_feed_time_ratio"
OUTPUT = Path("C:/Users/admin/Downloads/model2_short_sharp_turn_comparison.json")
FIELDS = ["line_no", "delta_x", "delta_y", "delta_z", "move_distance",
          "move_distance_status", "feed_rate_effective", "coordinate_frame", "coordinate_frame_id"]


def short_sharp_turn_ratio(blocks: Path) -> dict:
    """같은 좌표계의 연속 이송 쌍에서 급회전 직전 짧은 블록의 시간 비율을 구한다."""
    events = blocks.with_name(blocks.name.removesuffix("_blocks.csv") + "_events.csv")
    breaks = np.array(sorted({
        int(row["line_no"]) for row in read_csv(events)
        if row["event_type"] in BREAK_EVENTS
        or (row["m_code"] and float(row["m_code"]) in STOP_CODES)
    }), dtype=int)
    total = comparable = short_turn = 0.0
    pairs = matches = 0
    previous = None
    for chunk in pd.read_csv(blocks, usecols=FIELDS, encoding="utf-8-sig", dtype=str, chunksize=150_000):
        if chunk.empty:
            continue
        lines = chunk["line_no"].to_numpy(int)
        if (previous is not None and lines[0] <= previous[0]) or np.any(np.diff(lines) <= 0):
            raise ValueError(f"Expected ascending NC line numbers: {blocks}")
        distance, feed = (pd.to_numeric(chunk[col], errors="coerce").to_numpy(float)
                          for col in ("move_distance", "feed_rate_effective"))
        timed = (chunk["move_distance_status"].ne("rotary_only").to_numpy()
                 & np.isfinite(distance) & (distance > 0) & np.isfinite(feed) & (feed > 0))
        minutes = np.zeros(len(chunk))
        minutes[timed] = distance[timed] / feed[timed]
        total += float(minutes.sum())
        delta = chunk[["delta_x", "delta_y", "delta_z"]].apply(pd.to_numeric, errors="coerce").to_numpy(float)
        lengths = np.linalg.norm(delta, axis=1)
        directions = np.full_like(delta, np.nan)
        known = np.isfinite(lengths) & (lengths > 0)
        np.divide(delta, lengths[:, None], out=directions, where=known[:, None])
        frame = chunk[["coordinate_frame", "coordinate_frame_id"]].fillna("").to_numpy(str)
        # 호출이나 정지가 있는 블록은 전후 블록과 연결하지 않는다.
        event_group = np.searchsorted(breaks, lines, "left") + np.searchsorted(breaks, lines, "right")
        if previous is not None:
            _, prev_distance, prev_minutes, prev_direction, prev_frame, prev_group = previous
            distance = np.r_[prev_distance, distance]
            minutes = np.r_[prev_minutes, minutes]
            directions = np.vstack((prev_direction, directions))
            frame = np.vstack((prev_frame, frame))
            event_group = np.r_[prev_group, event_group]
        same_frame = np.all(frame[:-1] == frame[1:], axis=1)
        known_frame = (frame[:-1, 0] != "") & (frame[:-1, 0] != "unknown") & (frame[:-1, 1] != "")
        cosine = np.einsum("ij,ij->i", directions[:-1], directions[1:])
        valid = ((minutes[:-1] > 0) & (minutes[1:] > 0) & same_frame & known_frame
                 & (event_group[:-1] == event_group[1:]) & np.isfinite(cosine))
        marked = valid & (distance[:-1] <= SHORT_MOVE_THRESHOLD) & (cosine < DIRECTION_CHANGE_COSINE)
        comparable += float(minutes[:-1][valid].sum())
        short_turn += float(minutes[:-1][marked].sum())
        pairs += int(valid.sum())
        matches += int(marked.sum())
        previous = (lines[-1], distance[-1], minutes[-1], directions[-1], frame[-1], event_group[-1])

    ratio = short_turn / comparable if comparable else None
    if ratio is not None and (not 0 <= ratio <= 1 or comparable > total + 1e-8 * max(total, 1)):
        raise ValueError(f"Invalid short/sharp-turn feed time totals: {blocks}")
    # shortcut: 정적 블록 순서를 사용하며 서브프로그램 호출·반복 경로는 펼치지 않는다.
    return {FEATURE: ratio, "feed_minutes": total, "comparable_feed_minutes": comparable,
            "short_sharp_turn_feed_minutes": short_turn, "comparable_pairs": pairs, "matching_pairs": matches}


def main() -> None:
    """전체 프로그램의 작업번호 분할로 모델을 비교하고 결과 파일을 저장한다."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--analysis-root", type=Path, default=ANALYSIS_BASE_ROOT)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    if args.output.exists() or args.output.suffix.lower() != ".json":
        parser.error(f"새 JSON 출력 경로를 지정하세요. {args.output}")
    report = compare(
        args.analysis_root.resolve(), compute_feature=short_sharp_turn_ratio, feature=FEATURE,
        variant="with_short_sharp_turn", keep_missing=True,
    )
    report["settings"].update(
        short_move_max_mm=SHORT_MOVE_THRESHOLD,
        turn_angle_strictly_above_degrees=round(math.degrees(math.acos(DIRECTION_CHANGE_COSINE)), 8),
    )
    with args.output.open("x", encoding="utf-8") as file:
        file.write(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    print(f"output={args.output}")


if __name__ == "__main__":
    main()
