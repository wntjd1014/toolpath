r"""회전축 단독 이동의 누적 명령 회전각을 추가한 Model 2를 비교한다.

python -B "D:\toolpath\code\04_analysis\compare_model2_rotary_only_angle.py"
"""

from __future__ import annotations

import argparse
import json
import re
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd

from compare_model2_longest_feed_run import ANALYSIS_BASE_ROOT, compare
from common.model2_training import read_csv


FEATURE = "rotary_only_commanded_angle_sum_deg"
PROXY_FEATURE = "rotary_only_nominal_command_delta_sum_deg"
OUTPUT = Path("C:/Users/admin/Downloads/model2_rotary_only_angle_comparison.json")
AXES = ("a", "c")
FIELDS = ["line_no", "move_distance_status", *AXES, "a_commanded", "c_commanded"]
RESET_EVENTS = {"PROGRAM_CALL", "CALL_LABEL"}


def invalidates_rotary_position(event: dict[str, str]) -> bool:
    """회전축의 다음 시작 좌표를 확정할 수 없게 하는 이벤트를 판별한다."""
    if event["event_type"] in RESET_EVENTS:
        return True
    if event["event_type"] != "PLANE":
        return False
    command = event["raw_text"].split(";", 1)[0]
    # PLANE ... STAY는 좌표계만 바꾸므로 A/C축의 마지막 명령 좌표를 유지한다.
    return re.search(r"\bSTAY\b", command, re.IGNORECASE) is None


def rotary_only_angle(blocks: Path, *, commanded_proxy: bool = False) -> dict:
    """직선축 명령이 없는 블록에서 A·C축별 절대 좌표 변화량을 합산한다."""
    events = blocks.with_name(blocks.name.removesuffix("_blocks.csv") + "_events.csv")
    reset_lines = sorted({int(row["line_no"]) for row in read_csv(events)
                          if invalidates_rotary_position(row)})
    totals = dict.fromkeys(AXES, 0.0)
    requested = dict.fromkeys(AXES, 0)
    resolved = dict.fromkeys(AXES, 0)
    previous = {axis: (float("nan"), -1) for axis in AXES}
    previous_line = -1
    rotary_blocks = 0
    missing_target = missing_start = reset_between = 0
    for chunk in pd.read_csv(blocks, usecols=FIELDS, encoding="utf-8-sig", dtype=str,
                             chunksize=150_000):
        if chunk.empty:
            continue
        lines = chunk["line_no"].to_numpy(dtype=int)
        if lines[0] <= previous_line or np.any(np.diff(lines) <= 0):
            raise ValueError(f"Expected ascending NC line numbers: {blocks}")
        previous_line = lines[-1]
        rotary = chunk["move_distance_status"].eq("rotary_only").to_numpy()
        rotary_blocks += int(rotary.sum())
        states = np.searchsorted(reset_lines, lines, side="right")
        for axis in AXES:
            commanded = chunk[f"{axis}_commanded"].eq("1").to_numpy()
            indices = np.flatnonzero(commanded)
            if not indices.size:
                continue
            # 복합 이동의 회전축 좌표도 다음 단독 이동의 시작점이 될 수 있다.
            coords = pd.to_numeric(chunk[axis], errors="coerce").to_numpy(float)[indices]
            groups = states[indices]
            previous_coord, previous_group = previous[axis]
            start = np.r_[previous_coord, coords[:-1]]
            same_group = groups == np.r_[previous_group, groups[:-1]]
            target = rotary[indices]
            known_pair = target & np.isfinite(start) & np.isfinite(coords)
            missing_target += int(np.count_nonzero(target & ~np.isfinite(coords)))
            missing_start += int(np.count_nonzero(target & np.isfinite(coords) & ~np.isfinite(start)))
            reset_between += int(np.count_nonzero(known_pair & ~same_group))
            # The proxy estimates the difference between commands across a position reset.
            valid = known_pair if commanded_proxy else known_pair & same_group
            requested[axis] += int(target.sum())
            resolved[axis] += int(valid.sum())
            totals[axis] += float(np.abs(coords[valid] - start[valid]).sum())
            previous[axis] = (coords[-1], groups[-1])

    commands = sum(requested.values())
    known = sum(resolved.values())
    # shortcut: 명령 좌표 차이를 사용한다. 설비별 최단 경로·360도 경계·동시축 이동시간은 별도 검증 대상이다.
    return {
        (PROXY_FEATURE if commanded_proxy else FEATURE): sum(totals.values()) if known or not commands else None,
        "rotary_only_blocks": rotary_blocks,
        "rotary_only_axis_commands": commands,
        "resolved_axis_commands": known,
        "unresolved_axis_commands": commands - known,
        "rotary_position_reset_events": len(reset_lines),
        "commands_missing_target_coordinate": missing_target,
        "commands_missing_previous_coordinate": missing_start,
        "commands_with_position_reset_between": reset_between,
        "axis_command_coverage": known / commands if commands else None,
        "a_known_angle_sum_deg": totals["a"],
        "c_known_angle_sum_deg": totals["c"],
    }


def main() -> None:
    """전체 학습 프로그램과 기존 작업번호 분할을 유지하고 비교 결과를 저장한다."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--analysis-root", type=Path, default=ANALYSIS_BASE_ROOT)
    parser.add_argument("--commanded-proxy", action="store_true",
                        help="위치 초기화 전후의 명령 좌표 차이도 포함하며 실제 회전각은 근사하지 않습니다.")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    output = args.output or (OUTPUT.with_name("model2_rotary_only_angle_proxy_comparison.json")
                             if args.commanded_proxy else OUTPUT)
    if output.exists() or output.suffix.lower() != ".json":
        parser.error(f"새 JSON 출력 경로를 지정하세요. {output}")
    feature = PROXY_FEATURE if args.commanded_proxy else FEATURE
    report = compare(
        args.analysis_root.resolve(),
        compute_feature=partial(rotary_only_angle, commanded_proxy=args.commanded_proxy),
        feature=feature, variant="with_rotary_only_angle_proxy" if args.commanded_proxy else "with_rotary_only_angle",
        keep_missing=True, report_all_missing=True,
    )
    report["settings"]["rotary_angle_formula"] = (
        "sum(abs(current - previous) for resolved A/C commands in rotary_only blocks)"
    )
    report["settings"]["rotary_angle_allows_position_resets"] = args.commanded_proxy
    with output.open("x", encoding="utf-8") as file:
        file.write(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    print(f"status={report.get('status', 'compared')} output={output}")


if __name__ == "__main__":
    main()
