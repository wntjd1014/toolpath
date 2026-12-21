r"""가공 사이클의 예상 절삭 이송시간을 추가한 Model 2를 비교한다.

python -B "D:\toolpath\code\04_analysis\compare_model2_cycle_time.py"
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from compare_model2_longest_feed_run import ANALYSIS_BASE_ROOT, compare
from common.model2_training import read_csv


FEATURE = "estimated_cycle_feed_minutes"
SUPPORTED_CYCLES = {"203", "207"}
OUTPUT = Path("C:/Users/admin/Downloads/model2_cycle_time_comparison.json")


def cycle_feed_minutes(blocks: Path) -> dict:
    """사이클 호출별 깊이의 절댓값을 설정 이송속도로 나누어 합산한다."""
    events = blocks.with_name(blocks.name.removesuffix("_blocks.csv") + "_events.csv")
    calls: dict[int, tuple[str, str, str]] = {}
    # 이동 블록에 붙은 M99도 이벤트에 있으므로 이벤트만 읽고 원본 줄별로 한 번 센다.
    for row in read_csv(events):
        if row["cycle_call"] != "1":
            continue
        line = int(row["line_no"])
        parameters = (row["cycle_call_no"], row["cycle_depth"], row["cycle_feed_rate"])
        if calls.setdefault(line, parameters) != parameters:
            raise ValueError(f"Conflicting cycle calls in {events} at line {line}")

    times = []
    unsupported = 0
    missing_parameters = 0
    for cycle, depth_text, feed_text in calls.values():
        if cycle not in SUPPORTED_CYCLES:
            unsupported += 1
            continue
        try:
            depth, feed = float(depth_text), float(feed_text)
        except ValueError:
            missing_parameters += 1
            continue
        if not (math.isfinite(depth) and math.isfinite(feed) and feed > 0):
            missing_parameters += 1
            continue
        times.append(abs(depth) / feed)

    # shortcut: 진입 방향 절삭 이송시간만 근사한다. 복귀·대기·반복 진입 시간은 사이클별 동작을 모델링할 때 추가한다.
    return {
        FEATURE: math.fsum(times) if times or not calls else None,
        "cycle_calls": len(calls),
        "timed_cycle_calls": len(times),
        "unsupported_cycle_calls": unsupported,
        "cycle_calls_missing_parameters": missing_parameters,
    }


def main() -> None:
    """기존 작업번호 분할에서 특성 한 열의 추가 효과를 평가하고 저장한다."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--analysis-root", type=Path, default=ANALYSIS_BASE_ROOT)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    if args.output.exists() or args.output.suffix.lower() != ".json":
        parser.error(f"새 JSON 출력 경로를 지정하세요. {args.output}")

    report = compare(
        args.analysis_root.resolve(), compute_feature=cycle_feed_minutes, feature=FEATURE,
        variant="with_cycle_feed_minutes", keep_missing=True,
    )
    report["settings"].update(
        supported_cycle_numbers=sorted(SUPPORTED_CYCLES),
        cycle_time_formula="sum(abs(cycle_depth) / cycle_feed_rate) over calculable calls",
    )
    payload = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)
    with args.output.open("x", encoding="utf-8") as file:
        file.write(payload + "\n")
    print(f"output={args.output}")


if __name__ == "__main__":
    main()
