r"""고속 주축 이송시간 비율을 추가한 Model 2를 작업번호 단위로 비교한다.

python -B "D:\toolpath\code\04_analysis\compare_model2_high_spindle_ratio.py" --high-rpm 10000
"""

from __future__ import annotations

import argparse
from functools import partial
import json
import math
from pathlib import Path

from compare_model2_longest_feed_run import ANALYSIS_BASE_ROOT, compare
from analyze_spindle_heat import estimate_spindle_revolutions


FEATURE = "high_spindle_feed_time_ratio"
OUTPUT = Path("C:/Users/admin/Downloads/model2_high_spindle_ratio_comparison.json")


def high_spindle_ratio(blocks: Path, *, high_rpm: float) -> dict:
    """주축 회전속도가 확인된 가동 이송시간 중 고속 시간의 비율을 계산한다."""
    stats = estimate_spindle_revolutions(blocks, high_rpm=high_rpm)
    high_minutes = stats["high_spindle_feed_minutes"]
    known_minutes = stats["spindle_feed_minutes_with_rpm"]
    ratio = high_minutes / known_minutes if known_minutes > 0 else None
    if ratio is not None and not 0.0 <= ratio <= 1.0:
        raise ValueError(f"Invalid spindle time ratio for {blocks}: {ratio}")
    return {
        FEATURE: ratio,
        "feed_minutes": stats["program_feed_time_minutes"],
        "high_spindle_feed_minutes": high_minutes,
        "spindle_feed_minutes_with_rpm": known_minutes,
        "spindle_feed_minutes_unknown": stats["spindle_feed_minutes_unknown"],
        "spindle_feed_minutes_stopped": stats["spindle_feed_minutes_stopped"],
        "spindle_feed_time_coverage": stats["spindle_feed_time_coverage"],
    }


def main() -> None:
    """지정한 고속 기준으로 두 모델을 비교하고 결과를 새 JSON 파일에 저장한다."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--high-rpm", required=True, type=float, help="고속으로 분류할 최소 주축 회전속도(회전/분)")
    parser.add_argument("--analysis-root", type=Path, default=ANALYSIS_BASE_ROOT)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    if not math.isfinite(args.high_rpm) or args.high_rpm <= 0:
        parser.error("--high-rpm은 유한한 양수여야 합니다.")
    if args.output.exists() or args.output.suffix.lower() != ".json":
        parser.error(f"새 JSON 출력 경로를 지정하세요. {args.output}")
    result = compare(
        args.analysis_root.resolve(),
        compute_feature=partial(high_spindle_ratio, high_rpm=args.high_rpm),
        feature=FEATURE,
        variant="with_high_spindle_ratio",
    )
    result["settings"]["high_spindle_min_rpm"] = args.high_rpm
    payload = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)
    with args.output.open("x", encoding="utf-8") as file:
        file.write(payload + "\n")
    print(f"output={args.output}")


if __name__ == "__main__":
    main()
