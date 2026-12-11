# 실행 명령 (CMD)
# v06의 확정 리뷰를 타깃 CSV로 변환
# python -B "D:\toolpath\code\03_build\build_reviewed_program_targets.py"

"""Convert reviewed NC program targets to the existing Model 1 input format."""

import argparse
from pathlib import Path

from build_automatic_target_review import (
    REVIEW_PREFIX,
    TARGET_PREFIX as OUTPUT_PREFIX,
    read_selected_targets,
    write_targets,
)
from common.paths import TARGET_TESTS_ROOT


DEFAULT_REVIEW_DIR = TARGET_TESTS_ROOT / "v06" / "review"


def main() -> None:
    """Convert each work order's review CSV into a separate training target CSV."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, help=f"Defaults to {DEFAULT_REVIEW_DIR}.")
    parser.add_argument("--output-dir", type=Path, help="Defaults to v06/targets, or the explicitly supplied source directory.")
    args = parser.parse_args()

    source_dir = args.source_dir or DEFAULT_REVIEW_DIR
    sources = sorted(source_dir.glob(f"{REVIEW_PREFIX}*.csv"))
    if not sources:
        parser.exit(1, f"{source_dir}: {REVIEW_PREFIX}*.csv 파일을 찾지 못했습니다.\n")
    output_dir = args.output_dir or args.source_dir or DEFAULT_REVIEW_DIR.parent / "targets"

    try:
        batches = {}
        for source in sources:
            work_order = source.stem.removeprefix(REVIEW_PREFIX)
            if not work_order:
                raise ValueError(f"{source.name}: 파일명에 작업번호가 없습니다.")
            batches[work_order] = read_selected_targets(source, work_order)

        output_dir.mkdir(parents=True, exist_ok=True)
        for work_order, targets in batches.items():
            output = output_dir / f"{OUTPUT_PREFIX}{work_order}.csv"
            write_targets(output, targets)
            print(f"{work_order}: {len(targets)} rows -> {output}")
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
