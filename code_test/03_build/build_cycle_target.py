# 실행 명령 (CMD)
# python -B "D:\toolpath\code\03_build\build_cycle_target.py" --dataset 26M3210D_F03 --target-rule first

r"""Build one representative run-time target per NC program.

Run:
    python "D:\toolpath\code\03_build\build_cycle_target.py" --dataset 26M2270D_F03
    python "D:\toolpath\code\03_build\build_cycle_target.py" --dataset 26M2270D_F03 --target-rule adaptive
"""

from __future__ import annotations

import argparse
import csv
import re
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean, median


CODE_ROOT = Path(__file__).resolve().parents[1]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from common.paths import WORK_ROOT, get_dataset_paths  # noqa: E402
from common.nc_body import body_span_ratio  # noqa: E402
from common.program_ids import index_nc_files, normalize_program_id  # noqa: E402


MIN_LINE_COVERAGE = 0.95
PROGRAM_LABEL_BYTES_RE = re.compile(rb"(?m)^[ \t]*(\d+)[ \t]+([^\r\n]*)")


def number(value: str | None) -> float:
    """Convert a CSV value to a zero-safe float."""
    try:
        return float(value or 0)
    except (TypeError, ValueError):
        return 0.0


def read_cycles(path: Path) -> list[dict[str, str]]:
    """Read cycle-detail rows and validate required columns."""
    if not path.is_file():
        raise FileNotFoundError(
            f"회차 상세 파일이 없습니다: {path}\n"
            'detect_program_cycles.py를 먼저 실행하세요.'
        )
    with path.open("r", encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        required = {
            "work_order",
            "program_id",
            "program_file",
            "process_folder",
            "cycle_no",
            "run_seconds",
            "start_line",
            "last_line",
            "max_line",
            "mapping_method",
            "body_start_label",
            "body_start_method",
        }
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"회차 상세 CSV에 필요한 열이 없습니다: {sorted(missing)}")
        return list(reader)


def read_nc_last_line(path: Path | None) -> int | None:
    """Return the final command label from a matched original NC file."""
    if path is None:
        return None

    last_line = None
    for match in PROGRAM_LABEL_BYTES_RE.finditer(path.read_bytes()):
        body = match.group(2).strip()
        if body and not re.match(rb"END(?:\s|$)", body, re.IGNORECASE):
            last_line = int(match.group(1))
    return last_line


def evaluate_cycles(
    rows: list[dict[str, str]], nc_root: Path, target_rule: str = "first"
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    """Build targets from the first valid cycle or adaptive mean/median aggregation."""
    grouped: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        program_id = str(row.get("program_id") or "").strip()
        if program_id:
            grouped[program_id.casefold()].append(row)

    target_rows: list[dict[str, object]] = []
    audit_rows: list[dict[str, object]] = []
    nc_files = None
    for program_key in sorted(grouped):
        cycles = grouped[program_key]
        nc_last_line = int(number(cycles[0].get("nc_last_line")))
        if not nc_last_line:
            if nc_files is None:
                nc_files = index_nc_files(nc_root)
            nc_last_line = read_nc_last_line(nc_files.get(normalize_program_id(cycles[0]["program_id"])))
        evaluated = []
        for row in cycles:
            run_seconds = number(row.get("run_seconds"))
            start_line = number(row.get("start_line"))
            last_line = number(row.get("last_line"))
            max_line = number(row.get("max_line"))
            line_coverage = last_line / nc_last_line if nc_last_line else 0.0
            start_position = start_line / nc_last_line if nc_last_line else 0.0
            observed_span = (last_line - start_line) / nc_last_line if nc_last_line else 0.0
            body_start_text = str(row.get("body_start_label") or "").strip()
            body_start = float(body_start_text) if body_start_text else None
            body_coverage = body_span_ratio(start_line, last_line, nc_last_line, body_start)
            coverage_basis = "body" if body_coverage is not None else "full_program_fallback"
            invalid_reasons = []
            if not str(row.get("process_folder") or "").strip():
                invalid_reasons.append("unmapped_process")
            if run_seconds <= 0:
                invalid_reasons.append("non_positive_run")
            if nc_last_line is None:
                invalid_reasons.append("nc_file_not_found")
            if row.get("review_reason") == "resume_uncertain":
                invalid_reasons.append("resume_uncertain")
            # 본체 기준은 기존 전체 구간 조건을 대체하며, 미확정 파일만 기존 기준을 쓴다.
            if body_coverage is not None:
                if body_coverage < MIN_LINE_COVERAGE:
                    invalid_reasons.append("insufficient_body_observed_line_span")
            else:
                if body_start is not None:
                    invalid_reasons.append("invalid_body_start_label")
                if line_coverage < MIN_LINE_COVERAGE:
                    invalid_reasons.append("insufficient_line_coverage")
                if observed_span < MIN_LINE_COVERAGE:
                    invalid_reasons.append("insufficient_observed_line_span")
            evaluated.append(
                {
                    **row,
                    "telemetry_last_line": int(last_line),
                    "telemetry_max_line": int(max_line),
                    "nc_last_line": nc_last_line or "",
                    "line_coverage_ratio": round(line_coverage, 4),
                    "start_line_position_percent": round(start_position * 100, 4) if nc_last_line else "",
                    "observed_line_span_percent": round(observed_span * 100, 4) if nc_last_line else "",
                    "body_observed_line_span_percent": round(body_coverage * 100, 4) if body_coverage is not None else "",
                    "coverage_basis": coverage_basis,
                    "valid_cycle": not invalid_reasons,
                    "invalid_reason": ";".join(invalid_reasons),
                    "used_in_target": False,
                }
            )

        valid_cycles = [row for row in evaluated if row["valid_cycle"]]
        if not valid_cycles:
            audit_rows.extend(evaluated)
            continue

        valid_cycles.sort(key=lambda row: (number(row.get("cycle_no")), number(row.get("start_epoch"))))
        run_seconds_values = [number(row.get("run_seconds")) for row in valid_cycles]
        if target_rule == "first":
            representative = valid_cycles[0]
            target_method = "first_valid"
            target_seconds = number(representative.get("run_seconds"))
            contributing_cycles = [representative]
        else:
            representative = valid_cycles[0]
            target_method = "median" if len(valid_cycles) >= 4 else "mean"
            target_seconds = (
                median(run_seconds_values)
                if target_method == "median"
                else mean(run_seconds_values)
            )
            contributing_cycles = valid_cycles
        for row in valid_cycles:
            row["used_in_target"] = any(row is contributor for contributor in contributing_cycles)
            row["target_method"] = target_method
            row["valid_cycle_count"] = len(valid_cycles)
        target_rows.append(
            {
                "work_order": representative["work_order"],
                "program_id": representative["program_id"],
                "program_file": representative["program_file"],
                "process_folder": representative["process_folder"],
                "valid_cycle_count": len(valid_cycles),
                "target_method": target_method,
                "run_minutes_total": round(target_seconds / 60, 4),
            }
        )
        audit_rows.extend(evaluated)

    if not target_rows:
        raise ValueError("선정된 유효 회차가 없습니다")
    if len({str(row["program_id"]).casefold() for row in target_rows}) != len(target_rows):
        raise ValueError("Target에 중복 program_id가 있습니다")
    return target_rows, audit_rows


def write_csv(path: Path, rows: list[dict[str, object]], fields: list[str]) -> None:
    """Write rows as a UTF-8-SIG CSV file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def build_work_order(work_order: str, target_rule: str = "first") -> tuple[int, int, int]:
    """Create one work order's representative-cycle Target and audit file."""
    paths = get_dataset_paths(work_order)
    input_path = paths.analysis_root / "validation" / "program_cycle_details.csv"
    target_output = paths.preprocessing_root / "program_cycle_target.csv"
    audit_output = paths.preprocessing_root / "program_cycle_target_audit.csv"
    cycles = read_cycles(input_path)
    target_rows, audit_rows = evaluate_cycles(cycles, paths.nc_root, target_rule)
    target_fields = [
        "work_order",
        "program_id",
        "program_file",
        "process_folder",
        "valid_cycle_count",
        "target_method",
        "run_minutes_total",
    ]
    audit_fields = list(cycles[0])
    for field in (
        "telemetry_last_line",
        "telemetry_max_line",
        "nc_last_line",
        "line_coverage_ratio",
        "start_line_position_percent",
        "observed_line_span_percent",
        "body_observed_line_span_percent",
        "coverage_basis",
        "valid_cycle",
        "invalid_reason",
        "used_in_target",
        "target_method",
        "valid_cycle_count",
    ):
        if field not in audit_fields:
            audit_fields.append(field)
    write_csv(target_output, target_rows, target_fields)
    write_csv(audit_output, audit_rows, audit_fields)
    invalid_count = sum(not row["valid_cycle"] for row in audit_rows)
    print(
        f"[{work_order}] cycles={len(cycles)}, targets={len(target_rows)}, "
        f"invalid_cycles={invalid_count}"
    )
    return len(cycles), len(target_rows), invalid_count


def main() -> None:
    """Build representative-cycle Targets for one work order or every detected work order."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", help="작업번호. 생략하면 회차 상세가 있는 전체 작업번호")
    parser.add_argument(
        "--target-rule",
        choices=("first", "adaptive"),
        default="first",
        help="first: 첫 유효 회차, adaptive: 4회 이상 중앙값·3회 이하 평균",
    )
    args = parser.parse_args()
    if args.dataset:
        build_work_order(args.dataset, args.target_rule)
        return

    processed = 0
    for data_root in sorted((WORK_ROOT / "data").iterdir()):
        if not data_root.is_dir():
            continue
        paths = get_dataset_paths(data_root.name)
        details_path = paths.analysis_root / "validation" / "program_cycle_details.csv"
        if not details_path.is_file():
            continue
        build_work_order(data_root.name, args.target_rule)
        processed += 1
    if not processed:
        raise FileNotFoundError("program_cycle_details.csv가 있는 작업번호가 없습니다")
    print(f"processed_work_orders={processed}")


if __name__ == "__main__":
    main()
