"""Bell이 정지 경계로 분류하는 NC 이벤트를 다섯 작업번호에서 집계한다.

실행: python3 -B /home/aivill/toolpath/code/06_bell/audit_bell_stop_events.py
입력: analysis/<작업번호>/nc data 아래의 *_nc_events.csv
출력: bell/test/bell_stop_event_audit/<작업번호>/ 및 상위 통합 요약
건수는 Bell read_events()가 break로 등록하는 이벤트 행 기준이다.
같은 NC 파일 행의 중복 이벤트는 정지 이벤트 행 수와 고유 NC 행 수로 구분한다.
실제 정지 횟수나 유효 이동 구간에 반영된 정지 경계 수는 계산하지 않는다.
"""

import argparse
from collections import Counter
import csv
from pathlib import Path
from tempfile import TemporaryDirectory

import estimate_bell_time as bell
from compare_bell_continuous_no_time_gate import WORK_ORDERS


ROOT = Path(__file__).resolve().parents[2]
STOP_M_CODES = (0, 1, 2, 5, 6, 17, 30)
EVENT_TYPES = (*sorted(bell.STOP_EVENTS), *(f"M{code:02d}" for code in STOP_M_CODES))
PROGRAM_FIELDS = (
    "work_order", "program_id", "process_folder", "stop_event_rows", "unique_stop_nc_lines", *EVENT_TYPES,
)
SUMMARY_FIELDS = ("scope", "work_order", "event_type", "programs_with_event", "stop_event_rows")


def stop_type(row):
    """Bell read_events와 같은 우선순위로 이벤트 행의 정지 사유 하나를 고른다."""
    kind = row["event_type"]
    if kind in bell.STOP_EVENTS:
        return kind
    if row["cycle_call"] == "1":
        return "CYCLE_CALL"
    code = bell.number(row["m_code"])
    if code in STOP_M_CODES:
        return f"M{int(code):02d}"
    return None


def read_stop_events(path):
    """이벤트 유형별 건수와 정지 이벤트가 있는 고유 NC 파일 행 수를 센다."""
    counts = Counter()
    lines = Counter()
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        required = {"line_no", "event_type", "cycle_call", "m_code"}
        if missing := required - set(reader.fieldnames or ()):
            raise ValueError(f"{path}: 필수 열 누락 {sorted(missing)}")
        for row in reader:
            if reason := stop_type(row):
                counts[reason] += 1
                lines[int(row["line_no"])] += 1

    # 기존 Bell 판정이 바뀌면 이전 규칙으로 잘못된 건수를 출력하지 않는다.
    events, _, _ = bell.read_events(path)
    if lines != Counter(line for line, kind, _ in events if kind == "break"):
        raise ValueError(f"{path}: 집계 대상이 현재 Bell의 정지 이벤트와 다릅니다.")
    return counts, len(lines)


def audit_job(parsed_root, work_order):
    """파싱된 프로그램별 정지 사유를 집계하고 이벤트가 없는 프로그램도 포함한다."""
    results = []
    for name, blocks in bell.find_programs(parsed_root).values():
        stem = blocks.name.removesuffix(bell.BLOCK_SUFFIX)
        counts, unique_lines = read_stop_events(blocks.with_name(stem + "_nc_events.csv"))
        results.append({
            "work_order": work_order,
            "program_id": name,
            "process_folder": name.rpartition("/")[0],
            "stop_event_rows": sum(counts.values()),
            "unique_stop_nc_lines": unique_lines,
            **{event: counts[event] for event in EVENT_TYPES},
        })
    return results


def summarize(rows, work_order=""):
    """작업번호 또는 전체의 이벤트별 건수와 해당 프로그램 수를 반환한다."""
    return [
        {
            "scope": "work_order" if work_order else "overall",
            "work_order": work_order,
            "event_type": "ALL" if field == "stop_event_rows" else field,
            "programs_with_event": sum(row[field] > 0 for row in rows),
            "stop_event_rows": sum(row[field] for row in rows),
        }
        for field in ("stop_event_rows", *EVENT_TYPES)
    ]


def self_check():
    """복합 이벤트 우선순위와 Bell 정지 코드 범위를 합성 사례로 확인한다."""
    assert stop_type({"event_type": "TOOL_CALL", "cycle_call": "1", "m_code": "6"}) == "TOOL_CALL"
    assert stop_type({"event_type": "M_CODE_EMBEDDED", "cycle_call": "1", "m_code": "99"}) == "CYCLE_CALL"
    assert stop_type({"event_type": "M_CODE", "cycle_call": "0", "m_code": "0.0"}) == "M00"
    assert stop_type({"event_type": "M_CODE", "cycle_call": "0", "m_code": "3"}) is None


def main():
    """다섯 작업번호를 집계하고 방식 폴더 아래에 결과를 저장한다."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=ROOT)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--self-check", action="store_true")
    args = parser.parse_args()
    if args.self_check:
        self_check()
        return

    root = args.project_root
    output = args.output_dir or root / "bell/test/bell_stop_event_audit"
    if output.exists():
        parser.error(f"출력 폴더가 이미 있습니다. {output}")

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        stage = Path(temp) / "result"
        stage.mkdir()
        all_rows, job_summaries = [], []
        for job in WORK_ORDERS:
            print(f"[{job}] 정지 이벤트 집계", flush=True)
            rows = audit_job(root / "analysis" / job / "nc data", job)
            summary = summarize(rows, job)
            folder = stage / job
            folder.mkdir()
            bell.write_rows(folder / "program_stop_events.csv", rows, PROGRAM_FIELDS)
            bell.write_rows(folder / "stop_event_summary.csv", summary, SUMMARY_FIELDS)
            all_rows.extend(rows)
            job_summaries.extend(summary)
        bell.write_rows(stage / "stop_event_summary.csv", summarize(all_rows) + job_summaries, SUMMARY_FIELDS)
        stage.rename(output)
    print(output, flush=True)


if __name__ == "__main__":
    main()
