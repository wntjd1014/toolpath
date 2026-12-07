"""Validate NC parsing outputs. Omit --output to report to the console only."""

import argparse
from collections import Counter
import csv
from itertools import islice
import math
from pathlib import Path
import re


COUNT_FIELDS = ("line_count", "motion_block_count", "event_count", "unknown_count",
                "source_size_bytes", "known_distance_count", "unresolved_distance_count")
METADATA_FIELDS = {*COUNT_FIELDS, "file_name", "distance_known_ratio", "total_move_distance"}
CYCLE_FIELDS = {"cycle_call", "cycle_call_no", "cycle_depth", "cycle_feed_rate",
                "cycle_feed_source", "cycle_thread_pitch"}
FILE_FIELDS = {
    "nc_blocks.csv": {"file_name", "line_no", "nc_label", "nc_row_key", "raw_text", "x", "y", "z", "a", "c",
                      "coordinate_frame", "coordinate_frame_id", "move_distance", "move_distance_status",
                      "a_commanded", "c_commanded", "feed_rate", "feed_rate_command", *CYCLE_FIELDS},
    "nc_events.csv": {"file_name", "line_no", "nc_label", "nc_row_key", "event_key", "event_type",
                      "cycle_no", "m_code", "dwell_seconds", *CYCLE_FIELDS},
    "nc_unparsed.csv": {"file_name", "line_no", "nc_label", "nc_row_key", "raw_text", "reason"},
    "parse_errors.csv": {"line_no", "raw_text", "error"},
    "file_metadata.csv": METADATA_FIELDS,
}
SAMPLE_ROWS = 128
REPORT_FIELDS = ("severity", "program_id", "check", "count", "detail")


def read_rows(path, required, limit=None):
    """Check a CSV header and yield up to the requested number of data rows."""
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, strict=True)
        header = reader.fieldnames or []
        missing = required - set(header)
        if missing or len(header) != len(set(header)):
            raise ValueError(f"필수 열 누락={sorted(missing)}, 중복 헤더={len(header) != len(set(header))}")
        for row in islice(reader, limit):
            if None in row or None in row.values():
                raise ValueError(f"{reader.line_num}번째 줄의 열 수가 헤더와 다릅니다")
            yield row


def validate_block(row):
    """Check the frame and distance representation on a saved motion row."""
    frame, frame_id = row["coordinate_frame"], row["coordinate_frame_id"]
    status, distance = row["move_distance_status"], row["move_distance"]
    if frame == "workpiece":
        valid_frame = re.fullmatch(r"W[1-9]\d*", frame_id) or (not frame_id and status == "rotary_only")
    else:
        valid_frame = frame in {"machine", "machine_reference", "unknown"} and frame_id == {
            "machine": "M1", "machine_reference": "M2", "unknown": "",
        }[frame]
    if not valid_frame:
        raise ValueError(f"line_no={row['line_no']} 좌표계 값 불일치: {frame}/{frame_id}")
    if status == "unresolved_position":
        valid_distance = not distance
    elif status in {"computed", "rotary_only"} and distance:
        value = float(distance)
        valid_distance = math.isfinite(value) and (value == 0 if status == "rotary_only" else value >= 0)
    else:
        valid_distance = False
    if not valid_distance:
        raise ValueError(f"line_no={row['line_no']} 이동거리 상태 불일치: {status}/{distance}")


def validate_metadata(row, stat, source):
    """Check source size, summary counts and saved XYZ distance coverage."""
    counts = {field: int(row[field]) for field in COUNT_FIELDS}
    if any(value < 0 for value in counts.values()):
        raise ValueError("메타데이터에 음수 건수가 있습니다")
    if row["file_name"].casefold() != source.name.casefold() or counts["source_size_bytes"] != source.stat().st_size:
        raise ValueError("메타데이터의 원본 파일명 또는 크기가 현재 원본과 다릅니다")
    if stat is not None and any(int(stat[field]) != counts[field] for field in COUNT_FIELDS):
        raise ValueError("파싱 통계와 메타데이터의 집계 건수가 다릅니다")
    known = counts["known_distance_count"]
    xyz = known + counts["unresolved_distance_count"]
    if xyz > counts["motion_block_count"]:
        raise ValueError("XYZ 이동 건수가 전체 블록 건수보다 큽니다")
    for record in (row, stat):
        if record is None:
            continue
        ratio = record["distance_known_ratio"]
        if (xyz and (not ratio or not math.isclose(float(ratio), known / xyz, abs_tol=1e-12))) or (not xyz and ratio):
            raise ValueError(f"이동거리 계산 가능 비율이 집계와 다릅니다: {known}/{xyz}, 저장값={ratio!r}")
    distance = row["total_move_distance"]
    if xyz and not known:
        if distance:
            raise ValueError("계산 가능한 XYZ 이동이 없지만 총 이동거리가 기록됐습니다")
    elif not distance or not math.isfinite(float(distance)) or float(distance) < 0:
        raise ValueError("총 이동거리가 비어 있거나 유효하지 않습니다")
    if stat is not None and stat["total_move_distance"] != distance:
        raise ValueError("파싱 통계와 메타데이터의 총 이동거리가 다릅니다")
    return counts


def validate_outputs(source_root, parsed_root):
    """Reconcile all source programs with the parser's output files and diagnostics."""
    sources = {p.relative_to(source_root).as_posix().casefold(): p for p in sorted(source_root.rglob("*"))
               if p.is_file() and p.suffix.casefold() == ".h"}
    findings = []
    totals = Counter()

    def record(severity, program, check, detail, count=1):
        """Record a validation finding with its affected program and count."""
        findings.append(dict(severity=severity, program_id=program, check=check, count=count, detail=detail))

    if not sources:
        record("error", "", "source_empty", str(source_root))
    stats = {}
    stats_path = parsed_root / "_관리" / "nc_parsing_statistics.csv"
    try:
        for row in read_rows(stats_path, {*METADATA_FIELDS, "relative_path", "status", "error"}):
            key = row["relative_path"].replace("\\", "/").casefold()
            if key in stats:
                record("error", key, "duplicate_statistics", "파싱 통계에 중복 프로그램이 있습니다")
            stats[key] = row
    except (OSError, ValueError, csv.Error) as exc:
        record("error", "", "statistics_invalid", str(exc))
    for key in sorted(stats.keys() - sources.keys()):
        record("error", key, "unexpected_statistics", "현재 원본 목록에 없는 프로그램입니다")

    expected = set()
    for key, source in sources.items():
        program = source.relative_to(source_root).as_posix()
        stat = stats.get(key)
        if stat is None:
            record("error", program, "missing_statistics", "파싱 통계에 프로그램이 없습니다")
        elif stat["status"] != "ok":
            record("error", program, "parse_status", stat["error"] or stat["status"])
        folder = parsed_root / source.relative_to(source_root).parent / source.stem
        counts = None
        unparsed = None
        for suffix, required in FILE_FIELDS.items():
            path = folder / f"{source.name}_{suffix}"
            expected.add(path.relative_to(parsed_root).as_posix().casefold())
            try:
                if suffix == "file_metadata.csv":
                    metadata = list(read_rows(path, required, limit=2))
                    if len(metadata) != 1:
                        raise ValueError("메타데이터는 정확히 1행이어야 합니다")
                    counts = validate_metadata(metadata[0], stat if stat and stat["status"] == "ok" else None, source)
                    totals.update(counts)
                elif suffix in {"parse_errors.csv", "nc_unparsed.csv"}:
                    field = "error" if suffix == "parse_errors.csv" else "reason"
                    diagnostics = Counter(row[field] for row in read_rows(path, required))
                    for reason, count in sorted(diagnostics.items()):
                        record("warning", program, field, reason, count)
                    if suffix == "nc_unparsed.csv":
                        unparsed = sum(diagnostics.values())
                else:
                    sampled = list(read_rows(path, required, limit=SAMPLE_ROWS))
                    if stat and stat["status"] == "ok":
                        count_field = "motion_block_count" if suffix == "nc_blocks.csv" else "event_count"
                        if len(sampled) != min(SAMPLE_ROWS, int(stat[count_field])):
                            raise ValueError(f"CSV 표본 행 수가 통계의 {count_field}와 다릅니다")
                    if suffix == "nc_blocks.csv":
                        for row in sampled:
                            validate_block(row)
            except (OSError, ValueError, csv.Error) as exc:
                record("error", program, suffix, f"{path.name}: {exc}")
        if counts is not None and unparsed is not None and counts["unknown_count"] != unparsed:
            record("error", program, "unparsed_count", f"메타데이터 {counts['unknown_count']}건, CSV {unparsed}건")

    for path in sorted(parsed_root.rglob("*.csv")):
        rel = path.relative_to(parsed_root).as_posix()
        if any(path.name.casefold().endswith(f"_{suffix}") for suffix in FILE_FIELDS) and rel.casefold() not in expected:
            record("error", rel, "unexpected_output", "현재 원본 목록에 대응하는 파싱 산출물이 아닙니다")
    return len(sources), totals, findings


def main():
    """Validate existing files and return a nonzero exit code on structural errors."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source_root", type=Path, help="원본 NC 폴더")
    parser.add_argument("parsed_root", type=Path, help="파싱 CSV 폴더")
    parser.add_argument("--output", type=Path, help="선택 사항. 검증 오류·경고 CSV 경로")
    args = parser.parse_args()
    programs, totals, findings = validate_outputs(args.source_root, args.parsed_root)
    severity = Counter()
    for row in findings:
        severity[row["severity"]] += row["count"]
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=REPORT_FIELDS)
            writer.writeheader()
            writer.writerows(findings)
    for row in [row for row in findings if row["severity"] == "error"][:10]:
        print(f"오류 | {row['program_id']} | {row['check']} | {row['detail']}")
    warning_types = Counter()
    for row in findings:
        if row["severity"] == "warning":
            warning_types[row["detail"].split(":", 1)[0]] += row["count"]
    for reason, count in warning_types.most_common():
        print(f"경고 | {reason} | {count}건")
    known = totals["known_distance_count"]
    xyz = known + totals["unresolved_distance_count"]
    print(f"원본 NC {programs}개, 이동거리 계산 가능 {known}/{xyz}개, 오류 {severity['error']}건, 경고 {severity['warning']}건")
    return int(bool(severity["error"]))


if __name__ == "__main__":
    raise SystemExit(main())
