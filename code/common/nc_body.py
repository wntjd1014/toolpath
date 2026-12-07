"""Locate the first machining-body approach using the currently verified templates."""

from __future__ import annotations

import re
from collections.abc import Iterable
from itertools import islice


# 공급사 전체 형식 확인 전까지 현재 데이터에서 확인한 주석 두 종류만 인정한다.
BODY_START_MARKERS = frozenset({"3d_begin.txt", "2ddrill_begin.txt"})
BODY_START_SCAN_LINES = 400
LABEL_RE = re.compile(r"^\s*(\d+)\s+(.*)$")
BEGIN_RE = re.compile(r"([A-Za-z0-9_]+begin\.txt)", re.IGNORECASE)
XYZ_MOVE_RE = re.compile(r"^(?:L|C|CR|CT|CP|LP)\b.*(?<![A-Z])[XYZ][+-]?(?:\d|Q)", re.IGNORECASE)


def find_body_start(lines: Iterable[str]) -> dict:
    """Return the first supported begin marker's XYZ approach, or an explicit unresolved status."""
    result = {
        "body_start_label": None,
        "body_start_method": "marker_not_found",
        "body_start_marker": "",
        "body_start_marker_label": None,
        "body_start_raw_text": "",
        "body_start_note": "첫 400행 안에 알려진 본체 시작 주석 없음. 공급사 확인 필요",
    }
    for raw in islice(lines, BODY_START_SCAN_LINES):
        match = LABEL_RE.match(raw.rstrip("\r\n"))
        if not match:
            continue
        label, body = int(match[1]), match[2].strip()
        marker = BEGIN_RE.search(body) if body.startswith(";") else None
        if marker:
            if result["body_start_marker"]:
                result.update(body_start_method="approach_not_found",
                              body_start_note="첫 시작 주석 뒤에서 다음 시작 주석 전까지 XYZ 접근 명령 없음")
                return result
            result.update(body_start_marker=marker[1], body_start_marker_label=label)
            if marker[1].casefold() not in BODY_START_MARKERS:
                result.update(body_start_method="unsupported_begin_marker",
                              body_start_note=f"미검증 시작 주석 {marker[1]}. 공급사 확인 필요")
                return result
            result.update(body_start_method="approach_not_found",
                          body_start_note="첫 시작 주석 뒤 XYZ 접근 명령을 확인하지 못함")
            continue
        if not result["body_start_marker"]:
            continue
        command = body.split(";", 1)[0].strip()
        if re.match(r"(?:CALL\s+(?:PGM|LBL)|FN\s+\d+\s*:.*\bIF\b|END\s+PGM)\b", command, re.I):
            result.update(body_start_method="unresolved_control_flow",
                          body_start_note="첫 XYZ 접근 전 분기·호출 또는 프로그램 종료 확인. 수동 검토 필요")
            return result
        if XYZ_MOVE_RE.search(command):
            result.update(body_start_label=label,
                          body_start_method="first_begin_marker_first_xyz_move",
                          body_start_raw_text=raw.rstrip("\r\n"),
                          body_start_note="현재 확인된 두 주석 기준. 여러 시작점 중 첫 가공 구간 사용")
            return result
    return result


def body_span_ratio(start_line: float, last_line: float, nc_last_line: float | None,
                    body_start_label: float | None) -> float | None:
    """Measure the observed label span from the body start to the NC end, bounded to 0–1."""
    if nc_last_line is None or nc_last_line <= 0 or body_start_label is None or not 0 <= body_start_label <= nc_last_line:
        return None
    total = nc_last_line - body_start_label + 1
    observed = max(0, min(last_line, nc_last_line) - max(start_line, body_start_label) + 1)
    return observed / total
