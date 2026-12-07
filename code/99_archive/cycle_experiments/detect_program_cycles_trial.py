r"""기존 detect_program_cycles.py를 복제한 후퇴·복귀 패턴 탐색용 코드.

실행: python code/99_archive/cycle_experiments/detect_program_cycles_trial.py
단일 작업번호: python code/99_archive/cycle_experiments/detect_program_cycles_trial.py --dataset 26M3210D_F03

기본 입력: WORK_ROOT/data 아래 NC와 runtime_samples, runtime_program_executions.
Default output: analysis/target_tests/archive/nc_cycle_trial_<run_timestamp>/<work_order>.
기존 이름의 details/events/summary CSV에 임시 구간과 복귀 패턴을 기록한다.
cycle_no와 cycle_count는 확정 실행 횟수가 아닌 임시 구간 번호와 개수이다.
Target 생성은 규칙 확정 후 진행하므로 이번 탐색에서는 수행하지 않는다.
원본 코드, 원천 데이터, 기존 analysis 산출물은 변경하지 않는다.

변경 규칙:
- 모든 라인 감소에서 임시 구간을 나누고 자동 병합하지 않는다.
- 전체 관측 시각·ID 순서로 프로그램 방문을 추적하며 다른 프로그램을 거친 재관측은 별도 구간으로 보존한다.
- NC CALL LBL 대조 결과는 서브루틴 복귀 근거로 기록하며 확정 회차로 해석하지 않는다.
- begin/end 주석 단계가 달라도 호출 위치·라벨 범위·관측 복귀 위치를 대조한다.
- 라인 번호 누락·변환 실패는 실제 0과 구분하고 시간은 보존하며 해당 관측의 라인 판정을 보류한다.
- 이전 관측 번호에 도달·초과한 첫 관측의 라인·시간·샘플 수·실행 이력을 기록한다.
- 공정·NC 매핑이 바뀌면 별도 구간으로 나누고 복귀 탐색도 해당 경계에서 멈춘다.
- 확인된 NC 경로 간 변경과 매핑 확정·미확정 상태 변경은 구분하며 미확정 실행 ID 변경만으로 분리하지 않는다.
- 실행 전환은 경계 직전·직후와 복귀 탐색 중을 구분해 시각·종료 사유를 기록한다.
- program_change 종료 사유와 관련 플래그는 참고 정보로만 저장하고 후보 판정에 사용하지 않는다.
- 정확한 복귀 여부와 본체 관측 비율 95% 충족 여부를 별도로 기록한다.
- return_* 시간은 여러 임시 구간에 걸칠 수 있는 진단값이므로 구간 시간에 더하지 않는다.
- 복귀 Run time은 최초 관측 시각 이후 증가분만 집계하며 원본 구간 Run time은 보존한다.
- 최초 관측 구간도 NC 매핑 미확정이면 후보 검토 대상으로 기록한다.
- 서브루틴 근거 또는 빠른 복귀·동일 실행 이력을 바탕으로 같은 실행 후보를 기록한다.
- 빠른 복귀의 상단 초기 실험값은 데이터 검증 전이며 자동 병합·Target 선정에는 사용하지 않는다.
- 시계열 번호의 원본 NC 범위 초과는 경고 컬럼에만 기록하고 Target 제외에 사용하지 않는다.
"""

from __future__ import annotations

import argparse
import csv
import io
import re
import sys
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path


CODE_ROOT = Path(__file__).resolve().parents[2]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from common.paths import TARGET_TESTS_ROOT, WORK_ROOT, get_dataset_paths  # noqa: E402
from common import process_mapping  # noqa: E402
from common.nc_body import body_span_ratio, find_body_start  # noqa: E402


KST = timezone(timedelta(hours=9))
TOOL_CALL_PATTERN = re.compile(r"\bTOOL\s+CALL\s+(\d+)", re.IGNORECASE)
PROGRAM_LABEL_PATTERN = re.compile(r"(?m)^[ \t]*(\d+)[ \t]+([^\r\n]*)")
CONTROL_PATTERN = re.compile(
    r"(?im)^[ \t]*(\d+)[ \t]+((?:CALL\s+LBL\b|LBL\s+\d+\b|;[^\r\n]*(?:begin|end)\.txt|\*\s*-\s*OPERATION\b)[^\r\n]*)"
)
OUTPUT_ROOT: Path | None = None
# 초기 실험값: 분포 검토 후 조정하며 확정 회차·Target을 자동 변경하지 않는다.
FAST_RETURN_MAX_SECONDS = 15.0  # Run time과 경과시간 모두 적용.
FAST_RETURN_MAX_DISTINCT_LINES = 5
FAST_RETURN_MIN_JUMP_RATIO = 0.9  # 최대 전진 점프 / 후퇴 폭.
PATTERN_FIELDS = (
    "pattern", "subroutine_match", "return_observed", "return_line",
    "return_run_seconds", "return_wall_seconds", "return_sample_count",
    "return_intervening_reset_count", "return_line_gap",
    "below_previous_line_distinct_count", "max_forward_jump", "return_trace_preview",
    "execution_key_before", "execution_key_after", "execution_key_at_return",
    "execution_changed_at_boundary", "execution_end_reason_before", "execution_end_reason_after",
    "candidate_decision", "candidate_reason", "fast_return_candidate", "return_jump_ratio",
    "fast_return_max_seconds", "fast_return_max_distinct_lines", "fast_return_min_jump_ratio",
    "return_max_observed_line", "return_remaining_lines", "return_search_stop_reason",
    "previous_source_file", "source_context_confirmed",
    "execution_before_end_epoch", "execution_after_start_epoch",
    "execution_transition_count", "program_change_at_boundary", "program_change_during_return",
    "execution_transition_evidence",
    "return_run_start_offset_seconds",
    "return_invalid_line_sample_count", "boundary_line_data_missing",
)


def read_call_flow(text: str) -> dict:
    """NC의 정적 LBL 정의·호출·복귀 위치와 준비/본체/종료 구간을 추출한다."""
    ranges, calls, phases = {}, [], [(0, 0)]
    active = None
    phase = 0
    for match in CONTROL_PATTERN.finditer(text):
        label, body = int(match[1]), match[2].split(";", 1)[0].strip()
        if re.search(r"(?:begin|end)\.txt|\*\s*-\s*OPERATION\b", match[2], re.I):
            phase += 1
            phases.append((label, phase))
        definition = re.fullmatch(r"LBL\s+(\d+)", body, re.I)
        if definition:
            name = int(definition[1])
            if name:
                active = (name, label)
            elif active:
                ranges[active[0]] = (active[1], label)
                active = None
        call = re.fullmatch(r"CALL\s+LBL\s+(\d+)", body, re.I)
        if call:
            return_label = None
            for following in PROGRAM_LABEL_PATTERN.finditer(text, match.end()):
                command = following[2].split(";", 1)[0].strip()
                if command and not command.startswith("*"):
                    return_label = int(following[1])
                    break
            calls.append({"label": label, "name": int(call[1]), "return_label": return_label, "phase": phase})
    body_end = re.search(r"(?im)^[ \t]*(\d+)[ \t]+;[^\r\n]*(?:3D_end|2Ddrill_end)\.txt", text)
    return {"subroutine_ranges": ranges, "label_calls": calls, "phase_changes": phases,
            "body_end_label": int(body_end[1]) if body_end else None}


def number(value: str | None) -> float:
    """Convert a CSV numeric field to a zero-safe float."""
    try:
        return float(value or 0)
    except (TypeError, ValueError):
        return 0.0


def integer(value: str | None) -> int:
    """Convert a CSV numeric field to a zero-safe integer."""
    return int(number(value))


def nc_line_number(value: str | None) -> int | None:
    """관측 NC 번호를 음이 아닌 정수로 읽고 누락·비숫자·소수·무한값은 미확정으로 둔다."""
    try:
        parsed = float(value)
        return int(parsed) if parsed >= 0 and parsed.is_integer() else None
    except (TypeError, ValueError, OverflowError):
        return None


def normalize_program(value: str) -> str:
    """Normalize a controller program path for matching."""
    return value.replace("/", "\\").strip().casefold()


def program_file(value: str) -> str:
    """Extract the NC file name from a controller program path."""
    return value.replace("\\", "/").rstrip("/").split("/")[-1]


def epoch_to_kst(value: int) -> str:
    """Format epoch seconds in Korea Standard Time."""
    return datetime.fromtimestamp(value, tz=KST).strftime("%Y-%m-%d %H:%M:%S")


def nc_index(nc_root: Path) -> dict[str, list[dict[str, object]]]:
    """Index NC files with tool numbers and final command labels by file name."""
    index: dict[str, list[dict[str, object]]] = defaultdict(list)
    for path in sorted(nc_root.rglob("*")):
        if not path.is_file() or path.suffix.casefold() != ".h":
            continue
        text = path.read_text(encoding="utf-8", errors="ignore")
        body_start = find_body_start(io.StringIO(text))
        tools = {int(match.group(1)) for match in TOOL_CALL_PATTERN.finditer(text)}
        source_min, source_max, command_max = None, None, None
        for match in PROGRAM_LABEL_PATTERN.finditer(text):
            label = int(match[1])
            source_min = label if source_min is None else min(source_min, label)
            source_max = label if source_max is None else max(source_max, label)
            if match[2].strip() and not re.match(r"END(?:\s|$)", match[2].strip(), re.I):
                command_max = label if command_max is None else max(command_max, label)
        relative = path.relative_to(nc_root)
        index[path.name.casefold()].append(
            {
                "process_folder": "/".join(relative.parts[:-1]),
                "source_file": str(relative).replace("\\", "/"),
                "tool_calls": tools,
                "nc_last_line": command_max,
                "nc_source_min_label": source_min,
                "nc_source_max_label": source_max,
                **body_start,
                **read_call_flow(text),
                "plane_reset_labels": {
                    int(match.group(1))
                    for match in PROGRAM_LABEL_PATTERN.finditer(text)
                    if re.match(r"PLANE\s+RESET\b", match.group(2).strip(), re.IGNORECASE)
                },
            }
        )
    return index


def new_segment(sample: dict[str, object], reason: str, reset_from: int | None = None) -> dict[str, object]:
    """Create one provisional cycle segment from a runtime sample."""
    return {
        "start_epoch": sample["epoch"],
        "end_epoch": sample["epoch"],
        "start_line": sample["line"],
        "last_line": sample["line"],
        "max_line": sample["line"],
        "sample_count": 0,
        "invalid_line_sample_count": 0,
        "invalid_line_run_seconds": 0.0,
        "run_seconds": 0.0,
        "cut_seconds": 0.0,
        "tool_seconds": defaultdict(float),
        "boundary_reason": reason,
        "reset_from_line": reset_from,
        "reset_to_line": sample["line"] if reset_from is not None else None,
        "boundary_review_required": False,
        "boundary_evidence": "",
        "_line_trace": [],
        "_trace_observations": [],
        "_mapping": sample.get("_mapping"),
        "_context_id": sample.get("_context_id", ""),
        "_context_block": sample.get("_context_block", 0),
        "_previous_source_file": sample.get("_previous_source_file", ""),
        "_first_run_seconds_inc": 0.0,
        "line_decreased_at_boundary": reset_from is not None,
        "program_visit_no": sample.get("program_visit_no", 0),
        "program_visit_changed_at_boundary": sample.get("program_visit_changed_at_boundary", False),
        "visit_previous_program_name": sample.get("visit_previous_program_name", ""),
    }


def add_sample(segment: dict[str, object], sample: dict[str, object]) -> None:
    """Accumulate one runtime sample into a provisional segment."""
    if segment["sample_count"] == 0:
        segment["_first_run_seconds_inc"] = float(sample["run_seconds_inc"])
    segment["end_epoch"] = sample["epoch"]
    segment["last_line"] = sample["line"]
    segment["sample_count"] = int(segment["sample_count"]) + 1
    segment["run_seconds"] = float(segment["run_seconds"]) + float(sample["run_seconds_inc"])
    segment["cut_seconds"] = float(segment["cut_seconds"]) + float(sample["cut_seconds_inc"])
    if sample["line"] is None:
        segment["invalid_line_sample_count"] += 1
        segment["invalid_line_run_seconds"] += float(sample["run_seconds_inc"])
    else:
        segment["max_line"] = max(segment["max_line"], sample["line"]) if segment["max_line"] is not None else sample["line"]
        if not segment["_line_trace"] or segment["_line_trace"][-1] != sample["line"]:
            segment["_line_trace"].append(int(sample["line"]))
            segment["_trace_observations"].append((
                int(sample["epoch"]), int(sample["line"]),
                int(segment["sample_count"]), float(segment["run_seconds"]),
                int(segment["invalid_line_sample_count"]),
            ))
    tool_no = int(sample["tool_no"])
    if tool_no:
        segment["tool_seconds"][tool_no] += float(sample["run_seconds_inc"])


def is_reset(previous_line: int | None, current_line: int | None) -> bool:
    """라인 번호가 감소한 모든 지점을 회차 경계 후보로 삼는다."""
    return previous_line is not None and current_line is not None and current_line < previous_line


def execution_at(program_name: str, epoch: int, execution_index: dict) -> dict | None:
    """경계 시점을 포함하는 실행 기록 중 시작 시각이 가장 최근인 기록을 반환한다."""
    candidates = execution_index.get(process_mapping.normalize_program_file(program_name), [])
    matches = []
    for row in candidates:
        if normalize_program(row.get("program_name") or "") != normalize_program(program_name):
            continue
        start = process_mapping.to_epoch(row.get("started_epoch"))
        end = process_mapping.to_epoch(row.get("ended_epoch") or row.get("last_seen_epoch"))
        if start is not None and end is not None and start <= epoch <= end:
            matches.append((start, row))
    return max(matches, key=lambda value: value[0])[1] if matches else None


def execution_transitions(program_name: str, boundary_start: int, boundary_end: int,
                          search_end: int, execution_index: dict) -> dict:
    """관측 경계와 이후 복귀 탐색 중의 실행 전환을 종료 시각·종료 사유로 구분한다."""
    rows = []
    for row in execution_index.get(process_mapping.normalize_program_file(program_name), []):
        if normalize_program(row.get("program_name") or "") != normalize_program(program_name):
            continue
        start = process_mapping.to_epoch(row.get("started_epoch"))
        if start is not None:
            rows.append((start, row))
    rows.sort(key=lambda value: value[0])
    result = {"execution_transition_count": 0, "program_change_at_boundary": False,
              "program_change_during_return": False, "execution_transition_evidence": ""}
    evidence = []
    for (old_start, old), (new_start, new) in zip(rows, rows[1:]):
        old_key = old.get("execution_key") or old.get("id")
        new_key = new.get("execution_key") or new.get("id")
        if not old_key or not new_key or old_key == new_key or not boundary_start <= new_start <= search_end:
            continue
        previous_end = process_mapping.to_epoch(old.get("ended_epoch") or old.get("last_seen_epoch"))
        # 왼쪽 관측에서 새 기록이 이미 활성 중이면 그 전에 끝난 전환은 탐색 구간 밖이다.
        if new_start == boundary_start and previous_end is not None and previous_end < boundary_start:
            continue
        result["execution_transition_count"] += 1
        end = process_mapping.to_epoch(old.get("ended_epoch"))
        reason = old.get("end_reason", "")
        verified = end is not None and old_start <= end <= new_start and reason == "program_change"
        at_boundary = verified and boundary_start <= end <= new_start <= boundary_end
        during_return = verified and boundary_end < new_start <= search_end and end >= boundary_end
        result["program_change_at_boundary"] |= at_boundary
        result["program_change_during_return"] |= during_return
        evidence.append(f"end={end}, next_start={new_start}, reason={reason}, {old_key} -> {new_key}")
    result["execution_transition_evidence"] = " | ".join(evidence)
    return result


def check_subroutine_return(previous: dict, segment: dict, candidate: dict | None,
                            execution_index: dict, program_name: str) -> tuple[bool, bool, str]:
    """종료 사유와 무관하게 NC 호출·진입·복귀 경로로 서브루틴 근거를 기록한다."""
    if not candidate:
        return False, True, "NC 매핑 미확정: 제어 흐름 확인 필요"
    if previous["last_line"] is None or segment["start_line"] is None:
        return False, True, "경계 관측 라인 누락·오류: 호출·복귀 대조 보류"
    previous_line = int(previous["last_line"])
    current_line = int(segment["start_line"])
    possible = []
    for call in candidate["label_calls"]:
        bounds = candidate["subroutine_ranges"].get(call["name"])
        if bounds and bounds[0] <= current_line <= bounds[1] and call["label"] >= previous_line:
            possible.append((call, bounds))
    if not possible:
        return False, True, "정적 CALL LBL 호출 경로 미확인: 재실행으로 확정하지 않음"
    call, bounds = min(possible, key=lambda value: value[0]["label"])
    returned = next((line for line in segment["_line_trace"] if not bounds[0] <= line <= bounds[1]), None)
    if returned is None or call["return_label"] is None:
        return False, True, "서브루틴 진입 뒤 복귀 관측 없음"
    if returned < call["return_label"]:
        return False, True, "관측 복귀 위치가 예상 호출 복귀 위치보다 앞에 있음"
    return True, False, f"CALL LBL {call['name']} @{call['label']} → {current_line} → {returned} (복귀 기준 {call['return_label']})"


def detect_segments(
    samples_path: Path, valid_programs: set[str], context_for_sample=None,
) -> tuple[dict[str, list[dict[str, object]]], dict[str, dict[str, object]], float]:
    """전체 시간 순서에서 프로그램 방문·NC 공정·라인 감소 경계의 임시 구간을 보존한다."""
    segments: dict[str, list[dict[str, object]]] = defaultdict(list)
    states: dict[str, dict[str, object]] = {}
    ordered_rows = []
    source_run_seconds = 0.0

    with samples_path.open("r", encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        for row in reader:
            name = row.get("program_name") or ""
            file_name = program_file(name)
            tracked = file_name.casefold() in valid_programs
            # NC가 없는 프로그램도 방문 순서에는 남기고 시간 합산에서는 제외한다.
            ordered_rows.append(
                (
                    integer(row.get("epoch")),
                    integer(row.get("id")),
                    nc_line_number(row.get("program_line")) if tracked else None,
                    number(row.get("run_seconds_inc")) if tracked else 0.0,
                    number(row.get("cut_seconds_inc")) if tracked else 0.0,
                    integer(row.get("tool_no")) if tracked else 0,
                    name,
                    file_name,
                    row.get("machine_id") or "",
                )
            )

    ordered_rows.sort(key=lambda item: (item[0], item[1]))
    visits = {}
    for epoch, _, line, run_inc, cut_inc, tool_no, name, file_name, machine in ordered_rows:
        program_key = normalize_program(name)
        if not program_key:
            continue
        visit = visits.get(machine)
        if visit is None or visit["program"] != program_key:
            visit = {"program": program_key, "name": name,
                     "number": visit["number"] + 1 if visit else 1,
                     "previous_name": visit["name"] if visit else ""}
            visits[machine] = visit
        if file_name.casefold() not in valid_programs:
            continue
        key = f"{machine}\0{program_key}" if machine else program_key
        source_run_seconds += run_inc
        sample = {
            "epoch": epoch, "line": line, "run_seconds_inc": run_inc,
            "cut_seconds_inc": cut_inc, "tool_no": tool_no,
            "program_name": name, "program_file": file_name, "machine_id": machine,
            "program_visit_no": visit["number"], "visit_previous_program_name": visit["previous_name"],
        }
        if context_for_sample:
            sample["_mapping"], sample["_context_id"] = context_for_sample(sample)
        state = states.get(key)
        if state is None:
            sample["_context_block"] = 0
            segment = new_segment(sample, "first_observation")
            segments[key].append(segment)
            states[key] = {"last_line": sample["line"], "segment": segment, "meta": sample}
        else:
            previous = state["segment"]
            old_source = previous["_mapping"][1] if previous["_mapping"] else ""
            new_source = sample["_mapping"][1] if sample.get("_mapping") else ""
            changed_context = bool(old_source and new_source and old_source.casefold() != new_source.casefold())
            changed_mapping_state = bool(old_source) != bool(new_source)
            changed_visit = previous["program_visit_no"] != visit["number"]
            decreased = is_reset(state["last_line"], sample["line"])
            sample["program_visit_changed_at_boundary"] = changed_visit
            sample["_context_block"] = previous["_context_block"] + int(changed_context or changed_mapping_state or changed_visit)
            if changed_context or changed_mapping_state or changed_visit:
                sample["_previous_source_file"] = old_source
                reason = "program_context_change" if changed_context else "mapping_state_change" if changed_mapping_state else "program_visit_change"
                segment = new_segment(sample, reason, int(state["last_line"]) if decreased else None)
                segments[key].append(segment)
                state["segment"] = segment
                state["last_line"] = sample["line"]
            elif decreased:
                segment = new_segment(sample, "line_reset", int(state["last_line"]))
                segments[key].append(segment)
                state["segment"] = segment
            if sample["line"] is not None:
                state["last_line"] = sample["line"]
        add_sample(states[key]["segment"], sample)
    return segments, states, source_run_seconds


def observe_return(provisional: list[dict], position: int) -> dict:
    """후퇴 전 번호에 도달·초과한 첫 관측까지의 시간과 라인 흐름을 집계한다."""
    segment = provisional[position]
    threshold = int(segment["reset_from_line"])
    result = {field: "" for field in PATTERN_FIELDS}
    result.update(return_observed=False, _return_epoch=None, _search_end_epoch=segment["end_epoch"],
                  return_search_stop_reason="end_of_observations",
                  return_run_start_offset_seconds=segment["_first_run_seconds_inc"],
                  return_invalid_line_sample_count=0)
    # 첫 행 증가분은 최초 관측 시각 이전 구간이므로 복귀 판정용 시간에서만 제외한다.
    run_start_offset = float(segment["_first_run_seconds_inc"])
    run_offset, sample_offset, invalid_offset = 0.0, 0, 0
    trace, below = [], set()
    max_jump, previous_line = 0, int(segment["start_line"])
    max_observed = previous_line
    for index in range(position, len(provisional)):
        current = provisional[index]
        if current["_context_block"] != segment["_context_block"]:
            result["return_search_stop_reason"] = current["boundary_reason"]
            break
        result["_search_end_epoch"] = current["end_epoch"]
        for epoch, line, sample_count, run_seconds, invalid_count in current["_trace_observations"]:
            trace.append(line)
            max_jump = max(max_jump, line - previous_line)
            previous_line = line
            max_observed = max(max_observed, line)
            if line >= threshold:
                result.update(
                    return_observed=True, return_line=line, _return_epoch=epoch,
                    return_run_seconds=round(run_offset + run_seconds - run_start_offset, 4),
                    return_wall_seconds=epoch - int(segment["start_epoch"]),
                    return_sample_count=sample_offset + sample_count,
                    return_intervening_reset_count=index - position,
                    return_line_gap=line - threshold,
                    return_search_stop_reason="previous_line_reached",
                    return_invalid_line_sample_count=invalid_offset + invalid_count,
                )
                break
            below.add(line)
        if result["return_observed"]:
            break
        run_offset += float(current["run_seconds"])
        sample_offset += int(current["sample_count"])
        invalid_offset += int(current["invalid_line_sample_count"])
        result["return_invalid_line_sample_count"] = invalid_offset
    preview = trace if len(trace) <= 10 else trace[:5] + ["..."] + trace[-5:]
    result.update(
        below_previous_line_distinct_count=len(below), max_forward_jump=max_jump,
        return_trace_preview=" > ".join(str(line) for line in preview),
        return_max_observed_line=max_observed, return_remaining_lines=max(0, threshold - max_observed),
    )
    return result


def classify_return(segment: dict) -> dict:
    """서브루틴·빠른 복귀·실행 전환 근거로 같은 실행 후보와 새 실행 후보를 구분한다."""
    context_change = segment.get("boundary_reason") == "program_context_change"
    mapping_state_change = segment.get("boundary_reason") == "mapping_state_change"
    visit_change = segment.get("boundary_reason") == "program_visit_change"
    drop = 0 if context_change or mapping_state_change or visit_change else int(segment["reset_from_line"]) - int(segment["reset_to_line"])
    jump_ratio = float(segment["max_forward_jump"]) / drop if drop > 0 else 0.0
    result = {
        "candidate_decision": "review_required", "candidate_reason": "",
        "fast_return_candidate": False, "return_jump_ratio": round(jump_ratio, 4),
        "fast_return_max_seconds": FAST_RETURN_MAX_SECONDS,
        "fast_return_max_distinct_lines": FAST_RETURN_MAX_DISTINCT_LINES,
        "fast_return_min_jump_ratio": FAST_RETURN_MIN_JUMP_RATIO,
    }
    if segment.get("source_context_confirmed") is False:
        result["candidate_reason"] = "공정·NC 파일 매핑 미확정: 다른 공정과의 복귀 비교를 보류"
        return result
    if visit_change:
        result["candidate_reason"] = "다른 프로그램을 거친 재관측: 호출 복귀·별도 실행 여부 검토 필요"
        return result
    if mapping_state_change:
        result["candidate_reason"] = "매핑 확정·미확정 상태 변경: 실제 NC 공정 전환으로 확정하지 않음"
        return result
    if context_change:
        known_before = bool(segment.get("previous_source_file"))
        result.update(candidate_decision="new_execution_candidate" if known_before else "review_required",
                      candidate_reason="다른 공정·NC 파일로 전환" if known_before else "미확정 NC 구간에서 매핑된 공정으로 전환")
        return result
    before, after, returned = (segment[field] for field in (
        "execution_key_before", "execution_key_after", "execution_key_at_return",
    ))
    if segment.get("boundary_line_data_missing") is True or segment.get("return_invalid_line_sample_count", 0):
        result["candidate_reason"] = "후퇴 경계 또는 복귀 탐색 구간의 라인 누락·오류: 후보 판정 보류"
        return result
    if segment["subroutine_match"] is True:
        result.update(candidate_decision="same_execution_candidate",
                      candidate_reason="NC 호출·진입·복귀 흐름과 실측이 일치하는 근거 있음")
        return result
    if segment["return_observed"] is not True:
        result["candidate_reason"] = "복귀 미관측: 재실행·중단·수집 종료 여부 검토 필요"
        return result
    failed = []
    if float(segment["return_run_seconds"]) > FAST_RETURN_MAX_SECONDS:
        failed.append("복귀 Run time 기준 초과")
    if float(segment["return_wall_seconds"]) > FAST_RETURN_MAX_SECONDS:
        failed.append("복귀 경과시간 기준 초과")
    if int(segment["below_previous_line_distinct_count"]) > FAST_RETURN_MAX_DISTINCT_LINES:
        failed.append("앞쪽 관측 라인 수 기준 초과")
    if jump_ratio < FAST_RETURN_MIN_JUMP_RATIO:
        failed.append("전진 점프 비율 기준 미달")
    if int(segment["return_intervening_reset_count"]) != 0:
        failed.append("복귀 전 추가 후퇴 관측")
    if not (before and before == after == returned) or segment.get("execution_transition_count", 0):
        failed.append("경계 전후·복귀 시점의 동일 실행 기록 미확인")
    if failed:
        result["candidate_reason"] = "; ".join(failed)
    else:
        result.update(candidate_decision="same_execution_candidate", fast_return_candidate=True,
                      candidate_reason="짧은 복귀·적은 관측 라인·큰 전진 점프·동일 실행 기록 조건 충족")
    return result


def analyze_segments(provisional: list[dict[str, object]], candidate_for_cycle=None,
                     execution_index=None, program_name="") -> tuple[list[dict], list[dict]]:
    """임시 구간을 병합하지 않고 서브루틴 근거와 관측 복귀 패턴을 기록한다."""
    events: list[dict[str, object]] = []
    execution_index = execution_index or {}
    for position, segment in enumerate(provisional):
        segment.update({field: "" for field in PATTERN_FIELDS})
        segment["pattern"] = "first_observation"
        current_candidate = candidate_for_cycle(segment) if candidate_for_cycle else None
        segment["source_context_confirmed"] = current_candidate is not None
        if segment["boundary_reason"] == "first_observation":
            if current_candidate is None:
                segment.update(candidate_decision="review_required",
                               candidate_reason="최초 관측 구간의 공정·NC 파일 매핑 미확정")
            elif segment["invalid_line_sample_count"]:
                segment.update(candidate_decision="review_required",
                               candidate_reason="최초 관측 구간에 라인 누락·오류 있음")
            continue
        previous = provisional[position - 1]
        context_change = segment["boundary_reason"] == "program_context_change"
        mapping_state_change = segment["boundary_reason"] == "mapping_state_change"
        visit_change = segment["boundary_reason"] == "program_visit_change"
        if context_change or mapping_state_change or visit_change:
            matched = False
            review = visit_change or mapping_state_change or not (current_candidate and segment["_previous_source_file"])
            if visit_change:
                evidence = f"다른 프로그램 이후 재관측: {segment['visit_previous_program_name']} -> {program_name}"
            else:
                label = "매핑 상태 변경" if mapping_state_change else "NC 공정 전환"
                evidence = f"{label}: {segment['_previous_source_file'] or '미확정'} -> {segment['_mapping'][1] or '미확정'}"
            return_epoch, search_end = None, int(segment["end_epoch"])
            segment["return_search_stop_reason"] = (
                "not_applicable_program_visit_change" if visit_change else
                "not_applicable_mapping_state_change" if mapping_state_change else "not_applicable_context_change"
            )
        else:
            candidate = candidate_for_cycle(previous) if candidate_for_cycle else None
            matched, review, evidence = check_subroutine_return(
                previous, segment, candidate, execution_index, program_name,
            )
            observed = observe_return(provisional, position)
            return_epoch = observed.pop("_return_epoch")
            search_end = observed.pop("_search_end_epoch")
            segment.update(observed)
        before = execution_at(program_name, int(previous["end_epoch"]), execution_index) or {}
        after = execution_at(program_name, int(segment["start_epoch"]), execution_index) or {}
        returned = (execution_at(program_name, return_epoch, execution_index) or {}) if return_epoch is not None else {}
        before_key = before.get("execution_key") or before.get("id") or ""
        after_key = after.get("execution_key") or after.get("id") or ""
        segment.update(
            subroutine_match=matched, boundary_review_required=review, boundary_evidence=evidence,
            pattern=segment["boundary_reason"] if context_change or mapping_state_change or visit_change else "subroutine_return_evidence" if matched else (
                "backward_then_return" if segment["return_observed"] else "backward_no_return_observed"
            ),
            execution_key_before=before_key, execution_key_after=after_key,
            execution_key_at_return=returned.get("execution_key") or returned.get("id") or "",
            execution_changed_at_boundary=before_key != after_key if before_key and after_key else "",
            execution_end_reason_before=before.get("end_reason", ""),
            execution_end_reason_after=after.get("end_reason", ""),
            execution_before_end_epoch=before.get("ended_epoch", ""),
            execution_after_start_epoch=after.get("started_epoch", ""),
            previous_source_file=segment["_previous_source_file"],
            source_context_confirmed=current_candidate is not None,
            boundary_line_data_missing=previous["last_line"] is None or segment["start_line"] is None,
        )
        segment.update(execution_transitions(
            program_name, int(previous["end_epoch"]), int(segment["start_epoch"]),
            int(return_epoch) if return_epoch is not None else int(search_end), execution_index,
        ))
        segment.update(classify_return(segment))
        events.append({
            "event": segment["pattern"], "epoch": segment["start_epoch"],
            "reset_from_line": segment["reset_from_line"], "reset_to_line": segment["reset_to_line"],
            "line_decreased_at_boundary": segment["line_decreased_at_boundary"],
            "program_visit_no": segment["program_visit_no"],
            "program_visit_changed_at_boundary": segment["program_visit_changed_at_boundary"],
            "visit_previous_program_name": segment["visit_previous_program_name"],
            "segment_run_seconds": segment["run_seconds"], "segment_cut_seconds": segment["cut_seconds"],
            "cycle_start_epoch": segment["start_epoch"], "boundary_evidence": evidence,
            "_segment": segment,
            **{field: segment[field] for field in PATTERN_FIELDS},
        })
    return provisional, events


def resolve_process(
    cycle: dict[str, object],
    candidates: list[dict[str, object]],
    program_name: str,
    execution_index: dict[str, list[dict]],
    ordered_execution_rows: list[dict],
    source_index: dict[str, list[tuple[str, str]]],
    metadata_cache: dict,
    nc_root: Path,
    execution_row: dict | None = None,
) -> tuple[str, str, str, str, str]:
    """Resolve a cycle process and exact NC source with shared matching evidence."""
    dominant_tool = max(cycle["tool_seconds"], key=cycle["tool_seconds"].get, default=0)
    if len(candidates) == 1:
        return (
            str(candidates[0]["process_folder"]),
            str(candidates[0]["source_file"]),
            "unique_filename",
            str(dominant_tool or ""),
            "unique NC filename",
        )

    candidate_pairs = [
        (str(candidate["process_folder"]), str(candidate["source_file"]))
        for candidate in candidates
    ]
    if execution_row is None:
        execution_row = process_mapping.find_execution_for_interval(
            program_name,
            int(cycle["start_epoch"]),
            int(cycle["end_epoch"]),
            execution_index,
        )
    if execution_row:
        process, source_file, method, evidence = process_mapping.resolve_execution_process(
            execution_row,
            candidate_pairs,
            ordered_execution_rows,
            source_index,
            metadata_cache,
            nc_root,
        )
        if process:
            return process, source_file, method, str(dominant_tool or ""), evidence

    matches = [candidate for candidate in candidates if dominant_tool in candidate["tool_calls"]]
    if len(matches) == 1:
        return (
            str(matches[0]["process_folder"]),
            str(matches[0]["source_file"]),
            "dominant_tool_fallback",
            str(dominant_tool),
            f"dominant_tool_no={dominant_tool}",
        )
    return "", "", "ambiguous", str(dominant_tool or ""), "execution metadata and context unresolved"


def write_csv(path: Path, rows: list[dict[str, object]], fields: list[str]) -> None:
    """Write only the selected CSV columns while retaining internal calculation fields."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=fields)
        writer.writeheader()
        writer.writerows({field: row.get(field, "") for field in fields} for row in rows)


def process_work_order(work_order: str) -> tuple[int, int, int]:
    """Detect and export cycle-level runtime summaries for one work order."""
    paths = get_dataset_paths(work_order)
    samples_path = paths.runtime_csv_root / "runtime_samples.csv"
    if OUTPUT_ROOT is None:
        raise RuntimeError("출력 폴더는 main()에서 지정해야 합니다")
    output_root = OUTPUT_ROOT / work_order
    index = nc_index(paths.nc_root)
    source_index = {
        file_name: [
            (str(candidate["process_folder"]), str(candidate["source_file"]))
            for candidate in candidates
        ]
        for file_name, candidates in index.items()
    }
    execution_index, ordered_execution_rows = process_mapping.build_execution_index(
        paths.runtime_csv_root / "runtime_program_executions.csv"
    )
    metadata_cache = {
        candidate["source_file"]: {"tool_nos": candidate["tool_calls"], "max_command_line": candidate["nc_last_line"]}
        for candidates in index.values() for candidate in candidates
    }
    mapping_cache = {}

    def context_for_sample(sample):
        """실행 시점 메타데이터로 NC 공정을 매칭하고 미확정 기록은 별도 문맥에 보존한다."""
        name = str(sample["program_name"])
        execution = execution_at(name, int(sample["epoch"]), execution_index)
        execution_key = (execution.get("execution_key") or execution.get("id")) if execution else None
        cache_key = (normalize_program(name), execution_key, sample["tool_no"])
        if cache_key not in mapping_cache:
            point = {"start_epoch": sample["epoch"], "end_epoch": sample["epoch"],
                     "tool_seconds": {sample["tool_no"]: 1.0} if sample["tool_no"] else {}}
            mapping_cache[cache_key] = resolve_process(
                point, index[sample["program_file"].casefold()], name, execution_index,
                ordered_execution_rows, source_index, metadata_cache, paths.nc_root,
                execution_row=execution,
            )
        mapping = mapping_cache[cache_key]
        context_id = mapping[1].casefold() if mapping[1] else "unresolved"
        return mapping, context_id

    provisional, states, source_run_seconds = detect_segments(samples_path, set(index), context_for_sample)
    cycle_rows: list[dict[str, object]] = []
    event_rows: list[dict[str, object]] = []

    for key, segments in provisional.items():
        meta = states[key]["meta"]
        candidates = index[meta["program_file"].casefold()]

        def candidate_for_cycle(cycle):
            """기존 공정 매칭으로 제어 흐름을 확인할 NC 파일을 선택한다."""
            source_file = cycle["_mapping"][1]
            return next((candidate for candidate in candidates if candidate["source_file"] == source_file), None)

        cycles, events = analyze_segments(segments, candidate_for_cycle, execution_index, str(meta["program_name"]))
        for cycle in cycles:
            process, source_file, method, dominant_tool, mapping_evidence = cycle["_mapping"]
            nc_candidate = next(
                (
                    candidate
                    for candidate in candidates
                    if candidate["source_file"] == source_file
                ),
                None,
            )
            nc_last_line = nc_candidate["nc_last_line"] if nc_candidate else None
            body_start_label = nc_candidate.get("body_start_label") if nc_candidate else None
            body_start_method = nc_candidate.get("body_start_method", "marker_not_found") if nc_candidate else "nc_unmapped"
            source_min = nc_candidate.get("nc_source_min_label") if nc_candidate else None
            source_max = nc_candidate.get("nc_source_max_label") if nc_candidate else None
            label_mismatch = source_min is not None and source_max is not None and (
                (cycle["start_line"] is not None and cycle["start_line"] < source_min)
                or (cycle["max_line"] is not None and cycle["max_line"] > source_max)
            )
            cycle_events = [
                event for event in events
                if event["_segment"] is cycle
            ]
            excluded_run_seconds = 0.0
            excluded_cut_seconds = 0.0
            # 패턴 탐색에서는 모든 임시 구간의 원본 시간을 차감 없이 보존한다.
            raw_run_seconds = float(cycle["run_seconds"])
            run_seconds = raw_run_seconds - excluded_run_seconds
            start_line = cycle["start_line"]
            last_line = cycle["last_line"]
            body_coverage = body_span_ratio(start_line, last_line, nc_last_line, body_start_label) if start_line is not None and last_line is not None else None
            completion = {
                "nc_end_remaining_lines": max(0, int(nc_last_line) - int(cycle["max_line"])) if nc_last_line is not None and cycle["max_line"] is not None else "",
                "body_span_95_met": body_coverage >= 0.95 if body_coverage is not None else "",
            }
            last_line_coverage_percent = (
                round(last_line / int(nc_last_line) * 100, 4)
                if nc_last_line and last_line is not None
                else ""
            )
            cycle_rows.append(
                {
                    "work_order": work_order,
                    "analysis_stage": "pattern_exploration",
                    "machine_id": meta.get("machine_id", ""),
                    "program_file": meta["program_file"],
                    "process_folder": process,
                    "program_id": f"{process}/{meta['program_file']}" if process else meta["program_file"],
                    "source_file": source_file,
                    "mapping_method": method,
                    "mapping_evidence": mapping_evidence,
                    "cycle_no": 0,
                    "start_epoch": cycle["start_epoch"],
                    "start_at_kst": epoch_to_kst(int(cycle["start_epoch"])),
                    "end_epoch": cycle["end_epoch"],
                    "end_at_kst": epoch_to_kst(int(cycle["end_epoch"])),
                    "wall_seconds": int(cycle["end_epoch"]) - int(cycle["start_epoch"]),
                    "raw_run_seconds": int(round(raw_run_seconds)),
                    "excluded_run_seconds": int(round(excluded_run_seconds)),
                    "run_seconds": int(round(run_seconds)),
                    "run_minutes": round(run_seconds / 60, 2),
                    "raw_cut_seconds": int(round(float(cycle["cut_seconds"]))),
                    "excluded_cut_seconds": int(round(excluded_cut_seconds)),
                    "cut_seconds": int(round(float(cycle["cut_seconds"]) - excluded_cut_seconds)),
                    "sample_count": cycle["sample_count"],
                    "invalid_line_sample_count": cycle["invalid_line_sample_count"],
                    "invalid_line_run_seconds": round(cycle["invalid_line_run_seconds"], 4),
                    "start_line": start_line,
                    "last_line": last_line,
                    "max_line": cycle["max_line"],
                    "nc_last_line": nc_last_line or "",
                    "nc_source_max_label": source_max if source_max is not None else "",
                    "nc_label_range_mismatch": label_mismatch,
                    "last_line_coverage_percent": last_line_coverage_percent,
                    "start_line_position_percent": round(start_line / int(nc_last_line) * 100, 4) if nc_last_line and start_line is not None else "",
                    "observed_line_span_percent": round((last_line - start_line) / int(nc_last_line) * 100, 4) if nc_last_line and start_line is not None and last_line is not None else "",
                    "body_start_label": body_start_label if body_start_label is not None else "",
                    "body_start_method": body_start_method,
                    "body_start_marker": nc_candidate.get("body_start_marker", "") if nc_candidate else "",
                    "body_observed_line_span_percent": round(body_coverage * 100, 4) if body_coverage is not None else "",
                    "dominant_tool_no": dominant_tool,
                    "boundary_reason": cycle["boundary_reason"],
                    "line_decreased_at_boundary": cycle["line_decreased_at_boundary"],
                    "program_visit_no": cycle["program_visit_no"],
                    "program_visit_changed_at_boundary": cycle["program_visit_changed_at_boundary"],
                    "visit_previous_program_name": cycle["visit_previous_program_name"],
                    "reset_from_line": cycle["reset_from_line"] if cycle["reset_from_line"] is not None else "",
                    "reset_to_line": cycle["reset_to_line"] if cycle["reset_to_line"] is not None else "",
                    "boundary_review_required": cycle["boundary_review_required"],
                    "boundary_evidence": cycle["boundary_evidence"],
                    **{field: cycle[field] for field in PATTERN_FIELDS},
                    **completion,
                }
            )
            for event in cycle_events:
                event_rows.append(
                    {
                        "work_order": work_order,
                        "machine_id": meta.get("machine_id", ""),
                        "program_file": meta["program_file"],
                        "process_folder": process,
                        "program_id": cycle_rows[-1]["program_id"],
                        "cycle_no": 0,
                        "event_time_kst": epoch_to_kst(int(event["epoch"])),
                        **event,
                        **completion,
                        "invalid_line_sample_count": cycle["invalid_line_sample_count"],
                        "invalid_line_run_seconds": round(cycle["invalid_line_run_seconds"], 4),
                        "_cycle_row": cycle_rows[-1],
                    }
                )

    cycle_rows.sort(key=lambda row: (str(row["program_id"]).casefold(), int(row["start_epoch"])))
    counts: dict[str, int] = defaultdict(int)
    for row in cycle_rows:
        counts[str(row["program_id"])] += 1
        row["cycle_no"] = counts[str(row["program_id"])]
    for event in event_rows:
        event["cycle_no"] = event.pop("_cycle_row")["cycle_no"]
    summary_rows = []
    for program_id in sorted(counts, key=str.casefold):
        rows = [row for row in cycle_rows if row["program_id"] == program_id]
        body_line_spans = [
            float(row["body_observed_line_span_percent"])
            for row in rows if row["body_observed_line_span_percent"] != ""
        ]
        summary_rows.append(
            {
                "work_order": work_order,
                "analysis_stage": "pattern_exploration",
                "program_id": program_id,
                "program_file": rows[0]["program_file"],
                "process_folder": rows[0]["process_folder"],
                "cycle_count": len(rows),
                "total_run_seconds": sum(int(row["run_seconds"]) for row in rows),
                "total_raw_run_seconds": sum(int(row["raw_run_seconds"]) for row in rows),
                "total_excluded_run_seconds": sum(int(row["excluded_run_seconds"]) for row in rows),
                "mean_cycle_run_minutes": round(sum(float(row["run_minutes"]) for row in rows) / len(rows), 2),
                "min_cycle_run_minutes": min(float(row["run_minutes"]) for row in rows),
                "max_cycle_run_minutes": max(float(row["run_minutes"]) for row in rows),
                "body_start_label": rows[0]["body_start_label"],
                "body_start_method": rows[0]["body_start_method"],
                "min_body_observed_line_span_percent": min(body_line_spans) if body_line_spans else "",
                "max_body_observed_line_span_percent": max(body_line_spans) if body_line_spans else "",
                "subroutine_evidence_count": sum(row["subroutine_match"] is True for row in rows),
                "return_observed_count": sum(row["return_observed"] is True for row in rows),
                "return_not_observed_count": sum(row["return_observed"] is False for row in rows),
                "label_mismatch_segment_count": sum(row["nc_label_range_mismatch"] for row in rows),
                "review_cycle_count": sum(row["boundary_review_required"] for row in rows),
                "same_execution_candidate_count": sum(row["candidate_decision"] == "same_execution_candidate" for row in rows),
                "new_execution_candidate_count": sum(row["candidate_decision"] == "new_execution_candidate" for row in rows),
                "candidate_review_count": sum(row["candidate_decision"] == "review_required" for row in rows),
                "fast_return_candidate_count": sum(row["fast_return_candidate"] is True for row in rows),
                "program_context_change_count": sum(row["boundary_reason"] == "program_context_change" for row in rows),
                "program_visit_change_count": sum(row["program_visit_changed_at_boundary"] for row in rows),
                "mapping_state_change_count": sum(row["boundary_reason"] == "mapping_state_change" for row in rows),
                "line_decrease_count": sum(row["line_decreased_at_boundary"] for row in rows),
                "unmapped_segment_count": sum(row["source_context_confirmed"] is False for row in rows),
                "invalid_line_sample_count": sum(row["invalid_line_sample_count"] for row in rows),
                "invalid_line_segment_count": sum(row["invalid_line_sample_count"] > 0 for row in rows),
                "invalid_line_run_seconds_total": round(sum(row["invalid_line_run_seconds"] for row in rows), 4),
                "return_not_observed_body_span_95_met_count": sum(
                    row["return_observed"] is False and row["body_span_95_met"] is True for row in rows
                ),
            }
        )

    cycle_run_seconds = sum(float(row["run_seconds"]) for row in cycle_rows)
    excluded_run_seconds = sum(float(row["excluded_run_seconds"]) for row in cycle_rows)
    if not cycle_rows:
        raise ValueError("검출된 회차가 없습니다")
    if abs(cycle_run_seconds + excluded_run_seconds - round(source_run_seconds)) > 1:
        raise ValueError(
            f"원본과 사용·제외 run_seconds 합계가 다릅니다: "
            f"source={source_run_seconds}, cycles={cycle_run_seconds}, excluded={excluded_run_seconds}"
        )

    cycle_right_fields = [
        "program_id", "mapping_method", "start_epoch", "end_epoch",
    ]
    cycle_excluded_fields = {
        "body_start_note", "mapping_evidence", "start_at_kst", "end_at_kst",
        "dominant_tool_no", "wall_seconds", "raw_cut_seconds", "excluded_cut_seconds", "cut_seconds",
    }
    cycle_fields = [
        field for field in cycle_rows[0]
        if field not in cycle_right_fields and field not in cycle_excluded_fields
    ] + cycle_right_fields
    event_fields = [
        "work_order", "machine_id", "program_file", "process_folder", "cycle_no", "event",
        "reset_from_line", "reset_to_line", "segment_run_seconds", "segment_cut_seconds",
        "line_decreased_at_boundary",
        "invalid_line_sample_count", "invalid_line_run_seconds",
        "program_visit_no", "program_visit_changed_at_boundary", "visit_previous_program_name",
        *PATTERN_FIELDS, "nc_end_remaining_lines", "body_span_95_met", "boundary_evidence", "program_id",
    ]
    summary_fields = [
        field for field in summary_rows[0]
        if field not in {"program_id", "body_start_label", "body_start_method"}
    ] + ["program_id"]
    write_csv(output_root / "program_cycle_details.csv", cycle_rows, cycle_fields)
    write_csv(output_root / "program_cycle_summary.csv", summary_rows, summary_fields)
    write_csv(output_root / "program_cycle_events.csv", event_rows, event_fields)
    print(
        f"[{work_order}] provisional_segments={len(cycle_rows)}, programs={len(summary_rows)}, "
        f"events={len(event_rows)}, run_seconds={int(round(cycle_run_seconds))}, "
        f"excluded_run_seconds={int(round(excluded_run_seconds))}, target_selection=deferred"
    )
    return len(cycle_rows), len(summary_rows), len(event_rows)


def main() -> None:
    """Run the archived experiment for the requested work orders."""
    global OUTPUT_ROOT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", nargs="+", help="처리할 작업번호. 생략하면 data 아래 전체 작업번호")
    parser.add_argument("--output-dir", type=Path, default=TARGET_TESTS_ROOT / "archive", help="결과 폴더의 상위 경로")
    args = parser.parse_args()
    if (FAST_RETURN_MAX_SECONDS < 0 or FAST_RETURN_MAX_DISTINCT_LINES < 1
            or not 0 < FAST_RETURN_MIN_JUMP_RATIO <= 1):
        raise ValueError("빠른 복귀 기준은 시간 >= 0, 관측 라인 수 >= 1, 점프 비율 0 < 값 <= 1이어야 합니다")
    print(
        f"빠른 복귀 초기 실험값: Run/경과 <= {FAST_RETURN_MAX_SECONDS:g}초, "
        f"앞쪽 관측 라인 <= {FAST_RETURN_MAX_DISTINCT_LINES}, "
        f"점프/후퇴 폭 >= {FAST_RETURN_MIN_JUMP_RATIO:g}; 후보 판정만 수행",
        flush=True,
    )
    OUTPUT_ROOT = args.output_dir.resolve() / f"nc_cycle_trial_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}"
    print(f"결과 저장 위치: {OUTPUT_ROOT}", flush=True)
    processed = 0
    datasets = [WORK_ROOT / "data" / name for name in args.dataset] if args.dataset else sorted((WORK_ROOT / "data").iterdir())
    for data_root in datasets:
        if not data_root.is_dir():
            continue
        paths = get_dataset_paths(data_root.name)
        samples_path = paths.runtime_csv_root / "runtime_samples.csv"
        if not samples_path.is_file() or not paths.nc_root.is_dir():
            continue
        print(f"[{processed + 1}/{len(datasets)}] {data_root.name} 처리 시작", flush=True)
        process_work_order(data_root.name)
        processed += 1
    if not processed:
        raise FileNotFoundError("runtime_samples.csv와 nc data가 있는 작업번호가 없습니다")
    print(f"processed_work_orders={processed}")


if __name__ == "__main__":
    main()
