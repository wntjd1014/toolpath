"""IGS 등급을 이용해 연속 Bell 구간시간의 보정 성능을 비교한다.

실행: python -B "D:\toolpath\code\06_bell\compare_bell_window_grade_calibration.py"
중간 결과: bell/test/bell_window_grade_calibration_v06/programs/<작업번호>/
최종 결과: 같은 폴더의 evaluation_summary.csv, evaluation_predictions.csv
제외 내역: skipped_programs.csv

각 프로그램의 추적 결과를 중간 저장하며 같은 명령을 재실행하면 이어서 처리한다.
입력 또는 계산 코드가 바뀐 기존 중간 결과는 재사용하지 않고 오류를 표시한다.
등급별 계수는 IGS 샘플 거리 비율을 사용하며 전체 NC 등급을 뜻하지 않는다.
"""

import argparse
import bisect
import csv
import hashlib
import json
import math
import os
import re
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

import estimate_bell_time as bell
import trace_3210_continuous_windows as trace
from compare_bell_continuous_savings_calibration import ROOT, WORK_ORDERS


GRADES = ("normal", "moderate", "strong", "severe", "rapid")
COLORS = {4: "normal", 7: "moderate", 5: "strong", 6: "severe", 2: "rapid"}
FIELDS = (
    "work_order", "program_id", "cycle_no", "start_label", "end_label", "actual_seconds",
    "bell_seconds", "sample_count", "igs_points_total", "igs_points_excluded",
    "igs_ambiguous_candidates", "igs_coordinate_mode", "igs_raw_matches", "igs_rotated_matches",
    *(f"{grade}_distance_ratio" for grade in GRADES),
)
SKIP_FIELDS = ("work_order", "program_id", "reason", "detail", "candidate_windows", "comparable_windows")


class ProgramMatchError(ValueError):
    """한 프로그램에 국한된 매칭 실패를 나타낸다."""

    def __init__(self, reason, detail):
        """제외 사유 코드와 상세 내용을 보관한다."""
        super().__init__(detail)
        self.reason = reason

def key(value):
    """FORCE 접두어를 제거해 데이터 간 프로그램 ID를 비교한다."""
    value = bell.normalize_id(value).replace("\\", "/")
    return value[6:] if value.casefold().startswith("force/") else value


def digest(path):
    """파일의 SHA-256 해시를 반환한다."""
    hasher = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def read_rows(path):
    """CSV 파일을 사전 목록으로 읽는다."""
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_rows(path, rows, fields):
    """CSV를 임시 파일에 쓴 후 결과 파일로 교체한다."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, path)


def igs_points(path):
    """IGS의 점과 색상을 파일에 기록된 순서대로 읽는다."""
    colors, points = {}, []
    with path.open(encoding="ascii", errors="replace") as stream:
        for line in stream:
            if len(line) < 80:
                continue
            if line[72] == "D":
                number = int(line[73:80])
                if number % 2 == 0:
                    colors[number - 1] = int(line[16:24].strip() or 0)
            elif line[72] == "P" and line[:64].strip().startswith("116,"):
                point = tuple(round(float(value), 4) for value in line[:64].strip().split(",")[1:4])
                points.append((point, colors.get(int(line[64:72]))))
    return points


def plane_events(events_path):
    """NC 이벤트에서 SPA 또는 SPB 단축 작업평면을 읽는다."""
    changes = []
    pattern = re.compile(r"\bSP([ABC])\s*([+-]?(?:\d+(?:\.\d*)?|\.\d+))", re.I)
    for row in read_rows(events_path):
        if (row.get("event_type") or "").upper() != "PLANE":
            continue
        body = (row.get("raw_text") or "").split(";", 1)[0].upper()
        plane = None
        if re.search(r"\bPLANE\s+RESET\b", body):
            plane = ("A", 0.0)
        elif re.search(r"\bPLANE\s+SPATIAL\b", body):
            angles = {axis.upper(): float(value) for axis, value in pattern.findall(body)}
            # shortcut: 복합 회전과 SPC의 변환은 생략한다. IGS 회전 규칙이 확인되면 확장한다.
            if set(angles) == {"A", "B", "C"} and angles["C"] == 0:
                if angles["B"] == 0:
                    plane = ("A", angles["A"])
                elif angles["A"] == 0:
                    plane = ("B", angles["B"])
        changes.append((int(row["line_no"]), plane))
    return sorted(changes)


def rotate_plane(point, plane):
    """SPA는 X축, SPB는 Y축 기준으로 좌표를 회전한다."""
    x, y, z = point
    axis, angle = plane
    radians = math.radians(angle)
    cosine, sine = math.cos(radians), math.sin(radians)
    if axis == "B":
        rotated = (cosine * x + sine * z, y, -sine * x + cosine * z)
    else:
        rotated = (x, cosine * y - sine * z, sine * y + cosine * z)
    return tuple(round(value, 4) for value in rotated)


def match_igs_samples(points, blocks, events_path):
    """프로그램별로 원본 좌표와 회전 좌표의 유일한 순서 일치 샘플 수를 비교한다."""
    candidates = defaultdict(list)
    for index, (first, second) in enumerate(zip(points, points[1:])):
        if first[1] == second[1] and first[1] in COLORS:
            candidates[(first[0], second[0])].append(index)
    raw_hits, rotated_hits = defaultdict(list), defaultdict(list)
    changes = plane_events(events_path)
    change_index = 0
    plane = ("A", 0.0)
    with blocks.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            try:
                start = tuple(round(float(row["prev_" + axis]), 4) for axis in "xyz")
                end = tuple(round(float(row[axis]), 4) for axis in "xyz")
                label = int(row["nc_label"])
                line_no = int(row["line_no"])
            except (ValueError, TypeError):
                continue
            while change_index < len(changes) and changes[change_index][0] <= line_no:
                plane = changes[change_index][1]
                change_index += 1
            frame = (row.get("coordinate_frame_id") or "").upper()
            if not frame.startswith(("M", "W")) or start == end:
                continue
            raw_edge = (start, end)
            rotated_edge = None
            if frame.startswith("M") or (plane is not None and plane[1] == 0):
                rotated_edge = raw_edge
            elif plane is not None:
                rotated_edge = (rotate_plane(start, plane), rotate_plane(end, plane))
            if raw_edge not in candidates and rotated_edge not in candidates:
                continue
            hit = (line_no, label, math.dist(start, end))
            if raw_edge in candidates:
                raw_hits[raw_edge].append(hit)
            if rotated_edge in candidates:
                rotated_hits[rotated_edge].append(hit)

    raw, raw_ambiguous = ordered_igs_matches(points, candidates, raw_hits)
    rotated, rotated_ambiguous = ordered_igs_matches(points, candidates, rotated_hits)
    if not raw and not rotated:
        mode, accepted, ambiguous = "unmatched", {}, raw_ambiguous | rotated_ambiguous
    elif len(raw) == len(rotated) and raw != rotated:
        mode = "ambiguous"
        accepted = {index: hit for index, hit in raw.items() if rotated.get(index) == hit}
        ambiguous = (raw_ambiguous | rotated_ambiguous | raw.keys() | rotated.keys()) - accepted.keys()
    elif len(raw) >= len(rotated):
        mode, accepted, ambiguous = "raw", raw, raw_ambiguous
    else:
        mode, accepted, ambiguous = "rotated", rotated, rotated_ambiguous
    assert len(accepted) * 2 <= len(points)
    samples = sorted((hit[1], hit[2], hit[3]) for hit in accepted.values())
    return samples, {
        "igs_points_total": len(points),
        "igs_points_excluded": len(points) - 2 * len(accepted),
        "igs_ambiguous_candidates": len(ambiguous),
        "igs_coordinate_mode": mode,
        "igs_raw_matches": len(raw),
        "igs_rotated_matches": len(rotated),
    }


def ordered_igs_matches(points, candidates, hits):
    """두 점이 유일하게 매칭되고 NC 진행 순서가 맞는 후보만 반환한다."""
    possible = {}
    ambiguous = set()
    for edge, indices in candidates.items():
        matches = hits.get(edge, [])
        if len(matches) != 1 or len(indices) != 1:
            if matches:
                ambiguous.update(indices)
            continue
        index = indices[0]
        line_no, label, distance = matches[0]
        if distance > 0:
            possible[index] = (line_no, label, points[index][1], distance)

    # 한 점을 공유하는 복수 후보는 어느 구간인지 확정할 수 없다.
    for index in possible:
        if index + 1 in possible:
            ambiguous.update((index, index + 1))
    ordered = [(index, value[0]) for index, value in sorted(possible.items()) if index not in ambiguous]
    previous_max = -math.inf
    for index, line in ordered:
        if line <= previous_max:
            ambiguous.add(index)
        previous_max = max(previous_max, line)
    following_min = math.inf
    for index, line in reversed(ordered):
        if line >= following_min:
            ambiguous.add(index)
        following_min = min(following_min, line)
    return {index: hit for index, hit in possible.items() if index not in ambiguous}, ambiguous


def index_records(job):
    """작업번호의 가감속 요약을 프로그램 ID로 색인한다."""
    folder = ROOT / "data" / job / "가감속 계산 data"
    files = list(folder.rglob("compact_results.json"))
    if len(files) != 1:
        raise ValueError(f"{job}: compact_results.json 개수 {len(files)}")
    records = json.loads(files[0].read_text(encoding="utf-8-sig"))["records"]
    result = {}
    for row in records:
        name = str(row.get("source_relative_path") or "").replace("\\", "/")
        ident = key(name)
        if not ident or ident in result:
            raise ValueError(f"{job}: 중복 또는 누락 프로그램 ID: {name}")
        result[ident] = row
    return files[0], result


def find_source(job, record):
    """가감속 기록과 원본 NC 및 IGS 파일 경로를 확인한다."""
    raw = str(record["source_relative_path"]).replace("\\", "/")
    clean = raw[6:] if raw.casefold().startswith("force/") else raw
    if Path(raw).is_absolute() or ".." in Path(raw).parts:
        raise ValueError(f"잘못된 NC 경로: {raw}")
    base = ROOT / "data" / job
    candidates = {base / "nc data" / raw, base / "nc data" / clean}
    matches = [path for path in candidates if path.is_file()]
    if len(matches) != 1 or not record.get("nc_sha256") or digest(matches[0]).casefold() != record["nc_sha256"].casefold():
        raise ProgramMatchError("nc_source_mismatch", f"{job}/{raw}: 원본 NC 경로 또는 해시를 확인할 수 없습니다.")
    relative = Path(raw)
    folder = relative.parent / relative.stem
    igs_candidates = list((base / "가감속 계산 data").glob(f"*/파일별/{folder.as_posix()}/toolpath_colored_compact.igs"))
    if len(igs_candidates) != 1:
        raise ProgramMatchError("igs_path_unresolved", f"{job}/{raw}: IGS 파일 개수 {len(igs_candidates)}")
    return matches[0], igs_candidates[0]


def find_bell_blocks(run, program, windows):
    """실측 구간의 원래 프로그램 경로를 우선 사용해 Bell 경계 파일을 찾는다."""
    folder = run / "estimate" / "match_blocks"
    logged = {row["program_id"].strip().replace("\\", "/") for row in windows}
    if len(logged) == 1:
        path = folder / (next(iter(logged)) + "_bell_blocks.csv")
        if path.is_file():
            return path
        path = folder / (program + "_bell_blocks.csv")
        if path.is_file():
            return path
    raise ProgramMatchError("bell_blocks_unresolved", f"Bell 경계 파일을 찾을 수 없습니다. 실측 경로 {sorted(logged)}, 파싱 경로 {program}")


def calculate_program(job, program, blocks, igs, events_path, base_path, windows, saved):
    """프로그램 전체 경로를 추적하고 실측 구간별 등급 거리 비율을 계산한다."""
    samples, match_stats = match_igs_samples(igs_points(igs), blocks, events_path)
    print(f"{job}/{program}: IGS 좌표 {match_stats['igs_coordinate_mode']}, "
          f"원본 {match_stats['igs_raw_matches']}개, 회전 {match_stats['igs_rotated_matches']}개 매칭, "
          f"점 {match_stats['igs_points_total']}개 중 {match_stats['igs_points_excluded']}개 제외, "
          f"모호 후보 {match_stats['igs_ambiguous_candidates']}개", flush=True)
    if not samples:
        raise ProgramMatchError(
            "igs_samples_unmatched",
            f"유일하게 매칭된 IGS 구간이 없습니다. {match_stats}",
        )

    sample_labels = [sample[0] for sample in samples]
    selections = []
    for window in windows:
        start, end = int(window["start_label"]), int(window["end_label"])
        first = bisect.bisect_right(sample_labels, start)
        last = bisect.bisect_right(sample_labels, end)
        if first < last:
            selections.append((window, start, end, first, last))
    if not selections:
        raise ProgramMatchError(
            "igs_samples_outside_windows",
            f"실측 비교 구간에 포함된 IGS 샘플이 없습니다. {match_stats}",
        )

    events, _, _ = bell.read_events(events_path)
    _, moves, _, _ = bell.read_segments(blocks, events, 0.0, keep_blocks=True)
    labels = {label for _, start, end, _, _ in selections for label in (start, end)}
    endpoints, found = {}, set()
    for index, move in enumerate(moves):
        position = 0.0
        for _, raw_label, distance in move.blocks:
            position += distance
            label = bell.telemetry_label(raw_label)
            if label in labels:
                if label in found:
                    raise ProgramMatchError("duplicate_nc_boundary", f"중복 NC 경계 {label}")
                found.add(label)
                endpoints.setdefault(index, []).append((label, position))
    if found != labels:
        raise ProgramMatchError("missing_nc_boundary", f"누락 NC 경계 {sorted(labels - found)[:10]}")
    times, _, total, carried = trace.trace(moves, endpoints, program, 0, 0, 0)
    if (len(moves) != int(saved["planned_segments"]) or carried != int(saved["carried_acceleration_boundaries"])
            or not math.isclose(total, float(saved["continuous_xyz_minutes"]) * 60, abs_tol=0.0001, rel_tol=0)):
        raise ProgramMatchError("continuous_bell_mismatch", "저장된 연속 Bell 결과와 일치하지 않습니다.")
    base = {int(row["nc_label"]): float(row["cumulative_seconds"]) for row in read_rows(base_path)
            if row["nc_label"].isdigit() and int(row["nc_label"]) in labels}
    if set(base) != labels or any(not math.isclose(times[label][0], base[label], abs_tol=0.0001, rel_tol=0) for label in labels):
        raise ProgramMatchError("bell_boundary_mismatch", "저장된 Bell 경계와 일치하지 않습니다.")

    result = []
    for window, start, end, first, last in selections:
        selected = samples[first:last]
        distance = math.fsum(item[2] for item in selected)
        actual = float(window["actual_run_seconds"])
        predicted = times[end][1] - times[start][1]
        if not (math.isfinite(actual) and math.isfinite(predicted) and actual > 0 and predicted > 0):
            raise ProgramMatchError("invalid_window_time", f"NC 구간 {start}–{end}의 실측 또는 예측시간이 유효하지 않습니다.")
        distances = {grade: math.fsum(item[2] for item in selected if COLORS[item[1]] == grade) for grade in GRADES}
        result.append({"work_order": job, "program_id": program, "cycle_no": window["cycle_no"],
                       "start_label": start, "end_label": end, "actual_seconds": actual,
                       "bell_seconds": predicted, "sample_count": len(selected), **match_stats,
                       **{f"{grade}_distance_ratio": distances[grade] / distance for grade in GRADES}})
    return result


def evaluate(rows, group_field):
    """프로그램 또는 작업번호 하나를 제외해 두 보정모델을 적합한다."""
    groups = defaultdict(list)
    for row in rows:
        group = (row["work_order"], row["program_id"]) if group_field == "program" else (row["work_order"],)
        groups[group].append(row)
    if len(groups) < 2:
        raise ValueError(f"{group_field}: 교차검증에 두 그룹 이상 필요")
    predictions, coefficients = [], []
    for group, test in groups.items():
        train = [row for other, items in groups.items() if other != group for row in items]
        base = np.array([float(row["bell_seconds"]) for row in train])
        actual = np.array([float(row["actual_seconds"]) for row in train])
        shares = np.array([[float(row[f"{grade}_distance_ratio"]) for grade in GRADES] for row in train])
        single = float(base @ actual / (base @ base))
        beta, _, rank, _ = np.linalg.lstsq(base[:, None] * shares, actual, rcond=None)
        if rank != len(GRADES):
            raise ValueError(f"{group_field}/{group}: 등급별 계수를 유일하게 추정할 수 없습니다 (rank={rank}).")
        coefficients.append({"split": group_field, "holdout": "/".join(group), "single_coefficient": single,
                             **{f"{grade}_coefficient": float(value) for grade, value in zip(GRADES, beta)}})
        for row in test:
            value = float(row["bell_seconds"])
            vector = np.array([float(row[f"{grade}_distance_ratio"]) for grade in GRADES])
            predictions.append({**row, "split": group_field, "holdout": "/".join(group),
                                "single_seconds": value * single, "grades_seconds": value * float(vector @ beta)})
    return predictions, coefficients


def summarize(predictions):
    """검증 방식·작업번호·프로그램별 WAPE와 편향을 계산한다."""
    buckets = defaultdict(list)
    for row in predictions:
        for scope, ident in (("all", "ALL"), ("work_order", row["work_order"]),
                             ("program", row["work_order"] + "/" + row["program_id"])):
            buckets[(row["split"], scope, ident)].append(row)
    result = []
    for (split, scope, ident), items in sorted(buckets.items()):
        actual = math.fsum(float(row["actual_seconds"]) for row in items)
        for model in ("bell_seconds", "single_seconds", "grades_seconds"):
            errors = [float(row[model]) - float(row["actual_seconds"]) for row in items]
            result.append({"split": split, "scope": scope, "group": ident, "windows": len(items),
                           "actual_seconds": actual, "model": model,
                           "wape_pct": 100 * math.fsum(abs(e) for e in errors) / actual,
                           "signed_error_pct": 100 * math.fsum(errors) / actual,
                           "mae_seconds": math.fsum(abs(e) for e in errors) / len(items),
                           "nonpositive_predictions": sum(float(row[model]) <= 0 for row in items)})
    return result


def skipped_program(job, program, reason, detail, windows):
    """평가에서 제외한 프로그램의 사유와 실측 구간 수를 정리한다."""
    return {
        "work_order": job, "program_id": program, "reason": reason, "detail": detail,
        "candidate_windows": len(windows), "comparable_windows": 0,
    }


def main():
    """프로그램별 추적을 저장하고 두 수준의 교차검증 결과를 출력한다."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "bell/test/bell_window_grade_calibration_v06")
    parser.add_argument("--work-order", nargs="+", choices=WORK_ORDERS, default=WORK_ORDERS)
    args = parser.parse_args()
    output = args.output_dir
    code_files = (Path(__file__), Path(bell.__file__), Path(trace.__file__), ROOT / "code/06_bell/estimate_bell_continuous_job.py")
    code_hashes = {str(path): digest(path) for path in code_files}
    tasks, skipped = [], []
    skipped_path = output / "skipped_programs.csv"
    for job in args.work_order:
        run = ROOT / "bell/test/bell_corner_supplier_v06/corner_1.0" / job / "run_001"
        windows_path = run / "telemetry/bell_runtime_windows.csv"
        saved_path = ROOT / "bell/test/bell_continuous" / f"bell_continuous_{job}_v06" / "program_comparison.csv"
        bell_settings = json.loads((run / "estimate/bell_settings.json").read_text(encoding="utf-8-sig"))
        if any(bell_settings[name] != 1.0 for name in ("acceleration_scale", "jerk_scale", "corner_speed_scale")) or bell_settings.get("feed_override_percent", 100) != 100:
            raise ValueError(f"{job}: Bell 기준 설정이 다릅니다.")
        programs = bell.find_programs(ROOT / "analysis" / job / "nc data")
        _, records = index_records(job)
        saved = {key(row["program_id"]): row for row in read_rows(saved_path) if row["status"] == "matched"}
        grouped = defaultdict(list)
        for row in read_rows(windows_path):
            if row["status"] == "matched":
                grouped[key(row["program_id"])].append(row)
        normalized_programs = {}
        for raw, path in programs.values():
            ident = key(raw)
            if ident in normalized_programs:
                raise ValueError(f"{job}: FORCE 정규화 후 중복: {raw}")
            normalized_programs[ident] = (raw, path)
        for ident, windows in grouped.items():
            program = windows[0]["program_id"]
            if ident not in saved:
                reason, detail = "missing_continuous_result", "매칭된 연속 Bell 결과가 없습니다."
            elif ident not in normalized_programs:
                reason, detail = "missing_parsed_nc", "NC 파싱 파일이 없습니다."
            elif ident not in records:
                reason, detail = "missing_igs_record", "가감속 계산 기록이 없습니다."
            elif records[ident].get("status") != "success":
                reason = "igs_analysis_failed"
                detail = records[ident].get("error") or "가감속 계산 성공 기록이 없습니다."
            else:
                tasks.append((job, normalized_programs[ident], records[ident], windows, saved[ident], run, windows_path, saved_path))
                continue
            skipped.append(skipped_program(job, program, reason, detail, windows))
    write_rows(skipped_path, skipped, SKIP_FIELDS)
    if not tasks:
        raise ValueError(f"비교 가능한 프로그램이 없습니다. 제외 내역: {skipped_path}")
    print(f"대상 프로그램: {len(tasks)}개", flush=True)
    all_rows = []
    for index, (job, (program, blocks), record, windows, saved, run, windows_path, saved_path) in enumerate(tasks, 1):
        start = time.monotonic()
        folder = output / "programs" / job
        filename = hashlib.sha256(program.encode("utf-8")).hexdigest()[:20]
        result_path, meta_path = folder / (filename + ".csv"), folder / (filename + ".json")
        try:
            nc, igs = find_source(job, record)
            events = blocks.with_name(blocks.name.removesuffix(bell.BLOCK_SUFFIX) + "_nc_events.csv")
            match_path = find_bell_blocks(run, program, windows)
            if not events.is_file():
                raise ProgramMatchError("missing_nc_events", f"NC 이벤트 파일이 없습니다. {events}")
            signature = {"work_order": job, "program_id": program, "code": code_hashes,
                         "inputs": {str(path): digest(path) for path in (nc, igs, blocks, events, windows_path, saved_path, match_path)}}
            if result_path.exists() or meta_path.exists():
                if not result_path.exists() or not meta_path.exists() or json.loads(meta_path.read_text(encoding="utf-8")) != signature:
                    raise ValueError(f"중간 결과가 불완전하거나 입력이 변경됐습니다: {result_path}")
                rows = read_rows(result_path)
                status = "재사용"
            else:
                print(f"[{index}/{len(tasks)}] {job}/{program} 계산 중", flush=True)
                rows = calculate_program(job, program, blocks, igs, events, match_path, windows, saved)
                write_rows(result_path, rows, FIELDS)
                meta_path.write_text(json.dumps(signature, ensure_ascii=False, indent=2), encoding="utf-8")
                status = "저장"
        except ProgramMatchError as error:
            skipped.append(skipped_program(job, program, error.reason, str(error), windows))
            write_rows(skipped_path, skipped, SKIP_FIELDS)
            print(f"[{index}/{len(tasks)}] {job}/{program}: 제외 ({error.reason}) {error}", flush=True)
            continue
        all_rows.extend(rows)
        print(f"[{index}/{len(tasks)}] {job}/{program}: {status}, {len(rows)}구간, {time.monotonic()-start:.1f}초", flush=True)
    if not all_rows:
        raise ValueError(f"평가 가능한 구간이 없습니다. 제외 내역: {skipped_path}")
    predictions, coefficients = [], []
    for split in ("program", "work_order"):
        current, fitted = evaluate(all_rows, split)
        predictions.extend(current)
        coefficients.extend(fitted)
    summary = summarize(predictions)
    write_rows(output / "evaluation_predictions.csv", predictions, tuple(predictions[0]))
    write_rows(output / "evaluation_summary.csv", summary, tuple(summary[0]))
    write_rows(output / "fold_coefficients.csv", coefficients, tuple(coefficients[0]))
    print(f"완료: {output} (제외 프로그램 {len(skipped)}개)")


if __name__ == "__main__":
    main()
