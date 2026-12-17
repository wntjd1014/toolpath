r"""작업번호별 Bell 상세 결과를 선정된 실측 가공 회차와 비교한다.

사용 예
python code/06_bell/compare_bell_telemetry.py --work-order 26M2270D_F03 --bell-run analysis/bell_test/26M2270D_F03/run_001
--data-root로 작업번호 폴더들이 있는 원본 데이터 경로를 직접 지정할 수 있다.
테스트 결과 통합: python code/06_bell/compare_bell_telemetry.py --bundle-root /path/to/bell_corner_v06_XXXXXX
"""

import argparse
import csv
from collections import Counter, defaultdict
from contextlib import ExitStack
from dataclasses import dataclass, field
from io import TextIOWrapper
from itertools import groupby, pairwise
import math
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile


DETAIL_SUFFIX = "_bell_blocks.csv"
MATCH_BLOCK_DIR = "match_blocks"
MATCH_BLOCK_FIELDS = ("nc_label", "cumulative_seconds", "entry_mm_s", "exit_mm_s", "peak_mm_s")
TELEMETRY_OUTPUTS = ("bell_runtime_windows.csv", "bell_telemetry_match.csv", "bell_match_summary.csv")
BUNDLE_FILES = (
    "estimate/bell_statistics.csv", "estimate/program_comparison.csv",
    "telemetry/bell_runtime_windows.csv", "telemetry/bell_match_summary.csv",
)
WINDOW_FIELDS = (
    "work_order", "program_id", "cycle_no", "start_label", "end_label",
    "start_epoch", "end_epoch", "actual_run_seconds", "bell_seconds",
    "error_seconds", "cumulative_error_seconds", "status",
    "start_epoch_first_label", "end_epoch_first_label",
)
TELEMETRY_FIELDS = (
    "work_order", "program_id", "cycle_no", "machine_id", "epoch", "nc_label",
    "actual_feed_mm_min", "target_feed_mm_min", "override_feed_percent",
    "bell_entry_mm_min", "bell_exit_mm_min", "bell_peak_mm_min", "status",
)
SUMMARY_FIELDS = (
    "work_order", "scope", "program_id", "status", "target_seconds",
    "runtime_logged_seconds", "compared_actual_seconds", "uncompared_logged_seconds",
    "logged_minus_target_seconds", "compared_to_target_pct", "compared_bell_seconds",
    "error_seconds", "error_pct", "matched_telemetry_samples", "telemetry_samples",
    "telemetry_match_pct", "window_status_counts", "telemetry_status_counts",
)


@dataclass
class Program:
    """프로그램 단위 비교 결과를 집계한다."""

    name: str
    target: float | None = None
    status: str = "matched"
    logged: float = 0.0
    actual: float = 0.0
    bell: float = 0.0
    windows: Counter = field(default_factory=Counter)
    telemetry: Counter = field(default_factory=Counter)


@dataclass
class Cycle:
    """선정 회차의 시간 범위와 실측 샘플을 보관한다."""

    program: Program
    number: str
    start: int
    end: int
    first_label: int
    last_label: int
    runtime: list = field(default_factory=list)
    telemetry: list = field(default_factory=list)


def rows(path, *fields):
    """필수 열을 확인한 뒤 CSV 행을 순서대로 읽는다."""
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if missing := set(fields) - set(reader.fieldnames or ()):
            raise ValueError(f"{path}: 필수 열 누락 {sorted(missing)}")
        yield from reader


def key(value):
    """프로그램 경로를 대소문자와 구분자 차이 없이 비교한다."""
    return "/".join(part.strip() for part in value.replace("\\", "/").split("/") if part.strip()).casefold()


def label(value):
    """정수 NC 라벨을 읽고 확인할 수 없는 값은 비워 둔다."""
    try:
        number = int(value)
    except (TypeError, ValueError):
        return None
    return number if number >= 0 else None


def number(value):
    """누락값과 비유한 값을 비워 둔다."""
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def resolve_log_dir(data_root, job):
    """작업번호 아래의 가동 로그와 이송 로그가 함께 있는 위치를 찾는다."""
    source = data_root / job / "시계열 data" / "가공"
    candidates = [
        p.parent for p in source.rglob("runtime_samples.csv")
        if (p.parent / "machining_telemetry.csv").is_file()
    ]
    if len(candidates) != 1:
        raise ValueError(f"{source}: 실측 CSV 쌍 {len(candidates)}개 발견. 로그 위치를 확인하세요.")
    return candidates[0]


def find_inputs(args):
    """프로젝트 설정을 기본값으로 삼고 실제 입력 경로를 결정한다."""
    root, job = args.project_root, args.work_order
    log_dir = args.log_dir or resolve_log_dir(args.data_root or root / "data", job)
    analysis = root / "analysis"
    review = args.review or analysis / "targets" / "review" / f"target_review_{job}.csv"
    cycles = analysis / job / "validation" / "program_cycle_details.csv"
    return log_dir, review, cycles


def read_bell_paths(bell_run):
    """Bell 상세 경로에서 공정이 포함된 프로그램 ID를 찾는다."""
    estimate = bell_run / "estimate"
    base = estimate if estimate.is_dir() else bell_run
    folder = base / MATCH_BLOCK_DIR
    if not folder.is_dir():
        folder = base / "block_details"
    result = {}
    for path in sorted(folder.rglob(f"*{DETAIL_SUFFIX}")):
        name = path.relative_to(folder).as_posix().removesuffix(DETAIL_SUFFIX)
        if key(name) in result:
            raise ValueError(f"Bell 상세 프로그램 ID 중복: {name}")
        result[key(name)] = (name, path)
    if not result:
        raise ValueError(f"{folder}: 비교 입력이 없습니다. Bell 실행에 --write-match-blocks 또는 --write-block-details를 사용하세요.")
    return result


def read_selection(job, review_path, cycle_path, bell_paths):
    """선정 회차를 공정별 프로그램과 연결하고 누락 상태를 기록한다."""
    programs = {k: Program(name, status="no_selected_cycle") for k, (name, _) in bell_paths.items()}
    details = {}
    for row in rows(cycle_path, "work_order", "program_id", "cycle_no", "start_epoch",
                    "end_epoch", "start_line", "last_line"):
        if row["work_order"].strip() == job:
            cycle_key = (key(row["program_id"]), row["cycle_no"].strip())
            if cycle_key in details:
                raise ValueError(f"실측 회차 중복: {cycle_key}")
            details[cycle_key] = row
    by_file = defaultdict(list)
    selected = set()
    for row in rows(review_path, "work_order", "program_id", "status", "selected_cycles", "target_run_seconds"):
        if row["work_order"].strip() != job or row["status"].strip() != "selected":
            continue
        k = key(row["program_id"])
        if k in selected:
            raise ValueError(f"선정 프로그램 중복: {k}")
        selected.add(k)
        program = programs.setdefault(k, Program(row["program_id"].strip()))
        program.target = float(row["target_run_seconds"])
        if k not in bell_paths:
            program.status = "missing_bell_detail"
            continue
        ids = [v.strip() for v in row["selected_cycles"].split("|") if v.strip()]
        if (not ids or len(ids) != len(set(ids)) or any((k, v) not in details for v in ids)):
            program.status = "missing_or_duplicate_cycle_detail"
            continue
        cycles = []
        for v in ids:
            detail = details[k, v]
            start, end = int(detail["start_epoch"]), int(detail["end_epoch"])
            first, last = label(detail["start_line"]), label(detail["last_line"])
            if start > end or first is None or last is None:
                break
            cycles.append(Cycle(program, v, start, end, first, last))
        if len(cycles) != len(ids):
            program.status = "invalid_cycle_bounds"
            continue
        program.status = "matched"
        by_file[k.rsplit("/", 1)[-1]].extend(cycles)
    if not selected:
        raise ValueError(f"{review_path}: {job}의 선정 회차가 없습니다.")
    return programs, by_file


def iter_cycle_samples(log_dir, job, by_file, *, include_ambiguous=False):
    """선정 회차의 샘플을 반환하고 일반 비교에서는 중복 후보를 집계한다."""
    specs = (
        ("runtime_samples.csv", "program_name", "runtime", ("program_line", "run_seconds_inc", "delta_seconds")),
        ("machining_telemetry.csv", "program_no", "telemetry",
         ("program_lines", "feed_rate", "feed_rate_target", "override_feed")),
    )
    for file_name, program_field, output_field, extra in specs:
        for row in rows(log_dir / file_name, "id", "machine_id", "epoch", "work_order_no", program_field, *extra):
            name = key(row[program_field]).rsplit("/", 1)[-1]
            if name not in by_file or row["work_order_no"].strip() != job:
                continue
            epoch = int(row["epoch"])
            matches = [cycle for cycle in by_file[name] if cycle.start <= epoch <= cycle.end]
            if include_ambiguous or len(matches) == 1:
                for cycle in matches:
                    yield cycle, output_field, row
            elif matches:
                for cycle in matches:
                    counts = cycle.program.telemetry if output_field == "telemetry" else cycle.program.windows
                    counts[f"ambiguous_{output_field}_sample"] += 1


def collect_match_labels(log_dir, job, by_file):
    """구간 경계나 속도 매칭에 쓰일 수 있는 라벨을 프로그램별로 모은다."""
    labels = defaultdict(set)
    # 계산 실패 프로그램이 빠지면 비교 단계에서 중복 후보가 하나로 좁혀질 수 있다.
    for cycle, kind, row in iter_cycle_samples(log_dir, job, by_file, include_ambiguous=True):
        field = "program_line" if kind == "runtime" else "program_lines"
        if (n := label(row[field])) is not None:
            labels[key(cycle.program.name)].add(n)
    return labels


def read_samples(log_dir, job, by_file):
    """비교에 사용하는 가동·이송 로그 열만 회차별로 보관한다."""
    for cycle, kind, row in iter_cycle_samples(log_dir, job, by_file):
        fields = ("program_line", "run_seconds_inc", "delta_seconds") if kind == "runtime" else (
            "program_lines", "feed_rate", "feed_rate_target", "override_feed"
        )
        getattr(cycle, kind).append({field: row[field] for field in ("id", "machine_id", "epoch", *fields)})


def read_blocks(path):
    """중복 NC 라벨에 해당하는 Bell 블록을 매칭 후보에서 제외한다."""
    blocks = {}
    duplicates = set()
    fields = ("entry_mm_s", "exit_mm_s", "peak_mm_s")
    for row in rows(path, *MATCH_BLOCK_FIELDS):
        n = label(row["nc_label"])
        if n is None:
            continue
        if n in blocks:
            duplicates.add(n)
        blocks[n] = (float(row["cumulative_seconds"]), *(float(row[f]) * 60 for f in fields))
    for n in duplicates:
        del blocks[n]
    return blocks, duplicates


def epoch_id(row):
    """동일 초의 샘플을 기록 ID 순서로 정렬한다."""
    return int(row["epoch"]), int(row["id"])


def write_telemetry(cycle, rows_in_cycle, blocks, duplicates, job, writer):
    """실측 샘플과 Bell 블록의 진입·종료·최고속도를 나란히 저장한다."""
    for row in sorted(rows_in_cycle, key=epoch_id):
        n = label(row["program_lines"])
        block = blocks.get(n)
        status = "matched" if block else "duplicate_nc_label" if n in duplicates else "no_bell_block"
        cycle.program.telemetry[status] += 1
        writer.writerow((
            job, cycle.program.name, cycle.number, row["machine_id"], row["epoch"], n,
            number(row["feed_rate"]), number(row["feed_rate_target"]), number(row["override_feed"]),
            *(block[1:] if block else (None, None, None)), status,
        ))


def cycle_runtime(cycle):
    """회차 첫 행과 마지막 행을 시각 및 라벨로 확정한다."""
    samples = sorted(cycle.runtime, key=epoch_id)
    start = next((i for i, s in enumerate(samples) if int(s["epoch"]) == cycle.start
                  and label(s["program_line"]) == cycle.first_label), None)
    end = next((i for i in range(len(samples) - 1, -1, -1)
                if int(samples[i]["epoch"]) == cycle.end
                and label(samples[i]["program_line"]) == cycle.last_label), None)
    if start is None or end is None or end < start:
        return [], "runtime_cycle_boundary_unmatched"
    selected = samples[start:end + 1]
    if len({s["machine_id"] for s in selected}) != 1:
        return [], "ambiguous_runtime_machine"
    return selected, "matched"


@dataclass(frozen=True)
class RuntimePoint:
    """같은 초에 기록된 가동시간과 관측 라벨을 보관한다."""

    epoch: int
    first_label: int | None
    last_label: int | None
    run_seconds: float
    delta_seconds: float
    line_reversal: bool


def runtime_points(runtime):
    """기록 순서대로 같은 초의 샘플을 묶고 내부 라벨 역행을 확인한다."""
    for epoch, group in groupby(runtime, key=lambda row: int(row["epoch"])):
        records = list(group)
        labels = [label(row["program_line"]) for row in records]
        known_labels = [n for n in labels if n is not None]
        yield RuntimePoint(
            epoch, labels[0], labels[-1],
            math.fsum(number(row["run_seconds_inc"]) or 0.0 for row in records),
            max(number(row["delta_seconds"]) or 0.0 for row in records),
            any(after < before for before, after in pairwise(known_labels)),
        )


def write_windows(cycle, runtime, blocks, job, writer, window_seconds, max_gap):
    """회차 내 가동시간을 비교 구간과 사유별 제외 구간에 한 번씩 배정한다."""
    program = cycle.program
    points = list(runtime_points(runtime))
    prefix = [0.0]
    for point in points:
        prefix.append(prefix[-1] + point.run_seconds)
    program.logged += prefix[-1]

    def emit(start, end, status):
        """실측시간을 기록하고 유효한 비교만 오차에 합산한다."""
        left, right = points[start], points[end]
        actual = prefix[end + 1] - (prefix[start + 1] if status != "cycle_start_credit" else 0.0)
        bell = error = None
        if status == "candidate":
            status = "no_line_progress"
            if right.last_label > left.last_label:
                status = "no_actual_runtime"
                if actual > 0:
                    bell = blocks[right.last_label][0] - blocks[left.last_label][0]
                    error = bell - actual
                    program.actual += actual
                    program.bell += bell
                    status = "matched"
        program.windows[status] += 1
        writer.writerow((
            job, program.name, cycle.number, left.last_label, right.last_label,
            left.epoch, right.epoch, round(actual, 6), bell, error, program.bell - program.actual, status,
            left.first_label, right.first_label,
        ))

    def compare_span(start, end):
        """공백이나 역행이 없는 범위에서 약 60초씩 비교한다."""
        anchor = last = None
        for i in range(start, end + 1):
            point = points[i]
            if point.last_label not in blocks:
                continue
            if anchor is None:
                if i > start:
                    emit(start, i, "unmatched_bell_boundary")
                anchor = i
            last = i
            if (point.epoch - points[anchor].epoch >= window_seconds
                    and point.last_label > points[anchor].last_label):
                emit(anchor, i, "candidate")
                anchor = i
        if anchor is None:
            if end > start:
                emit(start, end, "unmatched_bell_boundary")
            return
        if last > anchor:
            emit(anchor, last, "candidate")
        if end > last:
            emit(last, end, "unmatched_bell_boundary")

    if points[0].run_seconds:
        emit(0, 0, "cycle_start_credit")
    start = 0
    for i, (left, right) in enumerate(pairwise(points), start=1):
        gap = max(right.epoch - left.epoch, right.delta_seconds)
        reversal = right.line_reversal or (
            left.last_label is not None and right.first_label is not None
            and right.first_label < left.last_label
        )
        if gap > max_gap or reversal:
            compare_span(start, i - 1)
            emit(i - 1, i, "sample_gap" if gap > max_gap else "line_reversal")
            start = i
    compare_span(start, len(points) - 1)


def pct(numerator, denominator):
    """분모가 양수일 때만 백분율을 반환한다."""
    return round(100 * numerator / denominator, 6) if denominator is not None and denominator > 0 else None


def summarize(writer, job, scope, name, status, programs):
    """비교에 포함된 시간과 제외된 실측 시간을 함께 기록한다."""
    target_values = [p.target for p in programs if p.target is not None]
    target = sum(target_values) if target_values else None
    logged = sum(p.logged for p in programs)
    actual = sum(p.actual for p in programs)
    bell = sum(p.bell for p in programs)
    windows = sum((p.windows for p in programs), Counter())
    telemetry = sum((p.telemetry for p in programs), Counter())
    samples = sum(telemetry.values()) - telemetry["ambiguous_telemetry_sample"]
    writer.writerow((
        job, scope, name, status, target, round(logged, 6), round(actual, 6), round(logged - actual, 6),
        round(logged - target, 6) if target is not None else None, pct(actual, target),
        round(bell, 6), round(bell - actual, 6), pct(bell - actual, actual),
        telemetry["matched"], samples, pct(telemetry["matched"], samples),
        "; ".join(f"{k}={v}" for k, v in sorted(windows.items())),
        "; ".join(f"{k}={v}" for k, v in sorted(telemetry.items())),
    ))


def check_destination(destination, overwrite):
    """덮어쓰기 전에 기존 결과와 출력 위치를 확인한다."""
    if destination.is_symlink() or (destination.exists() and not destination.is_dir()):
        raise ValueError(f"비교 결과 폴더를 사용할 수 없습니다: {destination}")
    for name in TELEMETRY_OUTPUTS:
        path = destination / name
        if path.is_symlink() or (path.exists() and not path.is_file()):
            raise ValueError(f"비교 결과 파일을 사용할 수 없습니다: {path}")
        if path.exists() and not overwrite:
            raise FileExistsError(f"기존 비교 결과가 있습니다. --overwrite로 교체할 수 있습니다: {path}")


def publish_telemetry(batch, destination, overwrite):
    """생성이 끝난 결과만 게시하고 교체 중 오류가 나면 기존 파일을 복구한다."""
    lock = destination.with_name(".telemetry.lock")
    lock.mkdir()
    try:
        check_destination(destination, overwrite)
        if not destination.exists():
            batch.rename(destination)
            return

        backup = batch.parent / "previous"
        backup.mkdir()
        saved = []
        published = []
        try:
            for name in TELEMETRY_OUTPUTS:
                current = destination / name
                if current.exists():
                    current.rename(backup / name)
                    saved.append(name)
            for name in TELEMETRY_OUTPUTS:
                (batch / name).rename(destination / name)
                published.append(name)
        except OSError:
            for name in published:
                (destination / name).rename(batch / name)
            for name in saved:
                (backup / name).rename(destination / name)
            raise
    finally:
        lock.rmdir()


def export(args, programs, by_file, bell_paths):
    """같은 Bell 실행 폴더의 telemetry에 비교 CSV를 저장한다."""
    job = args.work_order
    destination = args.bell_run / "telemetry"
    with TemporaryDirectory(dir=args.bell_run) as tmp:
        batch = Path(tmp) / "result"
        batch.mkdir()
        with ExitStack() as files:
            def writer(name, fields):
                """헤더를 갖춘 결과 CSV 작성기를 연다."""
                stream = files.enter_context((batch / name).open("x", encoding="utf-8-sig", newline=""))
                out = csv.writer(stream)
                out.writerow(fields)
                return out

            windows = writer(TELEMETRY_OUTPUTS[0], WINDOW_FIELDS)
            telemetry = writer(TELEMETRY_OUTPUTS[1], TELEMETRY_FIELDS)
            summary = writer(TELEMETRY_OUTPUTS[2], SUMMARY_FIELDS)
            program_cycles = defaultdict(list)
            for cycles in by_file.values():
                for cycle in cycles:
                    program_cycles[key(cycle.program.name)].append(cycle)
            for k, program in sorted(programs.items()):
                if k in program_cycles:
                    blocks, duplicates = read_blocks(bell_paths[k][1])
                    print(f"[{job}] {program.name}", flush=True)
                    for cycle in sorted(program_cycles[k], key=lambda c: c.start):
                        runtime, status = cycle_runtime(cycle)
                        if status != "matched":
                            program.windows[status] += 1
                            program.status = "incomplete_runtime_cycles"
                            continue
                        write_windows(cycle, runtime, blocks, job, windows, args.window_seconds, args.max_gap_seconds)
                        machine = runtime[0]["machine_id"]
                        write_telemetry(cycle, (row for row in cycle.telemetry if row["machine_id"] == machine),
                                        blocks, duplicates, job, telemetry)
                    if program.status == "matched" and not program.windows["matched"]:
                        program.status = "no_comparable_windows"
                summarize(summary, job, "program", program.name, program.status, [program])
            summarize(summary, job, "work_order", "", "summary", list(programs.values()))
        publish_telemetry(batch, destination, args.overwrite)
    return destination


def bundle_test_results(root):
    """완료된 작업번호별 결과를 코너 배율 열이 있는 통합 CSV 네 개로 압축한다."""
    runs = []
    pending = []
    for corner in sorted(root.glob("corner_*")):
        scale = corner.name.removeprefix("corner_")
        if not corner.is_dir() or number(scale) is None:
            continue
        for job in sorted(path for path in corner.iterdir() if path.is_dir()):
            candidates = [
                run for run in sorted(job.glob("run_*"))
                if run.is_dir() and re.fullmatch(r"run_[0-9]+", run.name)
            ]
            if len(candidates) > 1:
                raise ValueError(f"{job}: 후보 실행이 여러 개입니다. 실험 폴더에는 배율·작업번호별 실행 하나가 필요합니다.")
            if not candidates or not all((candidates[0] / name).is_file() for name in BUNDLE_FILES):
                pending.append(f"{corner.name}/{job.name}")
                continue
            runs.append((scale, job.name, candidates[0]))
    if not runs:
        raise ValueError(f"{root}: 통합할 완료된 비교 결과가 없습니다.")

    destination = root / "bell_test_results.zip"
    with TemporaryDirectory(dir=root) as directory:
        staging = Path(directory) / destination.name
        with ZipFile(staging, "w", compression=ZIP_DEFLATED) as archive:
            for relative_path in BUNDLE_FILES:
                name = Path(relative_path).name
                with archive.open(name, "w", force_zip64=True) as entry:
                    with TextIOWrapper(entry, encoding="utf-8-sig", newline="") as output:
                        writer = csv.writer(output)
                        fields = None
                        for scale, work_order, run in runs:
                            source = run / relative_path
                            with source.open(encoding="utf-8-sig", newline="") as stream:
                                reader = csv.reader(stream)
                                header = next(reader, None)
                                if not header:
                                    raise ValueError(f"{source}: CSV 헤더가 없습니다.")
                                if "work_order" not in header and not relative_path.startswith("estimate/"):
                                    raise ValueError(f"{source}: 작업번호 열이 없습니다.")
                                work_order_index = header.index("work_order") if "work_order" in header else None
                                columns = [column for column in header if column != "work_order"]
                                if fields is None:
                                    fields = columns
                                    writer.writerow(("corner_speed_scale", "work_order", *fields))
                                elif columns != fields:
                                    raise ValueError(f"{source}: 통합 대상의 열 구성이 다릅니다.")
                                for row in reader:
                                    if not row:
                                        continue
                                    if len(row) != len(header):
                                        raise ValueError(f"{source}:{reader.line_num}: 열 개수가 헤더와 다릅니다.")
                                    if work_order_index is not None and row.pop(work_order_index) != work_order:
                                        raise ValueError(f"{source}:{reader.line_num}: 작업번호가 폴더명과 다릅니다.")
                                    writer.writerow((scale, work_order, *row))
        staging.replace(destination)
    print(f"통합 완료: {len(runs)}개 실행")
    if pending:
        print("비교 결과 미완료: " + ", ".join(pending))
    return destination


def main():
    """인자를 받아 한 작업번호의 모든 Bell 상세 파일을 비교한다."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--work-order")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--bell-run", type=Path, help="Bell 실행 폴더 (예: run_001)")
    mode.add_argument("--bundle-root", type=Path, help="corner_* 실행을 담은 실험 폴더. 다운로드용 ZIP 생성")
    script_dir = Path(__file__).resolve().parent
    default_root = script_dir.parent.parent if script_dir.parent.name == "code" else Path.cwd()
    parser.add_argument("--project-root", type=Path, default=default_root)
    parser.add_argument("--overwrite", action="store_true", help="같은 실행의 telemetry 결과 CSV 교체")
    logs = parser.add_mutually_exclusive_group()
    logs.add_argument("--log-dir", type=Path, help="두 실측 CSV가 들어 있는 폴더")
    logs.add_argument("--data-root", type=Path, help="작업번호 폴더들이 있는 원본 데이터 경로")
    parser.add_argument("--review", type=Path, help="선정 회차 정보가 있는 target_review CSV")
    parser.add_argument("--window-seconds", type=int, default=60)
    parser.add_argument("--max-gap-seconds", type=int, default=10)
    args = parser.parse_args()
    if args.bundle_root is not None:
        if args.work_order is not None:
            parser.error("--bundle-root는 실험 폴더 전체를 통합합니다.")
        try:
            print(bundle_test_results(args.bundle_root.resolve()))
        except (OSError, ValueError, csv.Error) as error:
            parser.exit(1, f"오류: {error}\n")
        return
    if not args.work_order or not re.fullmatch(r"[A-Za-z0-9_-]+", args.work_order):
        parser.error("작업번호는 영문, 숫자, 밑줄, 하이픈만 사용할 수 있습니다.")
    if min(args.window_seconds, args.max_gap_seconds) <= 0:
        parser.error("구간 시간과 공백 기준은 양수여야 합니다.")
    try:
        args.bell_run = args.bell_run.resolve()
        bell_paths = read_bell_paths(args.bell_run)
        check_destination(args.bell_run / "telemetry", args.overwrite)
        log_dir, review, cycles = find_inputs(args)
        programs, by_file = read_selection(args.work_order, review, cycles, bell_paths)
        read_samples(log_dir, args.work_order, by_file)
        print(export(args, programs, by_file, bell_paths))
    except (OSError, ValueError, csv.Error) as error:
        parser.exit(1, f"오류: {error}\n")


if __name__ == "__main__":
    main()

