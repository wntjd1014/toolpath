"""Share process matching by controller metadata and neighboring executions."""

from __future__ import annotations

import csv
import re
from collections import defaultdict
from pathlib import Path

from .nc_parameters import parse_tokens

DUPLICATE_CONTINUATION_MAX_GAP_SECONDS = 600
UTILITY_CONTEXT_PROGRAMS = {"main pgm.h", "$mdi.h", "tool_check_main2.h", "worming up2.h"}
TOOL_CALL_PATTERN = re.compile(
    r"^[ \t]*\d+[ \t]+TOOL[ \t]+CALL[ \t]+\+?(\d+)(?:\.\d+)?(?=[ \t\r]|;|$)([^\r\n;]*)",
    re.IGNORECASE | re.MULTILINE,
)


def normalize_program_file(value: object) -> str:
    """Normalize an NC filename for case-insensitive matching."""
    return Path(str(value or "").strip().replace("\\", "/")).name.casefold()


def normalize_program_name(value: object) -> str:
    """Normalize a controller program path for exact matching."""
    return str(value or "").strip().replace("/", "\\").casefold()


def to_int(value: object) -> int | None:
    """Convert a numeric value to an integer when present."""
    try:
        return int(float(str(value).strip()))
    except (TypeError, ValueError):
        return None


def to_epoch(value: object) -> float | None:
    """Convert an epoch value to float when present."""
    try:
        return float(str(value).strip())
    except (TypeError, ValueError):
        return None


def nc_tool_calls(text: str) -> set[int]:
    """Read numeric TOOL CALL values from NC command blocks."""
    return {int(match[1]) for match in TOOL_CALL_PATTERN.finditer(text)}


def nc_tool_rpms(text: str) -> dict[int, set[float]]:
    """Read explicit positive spindle speeds for each numeric TOOL CALL."""
    settings = defaultdict(set)
    for match in TOOL_CALL_PATTERN.finditer(text):
        settings[int(match[1])].update(speed for speed in parse_tokens(match[2]).get("S", []) if speed > 0)
    return dict(settings)


def build_execution_index(executions_source: Path) -> tuple[dict[str, list[dict]], list[dict]]:
    """Index runtime executions and retain their global chronological order."""
    index: dict[str, list[dict]] = defaultdict(list)
    with Path(executions_source).open("r", encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        required = {
            "program_name", "started_epoch", "end_reason", "tool_no", "max_program_line",
            "cut_seconds", "run_seconds", "setup_seconds", "alarm_seconds", "observed_seconds",
        }
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Runtime execution CSV missing required columns: {sorted(missing)}")
        rows = list(reader)

    for source_order, row in enumerate(rows):
        row["_source_order"] = source_order
        file_key = normalize_program_file(row.get("program_name"))
        if file_key:
            index[file_key].append(row)
    rows.sort(
        key=lambda row: (
            to_epoch(row.get("started_epoch")) is None,
            to_epoch(row.get("started_epoch"))
            if to_epoch(row.get("started_epoch")) is not None
            else row["_source_order"],
        )
    )
    for sequence, row in enumerate(rows):
        row["_sequence"] = sequence
    return index, rows


def matching_tool_paths(candidates, observed_tools, tools_for_file):
    """Intersect candidate files matching the observed, comparable tools."""
    if candidates and observed_tools:
        by_file = {path: tools_for_file(path) for _, path in candidates}
        matches = [{path for path, tools in by_file.items() if tool in tools} for tool in observed_tools]
        comparable = [paths for paths in matches if paths]
        if comparable:
            return set.intersection(*comparable)
    return set()


def match_program_tools(candidates, observed_tools, tools_for_file):
    """Resolve a unique filename or tool match before reading execution context."""
    if len(candidates) == 1:
        return (*candidates[0], "unique_filename", "unique NC filename")
    winners = matching_tool_paths(candidates, observed_tools, tools_for_file)
    if len(winners) == 1:
        winner = next(item for item in candidates if item[1] in winners)
        return (*winner, "tool_number", f"tool_no={','.join(map(str, sorted(observed_tools)))}")
    return None, None, "ambiguous", "no unique tool match"


def rpm_candidate_settings(candidates, observed_tools, tools_for_file, rpms_for_file):
    """Find differing known speeds among candidates compatible with the observed tool."""
    paths = matching_tool_paths(candidates, observed_tools, tools_for_file)
    if len(paths) < 2:
        return {}
    settings = {}
    for tool in observed_tools:
        speeds = {path: (rpms_for_file(path) or {}).get(tool, set()) for path in paths}
        if all(speeds.values()) and len({frozenset(values) for values in speeds.values()}) > 1:
            settings[tool] = speeds
    return settings


def rpm_sample_key(row, name):
    """Identify a sample by controller program, scope, timestamp and tool number."""
    epoch, tool = to_epoch(row.get("epoch")), to_int(row.get("tool_no"))
    scope = tuple(str(row.get(field) or "").strip() for field in ("machine_id", "work_order_no"))
    return name, scope, epoch, tool


def load_cutting_rpm_observations(samples_path, telemetry_path, program_names):
    """Join positive cutting samples with controller target RPM at identical timestamps."""
    if not samples_path.is_file() or not telemetry_path.is_file():
        return {}
    cutting = set()
    with samples_path.open("r", encoding="utf-8-sig", newline="") as source:
        for row in csv.DictReader(source):
            name = normalize_program_file(row.get("program_name"))
            if name not in program_names or (to_epoch(row.get("cut_seconds_inc")) or 0) <= 0:
                continue
            key = rpm_sample_key(row, name)
            if key[2] is not None and key[3] and key[3] > 0:
                cutting.add(key)
    if not cutting:
        return {}
    speeds = defaultdict(set)
    with telemetry_path.open("r", encoding="utf-8-sig", newline="") as source:
        for row in csv.DictReader(source):
            name = normalize_program_file(row.get("program_no"))
            if name not in program_names:
                continue
            key = rpm_sample_key(row, name)
            if key not in cutting:
                continue
            target = to_epoch(row.get("spindle_rpm_target"))
            if target is not None and target > 0:
                speeds[key].add(target)
    result = defaultdict(list)
    for (name, scope, epoch, tool), targets in speeds.items():
        result[name].extend((scope, epoch, tool, target) for target in targets)
    return result


def match_program_rpm(candidates, settings, observations, start, end, scope_row=None):
    """Match the observed target RPM values against the configured NC tool speeds."""
    if not settings or start is None or end is None:
        return None, None, "ambiguous", "no unique spindle RPM match"
    scope = tuple(str((scope_row or {}).get(field) or "").strip() for field in ("machine_id", "work_order_no"))
    selected = {(sample_scope, epoch, tool, rpm) for sample_scope, epoch, tool, rpm in observations
                if start <= epoch < end and tool in settings
                and all(not expected or not observed or expected == observed
                        for expected, observed in zip(scope, sample_scope))}
    if len({item[0] for item in selected}) > 1:
        return None, None, "ambiguous", "multiple spindle RPM observation scopes"
    matches = [{path for path, speeds in settings[tool].items() if rpm in speeds}
               for tool, rpm in {(item[2], item[3]) for item in selected}]
    if matches and len(winners := set.intersection(*matches)) == 1:
        winner = next(item for item in candidates if item[1] in winners)
        return (*winner, "spindle_rpm", "controller target RPM matches NC tool setting")
    return None, None, "ambiguous", "no unique spindle RPM match"


def is_utility_context_program(row: dict) -> bool:
    """Identify system programs omitted from the execution sequence for mapping."""
    return normalize_program_file(row.get("program_name")) in UTILITY_CONTEXT_PROGRAMS


def same_execution_scope(left: dict, right: dict) -> bool:
    """Keep execution context within the same machine and work order when known."""
    return all(not left.get(key) or not right.get(key) or left[key] == right[key]
               for key in ("machine_id", "work_order_no"))


def execution_gap(previous: dict, following: dict) -> float | None:
    """Return the time between the end of one execution and the start of the next."""
    end = to_epoch(previous.get("ended_epoch"))
    if end is None:
        end = to_epoch(previous.get("last_seen_epoch"))
    start = to_epoch(following.get("started_epoch"))
    return start - end if end is not None and start is not None else None


def neighboring_execution(row, ordered_rows, step):
    """Use only the adjacent non-system execution within the same scope."""
    sequence = row.get("_sequence")
    if sequence is None:
        return None
    stop = -1 if step < 0 else len(ordered_rows)
    for position in range(int(sequence) + step, stop, step):
        neighbor = ordered_rows[position]
        if not same_execution_scope(row, neighbor) or is_utility_context_program(neighbor):
            continue
        gap = execution_gap(neighbor, row) if step < 0 else execution_gap(row, neighbor)
        return neighbor if gap is not None and gap >= 0 else None
    return None


def resolve_context_process(program_name, candidates, previous, following, mapped_process):
    """Resolve same-program context first, then adjacent processes within the candidate set."""
    program = normalize_program_file(program_name)
    sources = dict(candidates)
    neighbors = [(normalize_program_file(row.get("program_name")), row) for row in (previous, following) if row]
    same_program = {process for name, row in neighbors if name == program
                    if (process := mapped_process(row)) in sources}
    if len(same_program) > 1:
        return None, None, "ambiguous", f"same_program_context_conflict={','.join(sorted(same_program))}"
    if same_program:
        process = same_program.pop()
        return process, sources[process], "same_program_context", f"adjacent same program={process}"

    surrounding = {process for name, row in neighbors if name and name != program
                   if (process := mapped_process(row)) in sources}
    if len(surrounding) > 1:
        return None, None, "ambiguous", f"surrounding_context_conflict={','.join(sorted(surrounding))}"
    if surrounding:
        process = surrounding.pop()
        return process, sources[process], "surrounding_process_inferred", f"adjacent candidate process={process}"
    return None, None, "ambiguous", "no matching adjacent process"


def direct_execution_process(row, candidates, tools_for_file):
    """Confirm a neighboring execution from its filename or a tool observed during cutting."""
    if (to_epoch(row.get("run_seconds")) or 0) <= 0:
        return None
    return match_program_tools(candidates, execution_cutting_tools(row), tools_for_file)[0]


def execution_cutting_tools(row):
    """Read the reported execution tool when positive cutting time was recorded."""
    tool = to_int(row.get("tool_no"))
    return {tool} if tool and tool > 0 and (to_epoch(row.get("cut_seconds")) or 0) > 0 else set()


def cached_nc_tool_rpms(path, metadata_cache, source_root):
    """Cache the tool numbers and spindle RPM settings for one NC file."""
    metadata = metadata_cache.setdefault(path, {})
    if "tool_rpms" not in metadata:
        metadata["tool_rpms"] = nc_tool_rpms((source_root / path).read_text(encoding="latin-1"))
    return metadata["tool_rpms"]


def resolve_ordered_executions(ordered_rows, source_index, metadata_cache, source_root, rpm_loader=None):
    """Resolve execution-level matches before applying context in chronological order."""
    def rpm_settings(path):
        """Read cached NC tool and RPM settings."""
        return cached_nc_tool_rpms(path, metadata_cache, source_root)

    def tools_for_file(path):
        """Return the NC tool numbers."""
        return set(rpm_settings(path))

    results = {}
    pending = []
    rpm_pending = []
    for row in ordered_rows:
        name = normalize_program_file(row.get("program_name"))
        candidates = source_index.get(name, [])
        tools = execution_cutting_tools(row)
        results[row["_sequence"]] = mapping = match_program_tools(candidates, tools, tools_for_file)
        if not mapping[0] and candidates and not is_utility_context_program(row):
            pending.append((row, name, candidates))
            if rpm_loader:
                settings = rpm_candidate_settings(candidates, tools, tools_for_file, rpm_settings)
                if settings:
                    rpm_pending.append((row, name, candidates, settings))

    if rpm_pending:
        observations = rpm_loader({name for _, name, _, _ in rpm_pending})
        for row, name, candidates, settings in rpm_pending:
            end = to_epoch(row.get("ended_epoch") or row.get("last_seen_epoch"))
            mapping = match_program_rpm(candidates, settings, observations.get(name, []),
                                        to_epoch(row.get("started_epoch")), end, row)
            if mapping[0]:
                results[row["_sequence"]] = mapping

    def mapped_process(neighbor):
        """Use direct or earlier inferred assignments backed by observed run time."""
        if (to_epoch(neighbor.get("run_seconds")) or 0) > 0:
            return results[neighbor["_sequence"]][0]
        return None

    for row, name, candidates in pending:
        if not results[row["_sequence"]][0]:
            results[row["_sequence"]] = resolve_context_process(
                name, candidates,
                neighboring_execution(row, ordered_rows, -1),
                neighboring_execution(row, ordered_rows, 1),
                mapped_process,
            )
    return results


def resolve_execution_process(row, candidates, ordered_execution_rows, source_index, metadata_cache, source_root):
    """Resolve an individual execution, using the ordered pass if context is needed."""
    def tools_for_file(path):
        """Return the cached NC tool numbers."""
        return set(cached_nc_tool_rpms(path, metadata_cache, source_root))

    direct = match_program_tools(candidates, execution_cutting_tools(row), tools_for_file)
    if direct[0] or not candidates or row.get("_sequence") is None:
        return direct
    name = normalize_program_file(row.get("program_name"))
    index = {**source_index, name: candidates}
    mappings = resolve_ordered_executions(ordered_execution_rows, index, metadata_cache, source_root)
    return mappings.get(row["_sequence"], direct)


def execution_span(program_name, start, end, execution_index):
    """Find the ordered executions overlapping a cycle of the same controller program."""
    name = normalize_program_name(program_name)
    rows = []
    for row in execution_index.get(normalize_program_file(program_name), []):
        if normalize_program_name(row.get("program_name")) != name or row.get("_sequence") is None:
            continue
        row_start = to_epoch(row.get("started_epoch"))
        row_end = to_epoch(row.get("ended_epoch"))
        if row_end is None:
            row_end = to_epoch(row.get("last_seen_epoch"))
        if row_start is None or row_end is None or row_start > row_end:
            continue
        if (max(start, row_start) < min(end, row_end)
                or (start == end and row_start <= start <= row_end)
                or (row_start == row_end and start < row_start < end)):
            rows.append(row)
    if start == end and len(rows) > 1:
        return []
    return sorted(rows, key=lambda row: row["_sequence"])
