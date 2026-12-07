"""가상 입력만 검증한다. 실행: python -B test_detect_program_cycles_observation.py"""

import csv
import io
import runpy
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch


def synthetic_segments(module, lines, names=None, executions=None, interval=3):
    """메모리 CSV로 구간을 나눠 실제 원천 파일 없이 시간 보존을 확인한다."""
    buffer = io.StringIO()
    fields = ["epoch", "id", "program_line", "run_seconds_inc", "cut_seconds_inc",
              "tool_no", "program_name", "machine_id"]
    writer = csv.DictWriter(buffer, fieldnames=fields)
    writer.writeheader()
    names = names or ["A.H"] * len(lines)
    for index, line in enumerate(lines):
        writer.writerow(dict(zip(fields, [index * interval, index, line, 3, 2, 1, names[index], "M1"])))
    mapping = ("P", "P/A.H", "test", "1", "synthetic")
    with patch.object(Path, "open", return_value=io.StringIO(buffer.getvalue())):
        return module["detect_segments"](Path("synthetic.csv"), {"a.h"}, lambda _: (mapping, "p/a.h"), executions)


def check_revisits(module):
    """같은 실행의 짧은 복귀만 병합하고 확인된 준비 구간은 별도로 표시한다."""
    names = ["A.H", "B.H", "A.H", "A.H"]
    execution = dict(program_name="A.H", machine_id="M1", execution_key="one",
                     started_epoch="0", ended_epoch="100")
    continuous = {"a.h": [execution]}
    segments, _, total = synthetic_segments(module, [10, 0, 20, 110], names, continuous)
    merged = next(iter(segments.values()))
    assert len(merged) == 1 and merged[0]["merged_short_revisit_count"] == 1
    assert merged[0]["run_seconds"] == total == 9

    for lines, interval in (([10, 0, 9, 110], 3), ([10, 0, 20, 110], 16)):
        separated, _, _ = synthetic_segments(module, lines, names, continuous, interval)
        assert len(next(iter(separated.values()))) == 2

    separate = {"a.h": [dict(execution, ended_epoch="0", end_reason="program_change"),
                          dict(execution, execution_key="two", started_epoch="6")]}
    segments, _, total = synthetic_segments(module, [10, 0, 20, 110], names, separate)
    candidate = dict(body_start_label=30, nc_last_line=110, nc_source_min_label=0, nc_source_max_label=111)
    rows, _ = module["analyze_segments"](next(iter(segments.values())), lambda _: candidate, separate, "A.H")
    assert len(rows) == 2 and rows[0]["preparation_only"] and not rows[1]["review_required"]
    assert [module["is_target_candidate"](row) for row in rows] == [False, True]
    assert sum(row["run_seconds"] for row in rows) == total == 9
    rows[0]["run_seconds"] = 121
    rows, _ = module["analyze_segments"](rows, lambda _: candidate, separate, "A.H")
    assert not rows[0]["preparation_only"] and rows[1]["review_required"]


def self_test():
    """관측 분류·누락 표시·시간 보존·메모리 CSV 출력 구성을 검증한다."""
    module = runpy.run_path(str(Path(__file__).with_name("detect_program_cycles_observation.py")))
    check_revisits(module)
    classify = module["classify_observation"]
    base = dict(boundary_reason="line_reset", source_context_confirmed=True,
                reset_from_line=100, reset_to_line=18, max_forward_jump=92,
                return_observed=True, subroutine_match=False)
    result = classify(base)
    assert result["observation_class"] == "return_observed"
    assert not result["review_required"]
    assert classify(dict(base, subroutine_match=True))["observation_class"] == "subroutine_path_consistent"
    assert classify(dict(base, return_observed=False))["observation_class"] == "return_not_observed"
    diagnostic_only = dict(base, return_run_seconds=3600, return_wall_seconds=7200,
                           below_previous_line_distinct_count=200, max_forward_jump=1,
                           execution_key_before="old", execution_key_after="new",
                           execution_transition_count=10, program_change_at_boundary=True)
    changed = classify(diagnostic_only)
    assert changed["observation_class"] == result["observation_class"]
    assert changed["review_required"] == result["review_required"]
    for flags in ({"source_context_confirmed": False}, {"boundary_line_data_missing": True},
                  {"return_invalid_line_sample_count": 1}, {"invalid_line_sample_count": 1}):
        flagged = classify(dict(base, **flags))
        assert flagged["observation_class"] == "return_observed"
        assert flagged["review_required"] and flagged["review_reason"]
    for boundary in ("first_observation", "program_context_change", "mapping_state_change", "program_visit_change"):
        assert classify(dict(base, boundary_reason=boundary))["observation_class"] == ""

    nc = dict(process_folder="P", source_file="P/A.H", tool_calls={1}, nc_last_line=110,
              nc_source_min_label=0, nc_source_max_label=111, body_start_label=18,
              body_start_method="test", subroutine_ranges={}, label_calls=[])
    provisional, states, total = synthetic_segments(module, [100, 18, 110, 20, 25])
    key = next(iter(provisional))
    segments, events = module["analyze_segments"](provisional[key], lambda _: nc, {}, "A.H")
    assert [s["observation_class"] for s in segments] == ["", "return_observed", "return_not_observed"]
    assert len(segments) == 3 and len(events) == 2
    assert sum(s["run_seconds"] for s in segments) == total == 15

    captured = {}
    def capture_csv(path, rows, fields):
        """파일을 쓰지 않고 CSV 출력 열과 값을 메모리에 보관한다."""
        captured[path.name] = [{field: row.get(field, "") for field in fields} for row in rows]

    process = module["process_work_order"]
    namespace = process.__globals__
    paths = SimpleNamespace(runtime_csv_root=Path("synthetic"), nc_root=Path("synthetic_nc"))
    nc_with_call = dict(nc, subroutine_ranges={1: (18, 20)},
                        label_calls=[{"label": 100, "name": 1, "return_label": 101}])
    with patch.dict(namespace, {"OUTPUT_ROOT": Path("synthetic_output"),
                               "get_dataset_paths": lambda _: paths,
                               "nc_index": lambda _: {"a.h": [nc_with_call]},
                               "detect_segments": lambda *args: (provisional, states, total),
                               "write_csv": capture_csv}), \
            patch.object(module["process_mapping"], "build_execution_index", return_value=({}, [])), \
            redirect_stdout(io.StringIO()):
        process("SYNTHETIC")
    assert set(captured) == {"program_cycle_details.csv", "program_cycle_events.csv", "program_cycle_summary.csv",
                             "program_cycle_target_candidates.csv"}
    summary = captured["program_cycle_summary.csv"][0]
    assert tuple(summary) == (
        "work_order", "process_folder", "program_file", "cycle_count", "target_candidate_count",
        "total_run_seconds", "preparation_only_count", "subroutine_path_consistent_count",
        "merged_short_revisit_count", "review_segment_count", "unmapped_segment_count", "label_mismatch_segment_count",
    )
    assert summary["cycle_count"] == 3 and summary["total_run_seconds"] == 15
    assert summary["subroutine_path_consistent_count"] == 1
    assert summary["target_candidate_count"] == 2
    details = captured["program_cycle_details.csv"]
    candidates = captured["program_cycle_target_candidates.csv"]
    assert [row["cycle_no"] for row in details] == [1, 2, 3]
    assert [row["cycle_no"] for row in candidates] == [1, 3]
    assert tuple(details[0]) == (
        "work_order", "process_folder", "program_file", "cycle_no", "run_seconds",
        "start_line", "last_line", "body_start_label", "nc_last_line", "body_observed_line_span_percent",
        "pattern", "preparation_only", "merged_short_revisit_count", "reset_from_line",
        "return_line", "return_wall_seconds", "boundary_evidence",
    )
    assert details[1]["pattern"] == "subroutine_return_evidence"
    assert details[1]["boundary_evidence"] and details[1]["body_observed_line_span_percent"] == 100.0
    assert tuple(candidates[0]) == (
        "work_order", "program_id", "process_folder", "program_file", "cycle_no", "start_epoch", "run_seconds",
        "start_line", "last_line", "max_line", "body_start_label", "nc_last_line", "body_start_method", "mapping_method",
    )
    events = captured["program_cycle_events.csv"]
    assert tuple(events[0]) == (
        "work_order", "process_folder", "program_file", "cycle_no", "event_time_kst", "event",
        "reset_from_line", "reset_to_line", "return_line", "return_wall_seconds",
        "program_change_at_boundary", "program_change_during_return", "boundary_evidence", "review_reason",
    )
    assert [row["event"] for row in events] == ["subroutine_return_evidence", "backward_no_return_observed"]
    assert [(row["cycle_no"], row["return_line"]) for row in events] == [(2, 110), (3, "")]
    assert all(row["event_time_kst"] and row["boundary_evidence"] for row in events)
    missing, _, missing_total = synthetic_segments(module, [100, 18, None, 110])
    checked, _ = module["analyze_segments"](next(iter(missing.values())), lambda _: nc, {}, "A.H")
    assert checked[1]["observation_class"] == "return_observed" and checked[1]["review_required"]
    assert sum(row["run_seconds"] for row in checked) == missing_total == 12
    assert module["nc_line_number"](None) is None and module["nc_line_number"]("0") == 0
    print("PASS: observation rules, diagnostic-only values, review flags, time preservation, CSV schema")


if __name__ == "__main__":
    self_test()
