"""Check terminal-reset exclusion without regenerating analysis CSV files."""

from __future__ import annotations

import copy
import csv
import tempfile
import unittest
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import detect_program_cycles as cycles


def segment(start, end, last_line, seconds, reason="first_observation", reset_from=None):
    """Create a sample cycle segment for accounting and boundary checks."""
    row = cycles.new_segment({"epoch": start, "line": 18}, reason, reset_from)
    row.update(
        end_epoch=end, last_line=last_line, max_line=last_line,
        run_seconds=float(seconds), cut_seconds=float(seconds), sample_count=2,
        tool_seconds=defaultdict(float, {3: float(seconds)}),
        line_trace=[18, last_line],
    )
    return row


class TerminalResetTests(unittest.TestCase):
    """Verify time exclusion, event identity and genuine restart preservation."""

    def export_rows(self, segments, nc_last_line=10000, body_start_label=None, dwell_labels=None):
        """Run the exporter with in-memory source segments and captured CSV output."""
        outputs = {}
        paths = SimpleNamespace(runtime_csv_root=Path("runtime"), analysis_root=Path("analysis"), nc_root=Path("nc"))
        index = {"a.h": [{"process_folder": "P", "source_file": "P/A.H", "tool_calls": {3}, "nc_last_line": nc_last_line, "plane_reset_labels": {18},
                           "dwell_labels": set(dwell_labels or []),
                           "call_returns": [(int(nc_last_line * .95), nc_last_line - 5, 13, 19,
                                             nc_last_line - 4, nc_last_line)],
                           "body_start_label": body_start_label,
                           "body_start_method": "first_begin_marker_first_xyz_move" if body_start_label is not None else "marker_not_found"}]}
        states = {"a": {"meta": {"program_file": "A.H", "program_name": "A.H"}}}
        total = sum(row["run_seconds"] for row in segments)

        def capture(path, rows, fields):
            """Capture selected CSV columns and check that internal metadata is not exported."""
            if path.name == "program_cycle_details.csv":
                self.assertNotIn("confidence", fields)
                self.assertNotIn("body_start_marker_label", fields)
                self.assertNotIn("body_start_note", fields)
                self.assertEqual(fields[-4:], ["program_id", "mapping_method", "start_epoch", "end_epoch"])
                self.assertIn("body_start_label", fields)
                self.assertTrue({"mapping_evidence", "start_at_kst", "end_at_kst", "dominant_tool_no",
                                 "wall_seconds", "raw_cut_seconds", "excluded_cut_seconds", "cut_seconds"}.isdisjoint(fields))
            elif path.name == "program_cycle_events.csv":
                self.assertEqual(fields[-1], "program_id")
                self.assertTrue({"segment_max_line", "event_time_kst", "epoch", "cycle_start_epoch"}.isdisjoint(fields))
                self.assertIn("excluded_from_target", fields)
            else:
                self.assertEqual(fields[-1], "program_id")
                self.assertNotIn("review_cycle_count", fields)
                self.assertNotIn("min_start_line_position_percent", fields)
                self.assertNotIn("min_observed_line_span_percent", fields)
                self.assertNotIn("min_last_line_coverage_percent", fields)
                self.assertNotIn("body_start_label", fields)
                self.assertNotIn("body_start_method", fields)
            outputs[path.name] = copy.deepcopy([{field: row.get(field, "") for field in fields} for row in rows])

        with patch.object(cycles, "get_dataset_paths", return_value=paths), \
                patch.object(cycles, "nc_index", return_value=index), \
                patch.object(cycles.process_mapping, "build_execution_index", return_value=({}, [])), \
                patch.object(cycles, "detect_segments", return_value=({"a": segments}, states, total)), \
                patch.object(cycles, "write_csv", side_effect=capture):
            cycles.process_work_order("JOB")
        return outputs

    def test_terminal_tail_excluded_but_completion_preserved(self):
        """Keep terminal line evidence while removing the whole confirmed reset tail."""
        outputs = self.export_rows([segment(0, 1000, 9990, 1000), segment(1001, 1256, 10000, 255, "line_reset", 9990)])
        row = outputs["program_cycle_details.csv"][0]
        self.assertEqual((row["raw_run_seconds"], row["excluded_run_seconds"], row["run_seconds"]), (1255, 255, 1000))
        self.assertEqual(row["last_line_coverage_percent"], 100.0)
        self.assertEqual(row["start_line_position_percent"], 0.18)
        self.assertEqual(row["observed_line_span_percent"], 99.82)
        summary = outputs["program_cycle_summary.csv"][0]
        self.assertEqual(summary["min_body_observed_line_span_percent"], "")
        event = outputs["program_cycle_events.csv"][0]
        self.assertEqual((event["event"], event["process_folder"], event["program_id"], event["cycle_no"]), ("short_reset_excluded", "P", "P/A.H", 1))
        self.assertTrue(event["excluded_from_target"])

    def test_programmed_terminal_dwell_is_included_in_merged_cycle(self):
        """Keep the whole terminal execution when an NC dwell is observed or crossed."""
        for observed in ({9996}, set()):
            with self.subTest(observed=observed):
                first = segment(0, 1000, 9990, 1000)
                tail = segment(1001, 1241, 10000, 240, "line_reset", 9990)
                tail["observed_dwell_labels"] = observed
                outputs = self.export_rows([first, tail], body_start_label=60, dwell_labels={9996, 9997})
                row = outputs["program_cycle_details.csv"][0]
                self.assertEqual((row["raw_run_seconds"], row["excluded_run_seconds"], row["run_seconds"]), (1240, 0, 1240))
                event = outputs["program_cycle_events.csv"][0]
                self.assertEqual(event["event"], "subroutine_return_merged")
                self.assertFalse(event["excluded_from_target"])

    def test_preparation_dwell_does_not_keep_an_unrelated_terminal_tail(self):
        """Keep the existing reset exclusion if only a prebody dwell is observed."""
        first = segment(0, 1000, 9990, 1000)
        tail = segment(1001, 1021, 10000, 20, "line_reset", 9990)
        tail["observed_dwell_labels"] = {30}
        outputs = self.export_rows([first, tail], body_start_label=60, dwell_labels={30, 31})
        row = outputs["program_cycle_details.csv"][0]
        self.assertEqual((row["run_seconds"], row["excluded_run_seconds"]), (1000, 20))

    def test_short_reset_before_completion_is_not_excluded(self):
        """Keep a short boundary separate when the prior line does not support the terminal call."""
        outputs = self.export_rows([segment(0, 1000, 3000, 1000), segment(1001, 1013, 10000, 12, "line_reset", 3000)])
        rows = outputs["program_cycle_details.csv"]
        self.assertEqual([(row["run_seconds"], row["excluded_run_seconds"]) for row in rows], [(1000, 0), (12, 0)])
        self.assertEqual(outputs["program_cycle_events.csv"][0]["event"], "new_cycle")

    def test_long_restart_keeps_separate_cycle_and_event_number(self):
        """Retain real repeated machining as another cycle without excluding time."""
        outputs = self.export_rows([segment(0, 1000, 6000, 1000), segment(2000, 2600, 10000, 600, "line_reset", 6000)])
        rows = outputs["program_cycle_details.csv"]
        self.assertEqual([row["run_seconds"] for row in rows], [1000, 600])
        self.assertEqual(outputs["program_cycle_events.csv"][0]["cycle_no"], 2)
        self.assertEqual(outputs["program_cycle_events.csv"][0]["event"], "new_cycle")

    def test_body_span_is_exported_without_removing_preparation_time(self):
        """Export full body coverage for a short program while retaining all recorded run time."""
        short = segment(0, 142, 84, 142)
        short["start_line"] = 32
        outputs = self.export_rows([short], nc_last_line=84, body_start_label=60)
        row = outputs["program_cycle_details.csv"][0]
        self.assertEqual(row["body_start_label"], 60)
        self.assertEqual(row["body_observed_line_span_percent"], 100.0)
        self.assertEqual(row["run_seconds"], 142)
        self.assertLess(row["observed_line_span_percent"], 95)
        summary = outputs["program_cycle_summary.csv"][0]
        self.assertEqual(summary["min_body_observed_line_span_percent"], 100.0)

    def test_csv_writer_exports_only_requested_columns(self):
        """Filter internal values during real CSV output without losing the selected values."""
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "selected.csv"
            cycles.write_csv(path, [{"program_file": "A.H", "run_seconds": 142, "cut_seconds": 140}],
                             ["program_file", "run_seconds"])
            with path.open(encoding="utf-8-sig", newline="") as source:
                reader = csv.DictReader(source)
                self.assertEqual(reader.fieldnames, ["program_file", "run_seconds"])
                self.assertEqual(list(reader), [{"program_file": "A.H", "run_seconds": "142"}])


class DuplicateProcessTests(unittest.TestCase):
    """Verify shared mapping precedence without touching production CSVs."""

    def setUp(self):
        """Give sample-based tests an isolated directory."""
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def assign(self, names, sampled_tools, raw_tools=None, rpm_index=None, rpm_loader=None):
        """Map synthetic cycles against the same work order's ordered execution rows."""
        source_index = {
            "c.h": [("P", "P/C.H"), ("Q", "Q/C.H")],
            "d.h": [("P", "P/D.H"), ("Q", "Q/D.H")],
            "e.h": [("P", "P/E.H"), ("Q", "Q/E.H")],
            "p.h": [("P", "P/P.H")], "q.h": [("Q", "Q/Q.H")], "r.h": [("R", "R/R.H")],
        }
        tool_index = {path: {tool} for basename in ("C", "D", "E")
                      for process, tool in (("P", 22), ("Q", 26)) for path in (f"{process}/{basename}.H",)}
        tool_index.update({path: set(settings) for path, settings in (rpm_index or {}).items()})
        execution_index = defaultdict(list)
        ordered = []
        provisional = defaultdict(list)
        states = {}
        targets = []
        for index, name in enumerate(names):
            start = 100 + index * 10
            basename = name.casefold()
            tool = (raw_tools or {}).get(index)
            row = {
                "program_name": name, "_sequence": index, "started_epoch": start,
                "ended_epoch": start + 8, "run_seconds": 8, "cut_seconds": 4 if tool else 0, "tool_no": tool,
            }
            execution_index[basename].append(row)
            ordered.append(row)
            if index in sampled_tools:
                cycle = segment(start, start + 8, 9999, 8)
                cycle["machining_tools"].update(sampled_tools[index])
                provisional[basename].append(cycle)
                states[basename] = {"meta": {"program_name": name}}
                targets.append(cycle)
        cycles.assign_cycle_processes(provisional, states, source_index, tool_index, execution_index, ordered,
                                      rpm_index, rpm_loader)
        return [cycle["mapping"] for cycle in targets]

    def test_observed_cutting_tool_wins_before_context_or_nc_lines(self):
        """Keep the unique tool match even with opposite neighbors and an out-of-range line."""
        result, = self.assign(["Q.H", "C.H", "Q.H"], {1: {22}})
        self.assertEqual(result[:3], ("P", "P/C.H", "tool_number"))

    def test_same_program_inherits_either_adjacent_confirmed_process(self):
        """Use only the nearest non-system sample-backed cycle on either side."""
        system = ["MAIN PGM.H", "$mdi.h", "TOOL_CHECK_MAIN2.H", "WORMING UP2.H"]
        forward = self.assign(["C.H", *system, "C.H", "Q.H"], {0: {22}, 5: set()})
        backward = self.assign(["Q.H", "C.H", *system, "C.H"], {1: set(), 6: {22}})
        self.assertEqual(forward[1][:3], ("P", "P/C.H", "same_program_context"))
        self.assertEqual(backward[0][:3], ("P", "P/C.H", "same_program_context"))

    def test_conflicting_same_program_neighbors_leave_only_middle_unresolved(self):
        """Keep two direct matches and leave the cycle between them ambiguous."""
        first, middle, last = self.assign(["C.H", "C.H", "C.H"], {0: {22}, 1: set(), 2: {26}})
        self.assertEqual((first[0], middle[0], last[0]), ("P", None, "Q"))
        self.assertIn("same_program_context_conflict", middle[3])

    def test_surrounding_process_considers_only_current_candidates(self):
        """Use one eligible adjacent process and preserve conflicts between two candidates."""
        for names, current, expected in (
            (["P.H", "C.H", "P.H"], 1, "P"), (["P.H", "C.H", "R.H"], 1, "P"),
            (["R.H", "C.H", "Q.H"], 1, "Q"), (["P.H", "C.H"], 1, "P"),
            (["P.H", "C.H", "Q.H"], 1, None), (["R.H", "C.H", "R.H"], 1, None),
            (["P.H", "UNKNOWN.H", "C.H", "R.H"], 2, None),
        ):
            with self.subTest(names=names):
                result, = self.assign(names, {current: {99}})
                self.assertEqual(result[0], expected)
                if expected:
                    self.assertEqual(result[2], "surrounding_process_inferred")

    def test_chronological_context_reuses_earlier_inferences(self):
        """Carry a candidate process forward through interleaved repeated program names."""
        results = self.assign(["P.H", "C.H", "D.H", "C.H", "$mdi.h", "E.H", "R.H"],
                              {1: set(), 2: set(), 3: set(), 5: set()})
        self.assertEqual([item[0] for item in results], ["P", "P", "P", "P"])
        first, second = self.assign(["P.H", "C.H", "D.H", "Q.H"], {1: set(), 2: set()})
        self.assertEqual(first[0], "P")
        self.assertIsNone(second[0])
        self.assertIn("surrounding_context_conflict", second[3])

    def test_rpm_precedes_neighbor_context_when_tool_is_shared(self):
        """Resolve matching controller RPM even from a single eligible observation."""
        rpm_index = {"P/C.H": {22: {4800}}, "Q/C.H": {22: {5000}}}
        observations = {"c.h": [(("", ""), 111, 22, 5000)]}
        result, = self.assign(["P.H", "C.H", "P.H"], {1: {22}},
                              rpm_index=rpm_index, rpm_loader=lambda names: observations)
        self.assertEqual(result[:3], ("Q", "Q/C.H", "spindle_rpm"))
        observations["c.h"].append((("", ""), 111, 22, 4800))
        result, = self.assign(["R.H", "C.H", "UNKNOWN.H"], {1: {22}},
                              rpm_index=rpm_index, rpm_loader=lambda names: observations)
        self.assertIsNone(result[0])
        result, = self.assign(["R.H", "C.H", "UNKNOWN.H"], {1: {22}},
                              rpm_index=rpm_index,
                              rpm_loader=lambda names: {"c.h": [observations["c.h"][0], (("", ""), 112, 22, 6000)]})
        self.assertIsNone(result[0])

    def test_rpm_loader_uses_positive_cutting_targets_without_actual_rpm_filter(self):
        """Keep matching target RPM regardless of measured spindle speed."""
        samples = self.root / "samples.csv"
        telemetry = self.root / "telemetry.csv"
        fields = ["program_name", "machine_id", "work_order_no", "epoch", "tool_no", "cut_seconds_inc"]
        with samples.open("w", encoding="utf-8", newline="") as output:
            writer = csv.DictWriter(output, fieldnames=fields)
            writer.writeheader()
            for epoch in range(110, 116):
                writer.writerow(dict(program_name="C.H", machine_id="M1", work_order_no="J1",
                                     epoch=epoch, tool_no=22, cut_seconds_inc=0 if epoch == 114 else 3))
        fields = ["program_no", "machine_id", "work_order_no", "epoch", "tool_no", "spindle_rpm", "spindle_rpm_target"]
        with telemetry.open("w", encoding="utf-8", newline="") as output:
            writer = csv.DictWriter(output, fieldnames=fields)
            writer.writeheader()
            for epoch, machine, actual in ((110, "M1", 5000), (110, "M1", 5000), (111, "M1", 5010),
                                           (112, "M2", 5000), (113, "M1", 0), (114, "M1", 5000),
                                           (115, "M1", 4990)):
                writer.writerow(dict(program_no="C.H", machine_id=machine, work_order_no="J1",
                                     epoch=epoch, tool_no=22, spindle_rpm=actual, spindle_rpm_target=5000))
        observations = cycles.process_mapping.load_cutting_rpm_observations(samples, telemetry, {"c.h"})
        self.assertEqual(sorted(epoch for _, epoch, _, _ in observations["c.h"]), [110, 111, 113, 115])
        self.assertEqual(cycles.process_mapping.nc_tool_rpms("37 TOOL CALL 22 Z S5000 ; S10000\n40 TOOL CALL 23 Z"),
                         {22: {5000}, 23: set()})

    def test_programmed_dwell_metadata_and_sample_labels(self):
        """Recognize positive DWELL commands, including the cycle header observed by the controller."""
        nc_root = self.root / "nc"
        nc_root.mkdir()
        (nc_root / "C.H").write_text(
            "0 BEGIN PGM C MM\n18 PLANE RESET STAY\n"
            "19 CYCL DEF 9.0 DWELL TIME\n20 CYCL DEF 9.1 DWELL0\n"
            "9990 L X0\n9995 CYCL DEF 9.0 DWELL TIME\n9997 CYCL DEF 9.1 DWELL 240 ; comment\n"
            "9998 L X1\n9999 END PGM C MM\n", encoding="utf-8",
        )
        candidate, = cycles.nc_index(nc_root)["c.h"]
        self.assertEqual(candidate["dwell_labels"], {9995, 9997})
        self.assertEqual(candidate["nc_last_line"], 9998)
        self.assertEqual(candidate["plane_reset_labels"], {18})
        source = self.root / "dwell_samples.csv"
        fields = ["id", "work_order_no", "program_name", "epoch", "program_line", "run_seconds_inc", "cut_seconds_inc", "tool_no"]
        with source.open("w", encoding="utf-8", newline="") as output:
            writer = csv.DictWriter(output, fieldnames=fields)
            writer.writeheader()
            for i, (epoch, label) in enumerate(((100, 9990), (103, 18), (106, 9995), (109, 9998))):
                writer.writerow(dict(id=i, work_order_no="JOB", program_name="C.H", epoch=epoch, program_line=label,
                                     run_seconds_inc=3, cut_seconds_inc=3, tool_no=22))
        provisional, _, _ = cycles.detect_segments(
            source, {"c.h"}, dwell_lines={"c.h": candidate["dwell_labels"]}, work_order="JOB",
        )
        _, tail = provisional["c.h"]
        self.assertEqual(tail["observed_dwell_labels"], {9995})

    def test_cutting_only_supplies_tool_evidence(self):
        """Keep preparation and idle tools out of direct process matching."""
        current = segment(0, 100, 1, 50)
        for epoch, tool, run, cut in ((10, 26, 20, 0), (30, 22, 3, 3), (31, 99, 0, 0)):
            cycles.add_sample(current, {"epoch": epoch, "line": 9999, "run_seconds_inc": run,
                                        "cut_seconds_inc": cut, "tool_no": tool})
        self.assertEqual(current["machining_tools"], {22})

    def test_point_observation_does_not_anchor_two_touching_executions(self):
        """Keep one timestamp from confirming both records at a shared boundary."""
        records = [
            {"program_name": "C.H", "started_epoch": 10, "ended_epoch": 20, "_sequence": 0},
            {"program_name": "C.H", "started_epoch": 20, "ended_epoch": 30, "_sequence": 1},
        ]
        span = cycles.process_mapping.execution_span("C.H", 20, 20, {"c.h": records})
        self.assertEqual(span, [])

    def test_short_reset_cannot_merge_different_processes(self):
        """Keep separate short resets whose source NC files differ."""
        first = segment(0, 1000, 80, 1000)
        second = segment(1001, 1100, 90, 99, "line_reset", 80)
        candidates = [{"process_folder": "P", "source_file": "P/A.H", "call_returns": [(70, 82, 13, 19, 88, 95)]},
                      {"process_folder": "Q", "source_file": "Q/A.H"}]
        first["mapping"] = ("P", "P/A.H", "tool_number", "")
        second["mapping"] = ("Q", "Q/A.H", "tool_number", "")
        resolved, events = cycles.resolve_program_cycles([first, second], candidates)
        self.assertEqual([item["run_seconds"] for item in resolved], [1000, 99])
        self.assertEqual(events[0]["event"], "new_cycle")

    def test_confirmed_subroutine_return_merges_with_same_process(self):
        """Keep an observed call and return together even if the return segment exceeds 300 seconds."""
        first = segment(0, 1000, 80, 1000)
        second = segment(1001, 1400, 90, 399, "line_reset", 80)
        candidates = [{"process_folder": "P", "source_file": "P/A.H", "call_returns": [(70, 82, 13, 19, 88, 95)]}]
        first["mapping"] = second["mapping"] = ("P", "P/A.H", "tool_number", "")
        resolved, events = cycles.resolve_program_cycles([first, second], candidates)
        self.assertEqual([item["run_seconds"] for item in resolved], [1399])
        self.assertEqual(events[0]["event"], "subroutine_return_merged")

    def write_samples(self, observations):
        """Write chronological controller observations for segmentation tests."""
        source = self.root / "samples.csv"
        with source.open("w", encoding="utf-8", newline="") as output:
            writer = csv.DictWriter(output, fieldnames=["id", "work_order_no", "program_name", "epoch", "program_line", "run_seconds_inc", "cut_seconds_inc", "tool_no"])
            writer.writeheader()
            writer.writerows(dict(id=i, work_order_no="JOB", program_name=name, epoch=epoch, program_line=line,
                                  run_seconds_inc=seconds, cut_seconds_inc=seconds, tool_no=22)
                             for i, (name, epoch, line, seconds) in enumerate(observations))
        return source

    def resolve_sample_cycles(self, observations, body_start=68, nc_last_line=688, call_returns=()):
        """Run detection and cycle resolution for one uniquely mapped NC file."""
        provisional, _, total = cycles.detect_segments(self.write_samples(observations), {"a.h"}, work_order="JOB")
        segments = provisional["a.h"]
        for item in segments:
            item["mapping"] = ("P", "P/A.H", "unique_filename", "")
        candidate = {"source_file": "P/A.H", "body_start_label": body_start, "nc_last_line": nc_last_line,
                     "call_returns": call_returns}
        resolved, events = cycles.resolve_program_cycles(segments, [candidate])
        self.assertEqual(sum(item["run_seconds"] for item in resolved), total)
        return resolved, events

    def test_short_line_decrease_keeps_separate_runs(self):
        """Keep the two 104-second SS89 observations separate."""
        rows = [("A.H", 100, 21, 0), ("A.H", 204, 457, 104),
                ("A.H", 210, 18, 0), ("A.H", 314, 688, 104)]
        resolved, events = self.resolve_sample_cycles(rows)
        self.assertEqual([item["run_seconds"] for item in resolved], [104, 104])
        self.assertEqual(resolved[1]["boundary_reason"], "line_reset")
        self.assertEqual(events[0]["event"], "new_cycle")

    def test_forward_line_after_program_revisit_starts_another_segment(self):
        """Split the p39 visit even though the line number increases."""
        rows = [("A.H", 100, 30, 0), ("A.H", 130, 71, 30), ("MAIN PGM.H", 200, 10, 7),
                ("A.H", 2000, 5877, 0), ("A.H", 2942, 29687, 942)]
        resolved, _ = self.resolve_sample_cycles(rows, nc_last_line=29687)
        self.assertEqual([item["run_seconds"] for item in resolved], [30, 942])
        self.assertEqual(resolved[1]["boundary_reason"], "program_visit_change")

    def test_prebody_visit_is_separate_from_later_machining(self):
        """Preserve SR2's separate 220-second pre-body visit for review."""
        rows = [("A.H", 100, 36, 0), ("A.H", 320, 65, 220), ("MAIN PGM.H", 330, 10, 0),
                ("A.H", 438, 24, 0), ("A.H", 441, 69, 3), ("A.H", 460, 688, 19)]
        resolved, _ = self.resolve_sample_cycles(rows)
        self.assertEqual([item["run_seconds"] for item in resolved], [220, 22])
        self.assertEqual([item["preparation_only"] for item in resolved], [True, False])

    def test_possible_resume_does_not_match_a_prebody_label_call(self):
        """Flag the a12 jump back to its previous body location for review."""
        rows = [("A.H", 100, 45, 0), ("A.H", 200, 497503, 100), ("MAIN PGM.H", 220, 10, 0),
                ("A.H", 260, 30, 0), ("A.H", 306, 30, 46), ("A.H", 310, 14, 0),
                ("A.H", 344, 497503, 0), ("A.H", 500, 827351, 156)]
        resolved, _ = self.resolve_sample_cycles(rows, nc_last_line=827352,
                                                 call_returns=[(0, 32, 13, 19, 36, 69)])
        self.assertEqual([item["run_seconds"] for item in resolved], [100, 46, 156])
        self.assertEqual(resolved[-1]["review_reason"], "resume_uncertain")

    def test_gap_and_missing_line_do_not_create_a_restart(self):
        """Carry forward the last valid line across a time gap or missing sample."""
        rows = [("A.H", 100, 30, 3), ("A.H", 103, 790, 3), ("A.H", 200, "", 3),
                ("A.H", 1000, 1000, 3), ("A.H", 1003, 1100, 3)]
        resolved, _ = self.resolve_sample_cycles(rows, nc_last_line=1100)
        self.assertEqual([item["run_seconds"] for item in resolved], [15])


if __name__ == "__main__":
    unittest.main()
