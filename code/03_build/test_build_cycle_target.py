# 실행 명령 (CMD)
# python -B "D:\toolpath\code\03_build\test_build_cycle_target.py"

"""Check start-aware Target selection without regenerating analysis files."""

from pathlib import Path
import unittest

import build_cycle_target as target


def cycle(program_id="P/A.H", cycle_no=1, start_line=0, last_line=10000, nc_last_line=10000, seconds=600, body_start_label=None):
    """Create a complete cycle fixture with configurable observation boundaries."""
    process, name = program_id.rsplit("/", 1)
    return {
        "work_order": "JOB", "program_id": program_id, "program_file": name,
        "process_folder": process, "cycle_no": str(cycle_no),
        "start_epoch": str(cycle_no * 1000), "run_seconds": str(seconds),
        "start_line": str(start_line), "last_line": str(last_line),
        "max_line": str(last_line), "nc_last_line": str(nc_last_line),
        "mapping_method": "unique_filename",
        "body_start_label": str(body_start_label) if body_start_label is not None else "",
        "body_start_method": "first_begin_marker_first_xyz_move" if body_start_label is not None else "marker_not_found",
    }


class ObservedSpanTests(unittest.TestCase):
    """Verify incomplete starts, the 95% boundary, and representative-cycle rules."""

    def test_late_single_cycle_is_excluded_despite_reaching_the_end(self):
        """Exclude the S52 case while keeping a separate complete program."""
        rows = [
            cycle("A+30 정삭/S52.H", start_line=62952, last_line=726349, nc_last_line=726350),
            cycle("P/COMPLETE.H"),
        ]
        targets, audit = target.evaluate_cycles(rows, Path("."))
        self.assertEqual([row["program_id"] for row in targets], ["P/COMPLETE.H"])
        partial = next(row for row in audit if row["program_file"] == "S52.H")
        self.assertEqual(partial["invalid_reason"], "insufficient_observed_line_span")
        self.assertFalse(partial["used_in_target"])
        self.assertAlmostEqual(partial["observed_line_span_percent"], 91.333, places=4)

    def test_next_valid_cycle_is_selected_after_an_incomplete_start(self):
        """Choose the next complete cycle when the first misses too much of the start."""
        targets, audit = target.evaluate_cycles([
            cycle(cycle_no=1, start_line=1000, seconds=300),
            cycle(cycle_no=2, start_line=30, seconds=1200),
        ], Path("."))
        self.assertEqual(targets[0]["run_minutes_total"], 20.0)
        self.assertEqual([row["used_in_target"] for row in audit], [False, True])

    def test_possible_resume_requires_review_even_with_full_observed_span(self):
        """Hold the possible resume out of automatic targets even if the span is 100 percent."""
        unconfirmed = cycle(seconds=300)
        unconfirmed["review_reason"] = "resume_uncertain"
        targets, audit = target.evaluate_cycles([unconfirmed, cycle(cycle_no=2)], Path("."))
        self.assertEqual(audit[0]["invalid_reason"], "resume_uncertain")
        self.assertEqual([row["used_in_target"] for row in audit], [False, True])
        self.assertEqual(targets[0]["run_minutes_total"], 10.0)

    def test_span_threshold_uses_unrounded_values(self):
        """Accept exactly 95% and reject a smaller span even if it displays as 95%."""
        targets, audit = target.evaluate_cycles([
            cycle(cycle_no=1, start_line=500001, last_line=10000000, nc_last_line=10000000),
            cycle(cycle_no=2, start_line=500000, last_line=10000000, nc_last_line=10000000),
        ], Path("."))
        self.assertEqual([row["valid_cycle"] for row in audit], [False, True])
        self.assertEqual(audit[0]["observed_line_span_percent"], 95.0)
        self.assertEqual(targets[0]["valid_cycle_count"], 1)

    def test_first_valid_is_kept_instead_of_the_closest_to_100_percent(self):
        """Preserve the first valid S3 run despite a slightly later final observation."""
        targets, audit = target.evaluate_cycles([
            cycle(cycle_no=1, start_line=36, last_line=841799, nc_last_line=841803, seconds=17802),
            cycle(cycle_no=2, start_line=14, last_line=841802, nc_last_line=841803, seconds=19949),
        ], Path("."))
        self.assertEqual(targets[0]["run_minutes_total"], 296.7)
        self.assertEqual([row["used_in_target"] for row in audit], [True, False])

    def test_body_rule_replaces_full_program_rule_for_short_programs(self):
        """Keep S60's full body observation even though its original span is below 95%."""
        targets, audit = target.evaluate_cycles([
            cycle(start_line=32, last_line=84, nc_last_line=84, seconds=142, body_start_label=60),
        ], Path("."))
        self.assertEqual(targets[0]["run_minutes_total"], round(142 / 60, 4))
        self.assertLess(audit[0]["observed_line_span_percent"], 95)
        self.assertEqual(audit[0]["body_observed_line_span_percent"], 100.0)
        self.assertEqual(audit[0]["coverage_basis"], "body")
        self.assertEqual(audit[0]["invalid_reason"], "")

    def test_incomplete_body_still_excludes_a_cycle_started_during_preparation(self):
        """Reject an early-starting but interrupted body without using the full-program threshold."""
        _, audit = target.evaluate_cycles([
            cycle(cycle_no=1, start_line=30, last_line=600, nc_last_line=1100, body_start_label=101),
            cycle(cycle_no=2, start_line=30, last_line=1100, nc_last_line=1100, body_start_label=101),
        ], Path("."))
        self.assertEqual(audit[0]["body_observed_line_span_percent"], 50.0)
        self.assertEqual(audit[0]["invalid_reason"], "insufficient_body_observed_line_span")
        self.assertEqual([row["used_in_target"] for row in audit], [False, True])

    def test_unsupported_marker_retains_the_full_program_fallback(self):
        """Keep the original observation threshold and expose the fallback basis when no body start exists."""
        partial = cycle(start_line=1000)
        partial["body_start_method"] = "unsupported_begin_marker"
        _, audit = target.evaluate_cycles([partial, cycle(cycle_no=2)], Path("."))
        self.assertEqual(audit[0]["coverage_basis"], "full_program_fallback")
        self.assertEqual(audit[0]["body_observed_line_span_percent"], "")
        self.assertEqual(audit[0]["invalid_reason"], "insufficient_observed_line_span")


if __name__ == "__main__":
    unittest.main()
