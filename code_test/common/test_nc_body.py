"""Verify begin-marker extraction and label-span accounting with small source examples."""

from pathlib import Path
import sys
import unittest

CODE_ROOT = Path(__file__).resolve().parents[1]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from common.nc_body import body_span_ratio, find_body_start


class BodyStartTests(unittest.TestCase):
    """Check the provisional supported templates and explicit fallback conditions."""

    def test_supported_markers_skip_tolerance_setup_and_select_xyz_approach(self):
        """Select the first XYZ move after either known marker, not rotational or setup commands."""
        for marker in ("3D_begin.txt", "2Ddrill_begin.txt"):
            with self.subTest(marker=marker):
                result = find_body_start([
                    "24 L Z1499 R0 F MAX M91\n",
                    f"64 ; --- files_x\\Jobfiles\\{marker} ---\n",
                    "65 CYCL DEF 32.0 TOLERANCE\n",
                    "66 L A+0 C+0 F2000\n",
                    "67 ; L X999 is a comment\n",
                    "68 L X10 Y20 R0 F MAX M3\n",
                ])
                self.assertEqual(result["body_start_label"], 68)
                self.assertEqual(result["body_start_marker"], marker)

    def test_multiple_markers_use_the_first_approach(self):
        """Keep the first body's approach when multiple operations occur in one file."""
        result = find_body_start([
            "64 ; 3D_begin.txt", "68 L X10 Y20 F MAX",
            "278 ; 3D_begin.txt", "282 L X30 Y40 F MAX",
        ])
        self.assertEqual(result["body_start_label"], 68)

    def test_unknown_first_marker_does_not_skip_to_a_known_later_operation(self):
        """Flag an unsupported first operation instead of silently dropping it from the denominator."""
        result = find_body_start([
            "64 ; future_begin.txt", "68 L X10 F MAX",
            "278 ; 3D_begin.txt", "282 L X30 F MAX",
        ])
        self.assertIsNone(result["body_start_label"])
        self.assertEqual(result["body_start_method"], "unsupported_begin_marker")

    def test_missing_approach_does_not_skip_to_a_later_begin_marker(self):
        """Leave the first body unresolved if it contains no XYZ approach before the next body."""
        result = find_body_start([
            "64 ; 3D_begin.txt", "65 CYCL DEF 32.0 TOLERANCE",
            "278 ; 3D_begin.txt", "282 L X30 F MAX",
        ])
        self.assertIsNone(result["body_start_label"])
        self.assertEqual(result["body_start_method"], "approach_not_found")

    def test_control_flow_and_missing_marker_are_explicit(self):
        """Do not infer a body across a subprogram call or without a known marker."""
        result = find_body_start(["64 ; 3D_begin.txt", "65 CALL PGM OTHER.H", "68 L X10 F MAX"])
        self.assertEqual(result["body_start_method"], "unresolved_control_flow")
        result = find_body_start(["68 L X10 F MAX"])
        self.assertEqual(result["body_start_method"], "marker_not_found")

    def test_body_span_handles_preparation_partial_start_and_early_end(self):
        """Count both missing boundaries and bound overshooting final observations to 100%."""
        self.assertEqual(body_span_ratio(30, 1100, 1100, 101), 1.0)
        self.assertEqual(body_span_ratio(151, 1100, 1100, 101), 0.95)
        self.assertLess(body_span_ratio(152, 1100, 1100, 101), 0.95)
        self.assertEqual(body_span_ratio(30, 600, 1100, 101), 0.5)
        self.assertEqual(body_span_ratio(30, 90, 1100, 101), 0.0)
        self.assertEqual(body_span_ratio(30, 1200, 1100, 101), 1.0)
        self.assertIsNone(body_span_ratio(30, 1100, 1100, None))


if __name__ == "__main__":
    unittest.main()
