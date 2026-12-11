"""Check direct NC feature aggregation against the detailed CSV workflow."""

import csv
import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from predict_nc_times import TIME_FEATURE, summarize_program, summarize_program_from_csv

import nc_parse_structured as parser
from build_program_features import build_program_features
from common.model2_training import aggregate_feed_time, cached_feed_time_minutes


class DirectNCFeaturesTest(unittest.TestCase):
    def test_csv_and_direct_features_match(self):
        """Compare a program containing rapid moves, Q feeds, rotary moves and a cycle."""
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "input" / "pocket" / "Q.H"
            source.parent.mkdir(parents=True)
            source.write_text("\n".join([
                "0 BEGIN PGM Q MM", "1 TOOL CALL 20 Z S5400", "2 FN 0:Q2=1000",
                "3 L X0 Y0 Z0 A0 C0 F MAX", "4 L X2 FQ2", "5 L A+45 C+20",
                "6 L X5 F0", "7 L X6 F MAX", "8 CYCL DEF 203 UNIVERSAL DRILLING ~",
                "Q201=-25 ~", "Q206=120", "9 L Z-6 FQ2 M99", "10 L Z0 F MAX",
                "11 PLANE RESET STAY", "12 L X0 Y0 Z0", "13 L X3 FQ99", "14 END PGM Q MM",
            ]), encoding="ascii")
            actual = summarize_program(source, "pocket")
            csv_mode = summarize_program_from_csv(source, "pocket")
            self.assertEqual(list(root.iterdir()), [root / "input"])
            parsed = root / "parsed"
            with patch.object(parser, "SOURCE", source), patch.object(parser, "OUTPUT", parsed / "pocket" / "Q"):
                parser.parse_file()
            basic, engineered = root / "basic.csv", root / "engineered.csv"
            build_program_features(parsed, basic, engineered_output=engineered)
            expected = {}
            for path in (basic, engineered):
                with path.open(encoding="utf-8-sig", newline="") as file:
                    expected.update(next(csv.DictReader(file)))
            feed = aggregate_feed_time(parsed / "pocket" / "Q" / "Q.H_nc_blocks.csv")
            expected[TIME_FEATURE] = cached_feed_time_minutes(feed)
            expected["feed_time_coverage"] = feed["feed_time_coverage"]
            for result in (actual, csv_mode):
                for key, value in expected.items():
                    got = result[key]
                    if isinstance(got, (int, float)):
                        self.assertTrue(math.isclose(float(value), got, rel_tol=1e-10, abs_tol=1e-10), key)
                    else:
                        self.assertEqual(value, got, key)


if __name__ == "__main__":
    unittest.main()
