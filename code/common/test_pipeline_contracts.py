from __future__ import annotations

import csv
import json
import importlib.util
import os
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch


CODE_ROOT = Path(__file__).resolve().parents[1]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from common.paths import ANALYSIS_DIR_NAME, DatasetPaths, get_feature_engineering_root, get_model_paths  # noqa: E402


def load_module(name: str, relative_path: str):
    """Load a project script whose folder name is not a Python identifier."""
    path = CODE_ROOT / relative_path
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


FEATURES = load_module("test_build_program_features", "03_build/build_program_features.py")
ENGINEERED = load_module("test_build_nc_engineered_features", "03_build/build_nc_engineered_features.py")
PARSER = load_module("test_nc_parse_structured", "01_nc/nc_parse_structured.py")
NORMALIZER = load_module("test_normalize_nc_structure", "01_nc/normalize_nc_structure.py")
ACCELERATION = load_module("test_build_acceleration_features", "03_build/build_acceleration_features.py")
MATCHING = load_module("test_build_nc_telemetry_match", "03_build/build_nc_telemetry_match.py")
MODEL1 = load_module("test_train_model1", "05_model/model1/train_model1.py")
MODEL1_VISUALIZER = load_module("visualize_model1", "99_archive/model_experiments/visualize_model1.py")
MODEL2_DATASET = load_module("test_build_model2_training_dataset", "03_build/build_model2_training_dataset.py")
MODEL2 = load_module("test_train_model2", "99_archive/model_experiments/train_model2.py")
MODEL2_VISUALIZER = load_module("test_visualize_model2", "99_archive/model_experiments/visualize_model2.py")
PIPELINE = load_module("test_run_toolpath_pipeline", "common/run_toolpath_pipeline.py")
PROGRESS = load_module("test_build_process_progress", "common/build_process_progress.py")
TARGET = load_module("test_build_program_machining_time", "99_archive/build_program_machining_time.py")
DATASET = load_module("test_build_training_dataset", "03_build/build_training_dataset.py")
TARGET_MAPPING = load_module("test_build_target_with_process", "99_archive/build_target_with_process.py")
SOURCE_VALIDATION = load_module("test_validate_source_data", "02_validate/validate_source_data.py")
PREPROCESSING_VALIDATION = load_module("test_validate_preprocessing_data", "02_validate/validate_preprocessing_data.py")
PARSE_VALIDATION = load_module("test_validate_nc_parsing", "02_validate/validate_nc_parsing.py")
CYCLE_DETECTION = load_module("test_detect_program_cycles", "02_validate/detect_program_cycles.py")
CYCLE_TARGET = load_module("test_build_cycle_target", "03_build/build_cycle_target.py")
TARGET_REVIEW = load_module("test_build_automatic_target_review", "03_build/build_automatic_target_review.py")


def write_csv(path: Path, fields: list[str], rows: list[dict]) -> None:
    """Write a small UTF-8 CSV fixture."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


class FeatureTests(unittest.TestCase):
    def test_axis_changes_and_embedded_m_codes(self):
        """Count modal A/C changes and both standalone and embedded M-codes."""
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            block_path = root / "blocks.csv"
            write_csv(
                block_path,
                ["move_distance", "feed_rate", "x", "y", "z", "a", "c"],
                [
                    {"move_distance": 1, "feed_rate": 100, "x": 0, "y": 0, "z": 0, "a": 0, "c": ""},
                    {"move_distance": 1, "feed_rate": 100, "x": 1, "y": 0, "z": 0, "a": 0, "c": ""},
                    {"move_distance": 1, "feed_rate": 100, "x": 2, "y": 0, "z": 0, "a": 10, "c": 5},
                ],
            )
            block_stats = FEATURES.aggregate_blocks(block_path)
            self.assertEqual(block_stats["a_axis_move_count"], 2)
            self.assertEqual(block_stats["c_axis_move_count"], 1)

            event_path = root / "events.csv"
            write_csv(
                event_path,
                ["event_type", "spindle_speed"],
                [
                    {"event_type": "M_CODE", "spindle_speed": ""},
                    {"event_type": "M_CODE_EMBEDDED", "spindle_speed": ""},
                ],
            )
            self.assertEqual(FEATURES.aggregate_events(event_path)["m_code_count"], 2)


class NCParsingValidationTests(unittest.TestCase):
    def test_diagnostics_warn_but_stale_headers_and_wrong_coverage_fail(self):
        """Check saved parsing outputs without calling the NC parser."""
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source_root, parsed_root = root / "raw", root / "parsed"
            source = source_root / "P" / "A.H"
            source.parent.mkdir(parents=True)
            source.write_bytes(b"fixture")
            folder = parsed_root / "P" / "A"
            metadata = dict(file_name="A.H", line_count=3, motion_block_count=1, event_count=0,
                            unknown_count=0, source_size_bytes=source.stat().st_size, known_distance_count=1,
                            unresolved_distance_count=0, distance_known_ratio=1, total_move_distance=0)
            saved = dict(metadata, relative_path="P\\A.H", status="ok", error="")
            stats_path = parsed_root / "_관리" / "nc_parsing_statistics.csv"
            write_csv(stats_path, list(saved), [saved])
            block = dict(coordinate_frame="workpiece", coordinate_frame_id="W1",
                         line_no=2, move_distance_status="computed", move_distance=0)
            data = {"file_metadata.csv": [metadata], "nc_blocks.csv": [block],
                    "parse_errors.csv": [{"line_no": 2, "raw_text": "", "error": "unresolved_axis_parameter: A+Q120"}]}
            for suffix, fields in PARSE_VALIDATION.FILE_FIELDS.items():
                write_csv(folder / f"A.H_{suffix}", sorted(fields), data.get(suffix, []))
            programs, totals, findings = PARSE_VALIDATION.validate_outputs(source_root, parsed_root)
            self.assertEqual((programs, totals["known_distance_count"]), (1, 1))
            self.assertEqual([(row["severity"], row["check"]) for row in findings], [("warning", "error")])

            legacy_columns = sorted(PARSE_VALIDATION.FILE_FIELDS["nc_blocks.csv"] - {"coordinate_frame_id"})
            write_csv(folder / "A.H_nc_blocks.csv", legacy_columns, [{k: block[k] for k in block if k in legacy_columns}])
            write_csv(stats_path, list(saved), [dict(saved, distance_known_ratio=0)])
            _, _, findings = PARSE_VALIDATION.validate_outputs(source_root, parsed_root)
            self.assertEqual({row["check"] for row in findings if row["severity"] == "error"},
                             {"nc_blocks.csv", "file_metadata.csv"})


class NCParameterTests(unittest.TestCase):
    def test_workpiece_frame_local_ranges(self):
        """Separate changed frames while keeping no-op transforms and machine excursions distinct."""
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / "TEST.H"
            output = root / "output"
            source.write_text(
                "0 BEGIN PGM TEST MM\n"
                "1 CYCL DEF 7.0 DATUM SHIFT\n"
                "2 CYCL DEF 7.1 X0\n"
                "3 CYCL DEF 7.2 Y0\n"
                "4 CYCL DEF 7.3 Z0\n"
                "5 PLANE RESET STAY\n"
                "6 L X100 Y100 Z100 F1000\n"
                "7 L X110 Y104\n"
                "8 CYCL DEF 7.0 DATUM SHIFT\n"
                "9 CYCL DEF 7.1 IX0\n"
                "10 CYCL DEF 7.2 IY0\n"
                "11 CYCL DEF 7.3 IZ0\n"
                "12 PLANE SPATIAL SPA0 SPB0 SPC0 STAY\n"
                "13 L X120 Y108\n"
                "14 L Z1499 F MAX M91\n"
                "15 L X130 Y112 Z100 F1000\n"
                "16 CYCL DEF 7.0 DATUM SHIFT\n"
                "17 CYCL DEF 7.1 IX100\n"
                "18 CYCL DEF 7.2 IY0\n"
                "19 CYCL DEF 7.3 IZ0\n"
                "20 PLANE SPATIAL SPA0 SPB20 SPC0 STAY\n"
                "21 L X0 Y0 Z0 F1000\n"
                "22 L X3 Y2 Z1\n"
                "23 PLANE SPATIAL SPA0 SPB20 SPC0 STAY\n"
                "24 L X6 Y4 Z2\n"
                "25 CALL LBL 1\n"
                "26 L X1000 Y1000 Z1000 F1000\n"
                "27 L X1004 Y1003 Z1001\n"
                "28 END PGM TEST MM\n",
                encoding="latin-1",
            )
            with patch.object(PARSER, "SOURCE", source), patch.object(PARSER, "OUTPUT", output):
                PARSER.parse_file()
            block_path = output / "TEST.H_nc_blocks.csv"
            with block_path.open(encoding="utf-8-sig", newline="") as handle:
                blocks = {row["nc_label"]: row for row in csv.DictReader(handle)}
            for label in ("6", "7", "13", "15"):
                self.assertEqual(blocks[label]["coordinate_frame_id"], "W1")
            self.assertEqual(blocks["14"]["coordinate_frame_id"], "M1")
            for label in ("21", "22", "24"):
                self.assertEqual(blocks[label]["coordinate_frame_id"], "W2")
            for label in ("26", "27"):
                self.assertEqual(blocks[label]["coordinate_frame_id"], "W3")
            self.assertAlmostEqual(float(blocks["13"]["move_distance"]), 116 ** 0.5)
            self.assertEqual(blocks["21"]["move_distance"], "")
            self.assertEqual(blocks["26"]["move_distance"], "")
            stats = FEATURES.aggregate_blocks(block_path)
            self.assertEqual(stats["workpiece_frame_count"], 3)
            self.assertEqual((stats["x_local_range_max"], stats["y_local_range_max"], stats["z_local_range_max"]), (30.0, 12.0, 2.0))

    def test_cycles_dwell_axis_commands_and_distance_coverage(self):
        """Preserve cycle parameters, missing coordinates and single-file output names."""
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / "P58.H"
            output = root / "output"
            source.write_text(
                "0 BEGIN PGM P58 MM\n"
                "1 ; JOB NO :\n"
                "2 ; Date : 2026.10.08\n"
                "3 TOOL CALL 32 Z S100\n"
                "4 L X0 Y0 Z0 A0 C0 F1000\n"
                "5 L A10 C20 F2000\n"
                "6 L A+Q120 C+Q122\n"
                "7 L A10 C20\n"
                "8 L X1 F100\n"
                "9 CYCL DEF 207 RIGID TAPPING NEW~\n"
                "  Q200=5 ; CLEARANCE~\n"
                "  Q201=-18 ; DEPTH~\n"
                "  Q239=+1.5 ; PITCH\n"
                "10 L X1 Y0 R0 F MAX M99\n"
                "11 L X2 Y0 R0 F MAX M99\n"
                "12 CYCL DEF 203 UNIVERSAL DRILLING~\n"
                "  Q201=-25 ~\n"
                "  Q206=120 ; FEED\n"
                "13 L X3 Y0 R0 F MAX M99\n"
                "14 CYCL DEF 9.0 DWELL TIME\n"
                "15 CYCL DEF 9.1 DWELL240\n"
                "16 END PGM P58 MM\n",
                encoding="latin-1",
            )
            with patch.object(PARSER, "SOURCE", source), patch.object(PARSER, "OUTPUT", output):
                metadata = PARSER.parse_file()
            self.assertEqual(metadata["work_order_no"], "")
            self.assertEqual(metadata["date"], "2026.10.08")
            self.assertEqual(metadata["distance_known_ratio"], 0.8)
            self.assertEqual({path.name for path in output.glob("*.csv")}, {
                "P58.H_nc_blocks.csv", "P58.H_nc_events.csv", "P58.H_nc_unparsed.csv",
                "P58.H_parse_errors.csv", "P58.H_file_metadata.csv",
            })
            block_path = output / "P58.H_nc_blocks.csv"
            event_path = output / "P58.H_nc_events.csv"
            with block_path.open(encoding="utf-8-sig", newline="") as handle:
                blocks = {row["nc_label"]: row for row in csv.DictReader(handle)}
            self.assertEqual(blocks["10"]["feed_rate"], "F MAX")
            self.assertEqual(blocks["10"]["cycle_feed_rate"], "150.0")
            self.assertEqual(blocks["10"]["cycle_feed_source"], "nominal_S_times_Q239")
            self.assertEqual(blocks["10"]["cycle_depth"], "-18.0")
            self.assertEqual(blocks["10"]["is_cutting"], "")
            self.assertEqual(blocks["11"]["move_distance"], "1.0")
            self.assertEqual(blocks["13"]["cycle_call_no"], "203")
            self.assertEqual(blocks["13"]["cycle_feed_rate"], "120.0")
            self.assertEqual(blocks["13"]["cycle_feed_source"], "Q206")
            self.assertEqual((blocks["6"]["a_commanded"], blocks["6"]["a"]), ("1", ""))
            stats = FEATURES.aggregate_blocks(block_path)
            self.assertEqual((stats["distance_known_count"], stats["distance_unresolved_count"]), (4, 1))
            self.assertEqual(stats["distance_known_ratio"], 0.8)
            self.assertEqual((stats["a_axis_command_count"], stats["a_axis_move_count"], stats["a_axis_unresolved_count"]), (4, 1, 1))
            event_stats = FEATURES.aggregate_events(event_path)
            self.assertEqual((event_stats["machining_cycle_definition_count"], event_stats["machining_cycle_call_count"]), (2, 3))
            self.assertEqual((event_stats["cycle_203_call_count"], event_stats["cycle_207_call_count"]), (1, 2))
            self.assertEqual(event_stats["cycle_depth_total"], 61.0)
            self.assertEqual(event_stats["cycle_feed_mean"], 140.0)
            self.assertEqual(event_stats["dwell_seconds"], 240.0)
            self.assertEqual(ENGINEERED.aggregate_blocks(block_path)["distance_per_command"], 0.75)

    def test_q_feed_axes_and_raw_matching(self):
        """Resolve local Q values consistently in both NC readers and report unknown values."""
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / "source"
            source.mkdir()
            (source / "A.H").write_text(
                "0 BEGIN PGM A MM\n"
                "1 FN 0:Q1=3000\n"
                "2 FN 0:Q2=1000\n"
                "3 L X0 Y0 Z0 A0 C90 F MAX\n"
                "4 L X1\n"
                "5 L Z-5 FQ2\n"
                "6 L X2 FQ1\n"
                "7 L X3\n"
                "8 FN 0:Q1=2500\n"
                "9 L X4 FQ1\n"
                "10 L X5\n"
                "11 L A+Q120 C+Q122\n"
                "12 FN 0:Q120=15\n"
                "13 FN 0:Q122=30\n"
                "14 L A-Q120 C+Q122\n"
                "15 L X6 FQ99\n"
                "16 L X7\n"
                "17 FN 0:Q1=Q99\n"
                "18 L X8 FQ1\n"
                "19 L X9 F2000\n"
                "20 L X+Q99\n"
                "21 L Y1\n"
                "22 L X11\n"
                "23 L X12\n"
                "24 \n"
                "25 END PGM A MM\n",
                encoding="latin-1",
            )
            output = root / "output"
            self.assertEqual(PARSER.parse_folder(source, output), 0)
            block_path = output / "A" / "A.H_nc_blocks.csv"
            with block_path.open(encoding="utf-8-sig", newline="") as handle:
                blocks = {row["nc_label"]: row for row in csv.DictReader(handle)}
            self.assertEqual([blocks[str(k)]["feed_rate"] for k in (3, 4, 5, 6, 7, 9, 10)],
                             ["F MAX", "", "1000.0", "3000.0", "3000.0", "2500.0", "2500.0"])
            self.assertEqual(blocks["5"]["feed_rate_command"], "FQ2")
            self.assertEqual(blocks["7"]["feed_rate_is_inherited"], "1")
            self.assertEqual(blocks["4"]["is_rapid"], "")
            self.assertEqual(blocks["5"]["is_rapid"], "0")
            self.assertEqual((blocks["11"]["a"], blocks["11"]["c"]), ("", ""))
            self.assertEqual((blocks["14"]["a"], blocks["14"]["c"]), ("-15.0", "30.0"))
            self.assertEqual([blocks[str(k)]["feed_rate"] for k in (15, 16, 18, 19)], ["", "", "", "2000.0"])
            self.assertEqual(blocks["15"]["is_rapid"], "")
            self.assertEqual([blocks[str(k)]["move_distance"] for k in (20, 21, 22, 23)], ["", "1.0", "", "1.0"])
            with (output / "A" / "A.H_parse_errors.csv").open(encoding="utf-8-sig", newline="") as handle:
                errors = [row["error"] for row in csv.DictReader(handle)]
            self.assertEqual(errors, ["unresolved_axis_parameter: A+Q120", "unresolved_axis_parameter: C+Q122",
                                      "unresolved_feed_parameter: FQ99", "unresolved_feed_parameter: FQ1",
                                      "unresolved_axis_parameter: X+Q99"])
            with (output / "A" / "A.H_nc_unparsed.csv").open(encoding="utf-8-sig", newline="") as handle:
                self.assertEqual(list(csv.DictReader(handle)), [])
            raw_feeds = {row["nc_label"]: str(row["feed_rate"]) for row in MATCHING.iter_raw_block_rows(block_path)}
            self.assertEqual(raw_feeds, {label: row["feed_rate"] for label, row in blocks.items()})
            stats = FEATURES.aggregate_blocks(block_path)
            self.assertEqual(stats["rapid_distance"], "")  # the only rapid XYZ move has unknown distance
            self.assertEqual(stats["feed_distance"], 12.0)
            self.assertEqual(stats["total_move_distance"], 16.0)

    def test_program_identifiers_coordinate_frames_and_block_local_rapid(self):
        """Do not treat identifiers or non-motion commands as positions or modal rapid feed."""
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / "source"
            source.mkdir()
            (source / "S53.H").write_text(
                "0 BEGIN PGM S53 MM\n"
                "1 CYCL DEF 7.1 X+100\n"
                "2 L Z1499 F MAX M91\n"
                "3 L Z1498 F MAX M91\n"
                "4 L X4000 F MAX M91\n"
                "5 L M128\n"
                "6 TOOL CALL 23 Z S13500\n"
                "7 L X10 Y20 Z30 F3000\n"
                "8 L X20 F MAX\n"
                "9 L X23\n"
                "10 L Y22\n"
                "11 L Z1499 F MAX M91\n"
                "12 L Z1497 F MAX M91\n"
                "13 L X25 Y23 Z31 F1000\n"
                "14 L X26\n"
                "15 END PGM S53 MM\n", encoding="latin-1",
            )
            (source / "A55.H").write_text(
                "0 BEGIN PGM A55 MM\n1 L Z0 F1000\n2 L A+5\n3 END PGM A55 MM\n", encoding="latin-1",
            )
            output = root / "output"
            self.assertEqual(PARSER.parse_folder(source, output), 0)
            block_path = output / "S53" / "S53.H_nc_blocks.csv"
            event_path = output / "S53" / "S53.H_nc_events.csv"
            with block_path.open(encoding="utf-8-sig", newline="") as handle:
                blocks = {row["nc_label"]: row for row in csv.DictReader(handle)}
            with event_path.open(encoding="utf-8-sig", newline="") as handle:
                events = {row["nc_label"]: row for row in csv.DictReader(handle)}
            self.assertNotIn("5", blocks)
            self.assertEqual(events["5"]["event_type"], "M_CODE")
            self.assertEqual(events["5"]["m_code"], "128.0")
            self.assertEqual([events[k]["spindle_speed"] for k in ("0", "6", "15")], ["", "13500.0", ""])
            self.assertEqual(blocks["2"]["x"], "")
            self.assertEqual(blocks["2"]["spindle_speed_effective"], "")
            self.assertEqual(blocks["7"]["spindle_speed_effective"], "13500.0")
            self.assertEqual(blocks["4"]["coordinate_frame"], "machine")
            self.assertEqual(blocks["7"]["coordinate_frame"], "workpiece")
            for label in ("2", "4", "7", "11", "13"):
                self.assertEqual(blocks[label]["move_distance"], "")
                self.assertEqual(blocks[label]["move_distance_status"], "unresolved_position")
            self.assertEqual(blocks["3"]["move_distance"], "1.0")
            self.assertEqual(blocks["8"]["feed_rate"], "F MAX")
            self.assertEqual(blocks["9"]["feed_rate"], "3000.0")
            self.assertEqual(blocks["9"]["feed_rate_source_line"], blocks["7"]["line_no"])
            raw_feeds = {row["nc_label"]: str(row["feed_rate"]) for row in MATCHING.iter_raw_block_rows(block_path)}
            self.assertEqual(raw_feeds, {label: row["feed_rate"] for label, row in blocks.items()})
            stats = FEATURES.aggregate_blocks(block_path)
            self.assertEqual(stats["workpiece_frame_count"], 1)
            self.assertEqual((stats["x_local_range_max"], stats["y_local_range_max"], stats["z_local_range_max"]), (16.0, 3.0, 1.0))
            self.assertEqual((stats["total_move_distance"], stats["rapid_distance"], stats["feed_distance"]), (19.0, 13.0, 6.0))
            self.assertEqual(FEATURES.aggregate_events(event_path)["spindle_mean"], 13500.0)
            self.assertEqual(ENGINEERED.aggregate_blocks(block_path)["direction_change_count"], 1)
            with (output / "S53" / "S53.H_file_metadata.csv").open(encoding="utf-8-sig", newline="") as handle:
                self.assertEqual(next(csv.DictReader(handle))["unresolved_distance_count"], "5")
            with (output / "A55" / "A55.H_nc_blocks.csv").open(encoding="utf-8-sig", newline="") as handle:
                rotary_blocks = list(csv.DictReader(handle))
            self.assertEqual(rotary_blocks[0]["a"], "")
            self.assertEqual(rotary_blocks[1]["a"], "5.0")
            self.assertEqual(rotary_blocks[1]["move_distance_status"], "rotary_only")


class TelemetryMatchingTests(unittest.TestCase):
    def test_cycle_details_supply_process_time_ranges(self):
        """Load process-aware telemetry ranges from detected program cycles."""
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "program_cycle_details.csv"
            write_csv(
                path,
                ["program_file", "program_id", "process_folder", "start_epoch", "end_epoch"],
                [{"program_file": "A.H", "program_id": "P/A.H", "process_folder": "P", "start_epoch": 10, "end_epoch": 20}],
            )
            mappings = MATCHING.load_process_mappings(path)
            self.assertEqual(mappings["a.h"][0], {"program_id": "p/a.h", "first_epoch": 10.0, "last_epoch": 20.0})

    def test_duplicate_program_telemetry_is_not_shared(self):
        """Assign duplicate filenames by process-aware execution time range."""
        samples = {
            "10": [{"epoch": "100"}],
            "20": [{"epoch": "200"}],
            "30": [{"epoch": "300"}],
        }
        mappings = [
            {"program_id": "p1/a.h", "first_epoch": 50.0, "last_epoch": 150.0},
            {"program_id": "p2/a.h", "first_epoch": 151.0, "last_epoch": 250.0},
        ]
        first = MATCHING.select_process_telemetry(samples, "P1/A.H", mappings, True)
        second = MATCHING.select_process_telemetry(samples, "P2/A.H", mappings, True)
        self.assertEqual(sum(map(len, first.values())), 1)
        self.assertEqual(sum(map(len, second.values())), 1)
        self.assertEqual(set(first), {"10"})
        self.assertEqual(set(second), {"20"})

    def test_single_confirmed_interval_still_limits_duplicate_telemetry(self):
        """Never attach samples outside the only confirmed interval or inside an unresolved overlap."""
        samples = {"10": [{"epoch": "110"}], "20": [{"epoch": "130"}], "30": [{"epoch": "300"}]}
        mapped = {"program_id": "p/a.h", "first_epoch": 100.0, "last_epoch": 150.0}
        result = MATCHING.select_process_telemetry(samples, "P/A.H", [mapped], True)
        self.assertEqual(set(result), {"10", "20"})
        unresolved = {"program_id": "", "first_epoch": 125.0, "last_epoch": 350.0}
        result = MATCHING.select_process_telemetry(samples, "P/A.H", [mapped, unresolved], True)
        self.assertEqual(set(result), {"10"})

    def test_cycle_mapping_loader_keeps_unresolved_intervals(self):
        """Preserve ambiguous time ranges as exclusion evidence for duplicate samples."""
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "program_cycle_details.csv"
            write_csv(path, ["program_file", "program_id", "process_folder", "start_epoch", "end_epoch"], [
                {"program_file": "A.H", "program_id": "A.H", "process_folder": "", "start_epoch": 10, "end_epoch": 20},
            ])
            self.assertEqual(MATCHING.load_process_mappings(path)["a.h"], [
                {"program_id": "", "first_epoch": 10.0, "last_epoch": 20.0},
            ])

    def test_missing_parsed_duplicate_does_not_disable_time_filter(self):
        """Count original NC duplicates rather than successful parsing outputs."""
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            raw = root / "source"
            for folder in ("P", "Q"):
                file = raw / folder / "A.H"
                file.parent.mkdir(parents=True)
                file.write_text("1 L X0\n", encoding="utf-8")
            parsed = root / "parsed"
            block = parsed / "P" / "A" / "A.H_nc_blocks.csv"
            block.parent.mkdir(parents=True)
            block.touch()
            samples = {"a.h": {"10": [{"epoch": "110"}], "20": [{"epoch": "300"}]}}
            mappings = {"a.h": [{"program_id": "p/a.h", "first_epoch": 100.0, "last_epoch": 150.0},
                                {"program_id": "q/a.h", "first_epoch": 250.0, "last_epoch": 350.0}]}
            with patch.object(MATCHING, "load_telemetry", return_value=samples), \
                    patch.object(MATCHING, "load_process_mappings", return_value=mappings), \
                    patch.object(MATCHING, "build_program_match", return_value={}) as match:
                MATCHING.build_folder(parsed, root / "telemetry.csv", root / "output", root / "cycles.csv", source_nc_root=raw)
            self.assertEqual(set(match.call_args.args[2]), {"10"})

    def test_event_label_is_not_unmatched(self):
        """Treat telemetry on an NC event label as matched."""
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            block_path = root / "A.H_nc_blocks.csv"
            event_path = root / "A.H_nc_events.csv"
            write_csv(
                block_path,
                ["file_name", "line_no", "nc_label", "feed_rate"],
                [{"file_name": "A.H", "line_no": 1, "nc_label": "10", "feed_rate": 100}],
            )
            write_csv(
                event_path,
                ["file_name", "line_no", "nc_label", "event_type"],
                [{"file_name": "A.H", "line_no": 2, "nc_label": "20", "event_type": "TOOL_CALL"}],
            )
            telemetry = {
                "10": [{"id": "1", "program_lines": "10", "feed_rate_target": "100"}],
                "20": [{"id": "2", "program_lines": "20", "feed_rate_target": "100"}],
                "30": [{"id": "3", "program_lines": "30", "feed_rate_target": "100"}],
            }
            output_dir = root / "output"
            summary = MATCHING.build_program_match(
                block_path, event_path, telemetry, output_dir, "P/A.H", "csv"
            )
            self.assertEqual(summary["unmatched_telemetry_rows"], 1)
            matched_path = output_dir / "A.H_nc_blocks_telemetry_match.csv"
            with matched_path.open(encoding="utf-8-sig") as handle:
                matched_rows = list(csv.DictReader(handle))
            self.assertEqual(len(matched_rows), 1)
            self.assertEqual(matched_rows[0]["program_id"], "P/A.H")
            self.assertEqual(matched_rows[0]["nc_row_key"], "A.H::1")
            self.assertEqual(matched_rows[0]["telemetry_id"], "1")
            self.assertNotIn("raw_text", matched_rows[0])

            raw_path = root / "A.H"
            raw_path.write_text("10 L X0 Y0 Z0 F100\n", encoding="latin-1")
            write_csv(
                root / "A.H_file_metadata.csv",
                ["source_path"],
                [{"source_path": raw_path}],
            )
            raw_output = root / "raw_output"
            raw_summary = MATCHING.build_program_match(
                block_path, event_path, telemetry, raw_output, "P/A.H", "raw"
            )
            self.assertEqual(raw_summary["nc_row_source"], "raw")
            with (raw_output / "A.H_nc_blocks_telemetry_match.csv").open(
                encoding="utf-8-sig"
            ) as handle:
                raw_rows = list(csv.DictReader(handle))
            self.assertEqual(raw_rows[0]["nc_row_key"], "A.H::1")
            self.assertEqual(raw_rows[0]["telemetry_id"], "1")


class CrossValidationTests(unittest.TestCase):
    def test_model2_pipeline_runs_both_validations_on_the_same_programs(self):
        """Keep every work order together in the grouped validation folds."""
        from common import model2_training as training

        datasets = [Path("model1_training_JOB_A.csv"), Path("model1_training_JOB_B.csv")]
        fields = [*training.PIPELINE_FEATURES, "program_id", "process_folder", training.PIPELINE_TARGET]
        rows = [
            {
                **dict.fromkeys(training.PIPELINE_FEATURES, "1"),
                "program_id": f"P/A{index}.H",
                "process_folder": "P",
                training.PIPELINE_TARGET: "2",
                "_work_order": job,
            }
            for index, job in enumerate(("JOB_A", "job_a", "JOB_A", "JOB_B", "JOB_B", "JOB_B"))
        ]
        with (
            patch.object(training, "require_training_datasets", return_value=datasets),
            patch.object(training, "load_training_datasets", return_value=(fields, rows)),
            patch.object(training, "load_pipeline_feed_times", return_value=[1.0] * len(rows)),
        ):
            config, metadata, _, _, _, splits, _ = training.load_pipeline_inputs(datasets, Path("analysis"))

        self.assertEqual(config["validation_folds"], {"kfold": 5, "group-kfold": 2})
        groups = []
        for folds in splits.values():
            self.assertEqual(sorted(index for fold in folds for index in fold), list(range(len(rows))))
        for fold in splits["group-kfold"]:
            groups.append({metadata[index]["work_order"].upper() for index in fold})
        self.assertCountEqual(groups, [{"JOB_A"}, {"JOB_B"}])

    def test_model1_explicit_training_paths_ignore_backup_and_require_selected_files(self):
        """Use only the CSV files named by the integrated training command."""
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp).resolve()
            data = get_model_paths(root, "model1").datasets_root
            expected = [data / f"model1_training_{job}.csv" for job in ("JOB", "OTHER")]
            backup = data / "model1_training_JOB_backup.csv"
            for path in [*expected, backup]:
                write_csv(path, ["program_id", "run_minutes_total"],
                          [{"program_id": "P/A.H", "run_minutes_total": 1}])
            args = ["train_model1", "--analysis-root", str(root), "--output-dir", str(root / "output"),
                    "--datasets", *(str(path) for path in expected)]
            with (
                patch.object(sys, "argv", args),
                patch.object(MODEL1, "train_model") as train,
                patch.object(MODEL1, "write_process_mode_comparison"),
            ):
                MODEL1.main()
                self.assertEqual([call.args[0] for call in train.call_args_list], [expected, expected])
                expected[1].unlink()
                train.reset_mock()
                with self.assertRaisesRegex(FileNotFoundError, expected[1].name):
                    MODEL1.main()
                train.assert_not_called()

    def test_model1_visualizer_uses_requested_analysis_root(self):
        """Find Model 1 runs below the analysis root passed by the caller."""
        with tempfile.TemporaryDirectory() as temp:
            analysis_root = Path(temp)
            model1_paths = get_model_paths(analysis_root, "model1")
            dataset = model1_paths.datasets_root / "model1_training_JOB.csv"
            run_dir = model1_paths.models_root / "standard" / "by_work_order" / "JOB" / "kfold" / "run_001"
            run_dir.mkdir(parents=True)
            (run_dir / "process_mode_metrics.csv").write_text("model\n", encoding="utf-8")
            args = SimpleNamespace(
                analysis_root=analysis_root,
                dataset=dataset,
                model_dir=None,
                output_dir=None,
            )
            _, resolved_model_dir, output_dir = MODEL1_VISUALIZER.resolve_inputs(args)
            self.assertEqual(resolved_model_dir, run_dir)
            self.assertEqual(output_dir, run_dir / "visualizations")

    def test_model_visualizer_rejects_incomplete_results(self):
        """Report every missing file before attempting to draw charts."""
        with tempfile.TemporaryDirectory() as temp:
            model_dir = Path(temp)
            (model_dir / "config.json").write_text("{}", encoding="utf-8")
            with self.assertRaisesRegex(FileNotFoundError, "ridge_coefficients.csv"):
                MODEL1_VISUALIZER.resolve_model_files(model_dir)

    def test_model_visualizer_reads_the_saved_training_inputs(self):
        """Use the variant's stored dataset list when no single file was selected."""
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp).resolve()
            source = root / "model1_training_JOB.csv"
            source.touch()
            config = root / "config.json"
            config.write_text(json.dumps({"datasets": [str(source)]}), encoding="utf-8")
            args = SimpleNamespace(include_process=None, folds=None, alpha=None, cv_mode=None)
            with (
                patch.object(MODEL1_VISUALIZER, "resolve_model_files", return_value={"config": config}),
                patch.object(MODEL1_VISUALIZER, "read_dataset", side_effect=RuntimeError("checked")) as read,
            ):
                with self.assertRaisesRegex(RuntimeError, "checked"):
                    MODEL1_VISUALIZER.visualize_variant(None, root, root, args)
            read.assert_called_once_with(source, "run_minutes_total")

    def test_model2_uses_structured_output_paths(self):
        """Separate model binaries, Feature weights, metrics and config files."""
        root = Path("output")
        paths = MODEL2.model_paths(root)
        self.assertEqual(paths["model"], root / "models" / "ridge.pkl")
        self.assertEqual(paths["coefficients"], root / "weights" / "ridge_coefficients.csv")
        self.assertEqual(paths["metrics"], root / "metrics.csv")
        self.assertEqual(paths["config"], root / "config.json")

    def test_model2_visualizer_uses_current_run_and_feature_names(self):
        """Resolve work-order runs and all current Model 2 Feature folders."""
        with tempfile.TemporaryDirectory() as temp:
            analysis_root = Path(temp)
            run_dir = get_model_paths(analysis_root, "model2").models_root / "JOB_1"
            run_dir.mkdir(parents=True)
            (run_dir / "feature_set_process_mode_metrics.csv").write_text("model\n", encoding="utf-8")
            resolved = MODEL2_VISUALIZER.resolve_model_run(analysis_root, "JOB", None)
            self.assertEqual(resolved, run_dir)
            self.assertEqual(
                MODEL2_VISUALIZER.FEATURE_SETS,
                (
                    ("nc_only", "nc_only"),
                    ("nc_accel", "nc_accel"),
                    ("nc_engineered", "nc_engineered"),
                    ("nc_acceleration_engineered", "nc_acceleration_engineered"),
                ),
            )

    def test_default_kfold_and_optional_group_kfold(self):
        """Keep K-Fold default and keep each work order in one GroupKFold validation fold."""
        metadata = [
            {"work_order": "A"}, {"work_order": "A"},
            {"work_order": "B"}, {"work_order": "B"},
            {"work_order": "C"}, {"work_order": "C"},
        ]
        kfold = MODEL1.make_validation_folds(metadata, 3, 42, "kfold")
        grouped = MODEL1.make_validation_folds(metadata, 5, 42, "group-kfold")
        self.assertEqual(len(kfold), 3)
        self.assertEqual(len(grouped), 3)
        for group in ("A", "B", "C"):
            containing_folds = [
                fold
                for fold, indices in enumerate(grouped)
                if any(metadata[index]["work_order"] == group for index in indices)
            ]
            self.assertEqual(len(containing_folds), 1)

    def test_cv_predictions_use_requested_time_unit(self):
        """Name prediction fields with the selected Target time unit."""
        matrix = [[float(index), float(index % 2)] for index in range(6)]
        targets = [float(index + 1) for index in range(6)]
        metadata = [{"work_order": "A", "program_id": f"P/{index}.H"} for index in range(6)]
        predictions, _ = MODEL1.evaluate_cv(
            matrix, targets, metadata, ["feature_1", "feature_2"], 2, 1.0, 0.1, 0.5, 10, 1, 42, "kfold", "minutes"
        )
        self.assertIn("actual_minutes", predictions[0])
        self.assertIn("baseline_median_minutes", predictions[0])
        self.assertNotIn("baseline_mean_minutes", predictions[0])
        self.assertNotIn("actual_seconds", predictions[0])

    def test_training_requires_minutes_target(self):
        """Reject a legacy seconds-only training CSV instead of silently falling back."""
        with tempfile.TemporaryDirectory() as temp:
            dataset = Path(temp) / "model1_training_JOB.csv"
            write_csv(dataset, ["program_id", "run_seconds_total"], [{"program_id": "P/A.H", "run_seconds_total": 60}])
            with self.assertRaisesRegex(ValueError, "run_minutes_total"):
                MODEL1.resolve_target_column([dataset])


class TargetAggregationTests(unittest.TestCase):
    def test_target_publication_keeps_previous_files_if_replacement_fails(self):
        """Restore the earlier review if its paired target cannot be replaced."""
        with tempfile.TemporaryDirectory() as temp:
            review = Path(temp) / "review.csv"
            target = Path(temp) / "target.csv"
            review.write_bytes(b"previous review")
            target.write_bytes(b"previous target")
            with patch.object(TARGET_REVIEW, "write_targets", side_effect=PermissionError):
                with self.assertRaises(PermissionError):
                    TARGET_REVIEW.publish_batches([(review, [], target, [])], overwrite=True)
            self.assertEqual(review.read_bytes(), b"previous review")
            self.assertEqual(target.read_bytes(), b"previous target")

    def test_archive_keeps_unresolved_rows_separate(self):
        """Do not absorb unresolved executions merely because one process was found."""
        row = {"program_file": "A.H", "program_name": "A.H"}
        executions = [{"program_name": "A.H", "run_seconds": "10"},
                      {"program_name": "A.H", "run_seconds": "20"}]
        candidates = [("P", "P/A.H"), ("Q", "Q/A.H")]
        results = [("P", "P/A.H", "execution_metadata", "tool match"),
                   (None, None, "execution_metadata_ambiguous", "conflict")]
        with patch.object(TARGET_MAPPING.process_mapping, "resolve_execution_process", side_effect=results), \
                patch.object(TARGET_MAPPING, "aggregate_target_row", side_effect=lambda base, items: {**base, "run_seconds_total": sum(int(item["run_seconds"]) for item in items)}):
            mapped = TARGET_MAPPING.map_target_row(row, candidates, {"a.h": executions}, executions, {}, {}, Path("."))
        self.assertEqual([(item["mapping_status"], item["run_seconds_total"]) for item in mapped],
                         [("matched", 10), ("ambiguous", 20)])

    def test_cycle_target_uses_configured_representative_rule(self):
        """Build one adaptive representative Target from valid detected cycles."""
        rows = [
            {
                "work_order": "JOB",
                "program_id": "P/A.H",
                "program_file": "A.H",
                "process_folder": "P",
                "cycle_no": str(index),
                "start_epoch": str(index * 100),
                "run_seconds": str(seconds),
                "start_line": "0",
                "last_line": "100",
                "max_line": "100",
                "nc_last_line": "100",
                "mapping_method": "unique_file",
            }
            for index, seconds in enumerate((60, 120, 180), start=1)
        ]
        targets, audit = CYCLE_TARGET.evaluate_cycles(rows, Path("."), "adaptive")
        self.assertEqual(targets[0]["target_method"], "mean")
        self.assertEqual(targets[0]["run_minutes_total"], 2.0)
        self.assertEqual(sum(bool(row["used_in_target"]) for row in audit), 3)

    def test_duplicate_uses_cutting_tool_before_context(self):
        """Resolve a unique tool despite an unrelated tool name and a high NC line."""
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            candidates = [("P", "P/A.H"), ("Q", "Q/A.H")]
            for (_, relative), tool in zip(candidates, (24, 25)):
                path = root / relative
                path.parent.mkdir()
                path.write_text(f"1 TOOL CALL {tool} Z\n10 L X0 F100\n", encoding="utf-8")
            current = {
                "program_name": "A.H", "tool_name": "T24 | Q", "tool_no": "24",
                "cut_seconds": "2", "run_seconds": "10", "max_program_line": "9999", "_sequence": 0,
            }
            with patch.object(TARGET_MAPPING.process_mapping, "neighboring_execution", side_effect=AssertionError):
                result = TARGET_MAPPING.resolve_execution_process(current, candidates, [current], {}, {}, root)
            self.assertEqual(result[:3], ("P", "P/A.H", "tool_number"))

    def test_preparation_tool_uses_only_adjacent_same_program_context(self):
        """Ignore a preparation tool and use the neighboring program's cutting evidence."""
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            candidates = [("P", "P/A.H"), ("Q", "Q/A.H")]
            for (_, relative), tool in zip(candidates, (24, 25)):
                path = root / relative
                path.parent.mkdir()
                path.write_text(f"1 TOOL CALL {tool} Z\n", encoding="utf-8")
            current = {"program_name": "A.H", "tool_no": 24, "run_seconds": 5, "cut_seconds": 0,
                       "started_epoch": 100, "ended_epoch": 105, "_sequence": 0}
            next_row = {"program_name": "A.H", "tool_no": 25, "run_seconds": 5, "cut_seconds": 5,
                        "started_epoch": 105, "ended_epoch": 110, "_sequence": 1}
            result = TARGET_MAPPING.resolve_execution_process(
                current, candidates, [current, next_row], {"a.h": candidates}, {}, root,
            )
            self.assertEqual(result[:3], ("Q", "Q/A.H", "same_program_context"))

    def test_mapping_override_and_transition_review(self):
        """Validate manual duplicate mapping overrides and boundary-row review output."""
        with tempfile.TemporaryDirectory() as temp:
            override_path = Path(temp) / "program_mapping_overrides.csv"
            write_csv(
                override_path,
                ["program_file", "process_folder", "reason"],
                [{"program_file": "A.H", "process_folder": "TB4", "reason": "verified"}],
            )
            overrides = TARGET_MAPPING.read_mapping_overrides(
                override_path,
                {"a.h": [("TB4", "TB4/A.H"), ("무인", "무인/A.H")]},
            )
            mapped = TARGET_MAPPING.map_override_row({"program_file": "A.H"}, overrides["a.h"])
            review = TARGET_MAPPING.build_transition_review_rows([
                {
                    "program_file": "A.H",
                    "match_evidence": "methods={'tool_number': 2, 'same_program_context': 1}",
                }
            ])
            self.assertEqual(mapped[0]["program_id"], "TB4/A.H")
            self.assertEqual(mapped[0]["match_method"], "manual_override")
            self.assertEqual(len(review), 1)
            self.assertEqual(review[0]["program_file"], "A.H")

    def test_surrounding_process_uses_candidate_anchors_without_checking_file_content(self):
        """Assign an eligible process even when the opposite anchor is outside the candidates."""
        candidates = [("P", "P/A.H"), ("Q", "Q/A.H")]
        ordered = [
            {"program_name": name, "run_seconds": 5, "cut_seconds": 0,
             "started_epoch": index * 10, "ended_epoch": index * 10 + 5, "_sequence": index}
            for index, name in enumerate(("PREV.H", "A.H", "NEXT.H"))
        ]
        source_index = {"prev.h": [("Q", "Q/PREV.H")], "next.h": [("Q", "Q/NEXT.H")]}
        result = TARGET_MAPPING.resolve_execution_process(
            ordered[1], candidates, ordered, source_index, {}, Path("nonexistent"),
        )
        self.assertEqual(result[:3], ("Q", "Q/A.H", "surrounding_process_inferred"))
        source_index["prev.h"] = [("R", "R/PREV.H")]
        result = TARGET_MAPPING.resolve_execution_process(
            ordered[1], candidates, ordered, source_index, {}, Path("nonexistent"),
        )
        self.assertEqual(result[:3], ("Q", "Q/A.H", "surrounding_process_inferred"))
        result = TARGET_MAPPING.resolve_execution_process(ordered[1], candidates, ordered, {}, {}, Path("nonexistent"))
        self.assertIsNone(result[0])

    def test_archived_execution_mapping_reuses_earlier_results_in_time_order(self):
        """Use the same candidate filtering and chronological inference in archived targets."""
        ordered = [
            {"program_name": name, "run_seconds": 5, "cut_seconds": 0,
             "started_epoch": index * 10, "ended_epoch": index * 10 + 5, "_sequence": index}
            for index, name in enumerate(("PREV.H", "A.H", "B.H", "NEXT.H"))
        ]
        source_index = {
            "prev.h": [("P", "P/PREV.H")],
            "a.h": [("P", "P/A.H"), ("Q", "Q/A.H")],
            "b.h": [("P", "P/B.H"), ("Q", "Q/B.H")],
            "next.h": [("R", "R/NEXT.H")],
        }
        results = TARGET_MAPPING.process_mapping.resolve_ordered_executions(
            ordered, source_index, {}, Path("nonexistent"),
        )
        self.assertEqual([results[i][0] for i in range(4)], ["P", "P", "P", "R"])

    def test_connection_loss_fragments_are_one_execution(self):
        """Merge consecutive collection losses before counting program executions."""
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / "runtime_program_executions.csv"
            output = root / "program_machining_time.csv"
            fields = [
                "machine_id", "program_name", "started_epoch", "ended_epoch",
                "last_seen_epoch", "end_reason", "start_state", "last_state",
                "start_run_flag", "last_run_flag", "last_program_line",
                "max_program_line", "cut_seconds", "run_seconds", "setup_seconds",
                "alarm_seconds", "observed_seconds",
            ]
            rows = []
            for start, end, reason, seconds, line in (
                (100, 110, "connection_lost", 10, 10),
                (111, 131, "connection_lost", 20, 20),
                (132, 137, "program_change", 5, 30),
            ):
                rows.append({
                    "machine_id": "M1", "program_name": r"TNC:\\WORK\\A.H",
                    "started_epoch": start, "ended_epoch": end, "last_seen_epoch": end,
                    "end_reason": reason, "start_state": "RUNNING", "last_state": "RUNNING",
                    "start_run_flag": 1, "last_run_flag": 1,
                    "last_program_line": line, "max_program_line": line,
                    "cut_seconds": seconds, "run_seconds": seconds,
                    "setup_seconds": 0, "alarm_seconds": 0, "observed_seconds": seconds,
                })
            write_csv(source, fields, rows)
            TARGET.build_summary(source, output)
            with output.open(encoding="utf-8-sig") as handle:
                result = next(csv.DictReader(handle))
            self.assertEqual(result["raw_execution_count"], "3")
            self.assertEqual(result["execution_count"], "1")
            self.assertEqual(result["clean_execution_count"], "1")
            self.assertEqual(result["run_seconds_total"], "35")
            self.assertAlmostEqual(float(result["run_minutes_total"]), 35 / 60)

    def test_training_includes_positive_cycle_target_only(self):
        """Include positive representative-cycle Targets and reject zero time."""
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            features = root / "features.csv"
            targets = root / "targets.csv"
            output = root / "training.csv"
            write_csv(
                features,
                ["program_file", "process_folder", "program_id", "feature"],
                [
                    {"program_file": "A.H", "process_folder": "P", "program_id": "P/A.H", "feature": 1},
                    {"program_file": "B.H", "process_folder": "P", "program_id": "P/B.H", "feature": 2},
                ],
            )
            write_csv(
                targets,
                ["program_file", "process_folder", "program_id", "valid_cycle_count", "target_method", "run_minutes_total"],
                [
                    {"program_file": "A.H", "process_folder": "P", "program_id": "P/A.H", "valid_cycle_count": 1, "target_method": "first_valid", "run_minutes_total": 10},
                    {"program_file": "B.H", "process_folder": "P", "program_id": "P/B.H", "valid_cycle_count": 1, "target_method": "first_valid", "run_minutes_total": 0},
                ],
            )
            DATASET.build_training_dataset(features, targets, output, "run_minutes_total")
            with output.open(encoding="utf-8-sig") as handle:
                result = list(csv.DictReader(handle))
            self.assertEqual([row["program_id"] for row in result], ["P/A.H"])
            self.assertEqual(result[0]["run_minutes_total"], "10.0")


class SourceValidationTests(unittest.TestCase):
    def test_source_validation_ignores_invalid_acceleration_files(self):
        """Validate NC and runtime data even when legacy acceleration files are unreadable."""
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            paths = SOURCE_VALIDATION.get_dataset_paths("JOB", root)
            paths.nc_root.mkdir(parents=True)
            (paths.nc_root / "A.H").touch()
            source = paths.data_root / "가감속 계산 data" / "compact_record.json"
            source.parent.mkdir()
            source.write_text("invalid JSON", encoding="utf-8")
            runtime = paths.data_root / "시계열 data" / "가공"
            execution = {"execution_key": "1", "program_name": "A.H", "work_order_no": "JOB",
                         "started_epoch": 100, "ended_epoch": 103, "run_seconds": 3}
            sample = {"id": 1, "work_order_no": "JOB", "program_name": "A.H", "program_line": 10,
                      "epoch": 100, "run_seconds_inc": 3, "cut_seconds_inc": 3, "tool_no": 2}
            write_csv(runtime / "runtime_program_executions.csv", list(execution), [execution])
            write_csv(runtime / "runtime_samples.csv", list(sample), [sample])
            with patch.object(sys, "argv", ["validate_source_data", "JOB", "--work-root", str(root)]):
                self.assertEqual(SOURCE_VALIDATION.main(), 0)
            summary = SOURCE_VALIDATION.read_csv(paths.analysis_root / "validation" / "source_validation_summary.csv")
            checks = {row["check_name"]: row["result"] for row in summary}
            self.assertEqual(checks["nc_file_count"], "pass")
            self.assertEqual(checks["runtime_samples_row_count"], "pass")
            self.assertFalse(any(name.startswith("acceleration_") for name in checks))

    def test_errors_fail_but_warnings_pass(self):
        """Fail the preflight gate only when an error is present."""
        self.assertFalse(SOURCE_VALIDATION.has_validation_errors(
            [{"result": "warning"}], [{"severity": "warning"}]
        ))
        self.assertTrue(SOURCE_VALIDATION.has_validation_errors(
            [{"result": "error"}], []
        ))

    def test_runtime_samples_validate_cycle_detection_columns(self):
        """Accept a runtime sample containing every field required by cycle detection."""
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "runtime_samples.csv"
            write_csv(
                path,
                ["id", "work_order_no", "program_name", "program_line", "epoch", "run_seconds_inc", "cut_seconds_inc", "tool_no"],
                [{"id": 1, "work_order_no": "JOB", "program_name": "A.H", "program_line": 10, "epoch": 100,
                  "run_seconds_inc": 1, "cut_seconds_inc": 1, "tool_no": 2}],
            )
            summary, issues = [], []
            SOURCE_VALIDATION.validate_runtime_samples(path, summary, issues, work_order="JOB")
            self.assertFalse(SOURCE_VALIDATION.has_validation_errors(summary, issues))

    def test_invalid_sample_identity_blocks_validation_and_direct_cycle_detection(self):
        """Reject mixed work orders and repeated IDs before accumulating any time."""
        first = {"id": "1", "work_order_no": "JOB", "program_name": "A.H", "program_line": "10",
                 "epoch": "100", "run_seconds_inc": "3", "cut_seconds_inc": "3", "tool_no": "2"}
        second = {**first, "id": "2", "program_line": "20", "epoch": "103"}
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "runtime_samples.csv"
            cases = [
                ("work_order_mismatch", {**second, "work_order_no": "OTHER"}),
                ("work_order_mismatch", {**second, "work_order_no": ""}),
                ("duplicate_id", first),
                ("duplicate_id", {**second, "id": "01"}),
                ("invalid_id", {**second, "id": ""}),
            ]
            for issue_type, rejected_row in cases:
                with self.subTest(issue_type=issue_type, rejected_row=rejected_row):
                    write_csv(path, list(first), [first, rejected_row])
                    summary, issues = [], []
                    SOURCE_VALIDATION.validate_runtime_samples(path, summary, issues, work_order="JOB")
                    self.assertTrue(SOURCE_VALIDATION.has_validation_errors(summary, issues))
                    self.assertEqual([row["issue_type"] for row in issues], [issue_type])
                    self.assertIn("CSV 3행", issues[0]["detail"])
                    with patch.object(CYCLE_DETECTION, "add_sample") as accumulate:
                        with self.assertRaisesRegex(ValueError, "CSV 3행"):
                            CYCLE_DETECTION.detect_segments(path, {"a.h"}, work_order="JOB")
                    accumulate.assert_not_called()


class PreprocessingValidationTests(unittest.TestCase):
    def test_program_id_format_differences_do_not_hide_real_target_errors(self):
        """Join equivalent path spellings and report true differences and duplicates."""
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            analysis = root / PREPROCESSING_VALIDATION.ANALYSIS_DIR_NAME
            training = analysis / "model1" / "datasets" / "model1_training_JOB.csv"
            target = analysis / "target.csv"
            fields = ["program_id", "program_file", "process_folder", "run_minutes_total",
                      "motion_block_count", "total_move_distance"]
            row = dict(zip(fields, ["FINISH/A.H", "A.H", "FINISH", 10, 3, 20]))
            target_row = {**row, "program_id": r" finish \ a.h "}
            write_csv(training, fields, [row])
            argv = ["validate", "JOB", "--work-root", str(root), "--target", str(target)]
            issues_path = analysis / "JOB" / "validation" / "preprocessing_validation_issues.csv"
            cases = (
                ([target_row], 0, set()),
                ([{**target_row, "run_minutes_total": 12}], 1, {"target_value_mismatch"}),
                ([target_row, row], 1, {"duplicate_program_id"}),
                ([{**target_row, "program_id": ""}], 1, {"missing_program_id", "missing_in_cycle_target"}),
            )
            for targets, exit_code, expected in cases:
                with self.subTest(expected=expected):
                    write_csv(target, fields, targets)
                    with patch.object(sys, "argv", argv):
                        self.assertEqual(PREPROCESSING_VALIDATION.main(), exit_code)
                    with issues_path.open(encoding="utf-8-sig", newline="") as handle:
                        errors = {r["issue_type"] for r in csv.DictReader(handle) if r["severity"] == "error"}
                    self.assertEqual(errors, expected)


class NcStructureTests(unittest.TestCase):
    def test_nested_paths_are_preserved_in_the_manifest(self):
        """Keep nested source paths and use those same IDs for acceleration joins."""
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / "raw"
            manifest = root / "nc_structure_manifest.csv"
            for relative in ("WRAPPER/TB4/A.H", "WRAPPER/무인/B.H"):
                path = source / relative
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text("0 BEGIN PGM TEST MM\n", encoding="utf-8")
            report = source / "WRAPPER" / "TB4" / "report.xlsx"
            report.write_bytes(b"summary")

            count = NORMALIZER.normalize_nc_structure(source, manifest)
            structure_map = ACCELERATION.read_structure_map(manifest)

            self.assertEqual(count, 2)
            self.assertEqual(
                {path.relative_to(source).as_posix() for path in source.rglob("*") if path.is_file()},
                {"WRAPPER/TB4/A.H", "WRAPPER/무인/B.H", "WRAPPER/TB4/report.xlsx"},
            )
            self.assertEqual(
                ACCELERATION.program_identity("WRAPPER/TB4/A.H", structure_map),
                ("A.H", "WRAPPER/TB4", "WRAPPER/TB4/A.H"),
            )
            before = manifest.read_bytes()
            NORMALIZER.normalize_nc_structure(source, manifest)
            self.assertEqual(manifest.read_bytes(), before)

    def test_acceleration_wrapper_is_removed_when_absent_from_manifest(self):
        """Remove an acceleration-only wrapper before looking up the normalized NC path."""
        structure_map = {"16r2/sr2.h": "16R2/SR2.H"}
        self.assertEqual(
            ACCELERATION.program_identity("FORCE/16R2/SR2.H", structure_map),
            ("SR2.H", "16R2", "16R2/SR2.H"),
        )

    def test_single_process_folder_is_not_removed(self):
        """Keep a real process folder when NC files are directly below it."""
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / "raw"
            path = source / "P" / "A.H"
            path.parent.mkdir(parents=True)
            path.write_text("0 BEGIN PGM A MM\n", encoding="utf-8")
            NORMALIZER.normalize_nc_structure(source, root / "manifest.csv")
            self.assertTrue((source / "P" / "A.H").is_file())

    def test_root_and_nested_folders_keep_separate_program_paths(self):
        """List the same basename under root and nested folders without a collision."""
        with tempfile.TemporaryDirectory() as temp:
            source = Path(temp) / "raw"
            wrapped = source / "WRAPPER" / "P" / "A.H"
            wrapped.parent.mkdir(parents=True)
            wrapped.write_text("0 BEGIN PGM A MM\n", encoding="utf-8")
            direct = source / "P" / "A.H"
            direct.parent.mkdir()
            direct.write_text("0 BEGIN PGM B MM\n", encoding="utf-8")
            manifest = Path(temp) / "manifest.csv"

            self.assertEqual(NORMALIZER.normalize_nc_structure(source, manifest), 2)
            self.assertEqual(
                ACCELERATION.read_structure_map(manifest),
                {"p/a.h": "P/A.H", "wrapper/p/a.h": "WRAPPER/P/A.H"},
            )
            self.assertTrue(wrapped.is_file())
            self.assertTrue(direct.is_file())


class PipelineFailureTests(unittest.TestCase):
    def test_parse_folder_reports_any_failed_file(self):
        """Return a failed-file count while preserving the parsing statistics."""
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / "source"
            output = root / "output"
            source.mkdir()
            for name in ("A.H", "B.H"):
                (source / name).write_text("0 BEGIN PGM TEST MM\n", encoding="utf-8")

            original_parse_file = PARSER.parse_file

            def fake_parse_file():
                if PARSER.SOURCE.name == "B.H":
                    raise ValueError("invalid NC")
                return {"line_count": 1, "source_size_bytes": PARSER.SOURCE.stat().st_size}

            PARSER.parse_file = fake_parse_file
            try:
                failed_count = PARSER.parse_folder(source, output)
            finally:
                PARSER.parse_file = original_parse_file

            self.assertEqual(failed_count, 1)
            with (output / "_관리" / "nc_parsing_statistics.csv").open(encoding="utf-8-sig") as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual([row["status"] for row in rows], ["ok", "error"])

    def test_pipeline_fails_when_declared_output_is_missing(self):
        """Reject a zero exit code when the stage did not create its declared output."""
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            script = root / "a" / "b" / "noop.py"
            script.parent.mkdir(parents=True)
            script.write_text("raise SystemExit(0)\n", encoding="utf-8")
            stage = PIPELINE.Stage(
                "output check",
                script,
                [sys.executable, str(script)],
                [],
                [root / "missing.csv"],
                required=True,
            )
            self.assertEqual(PIPELINE.run_stage(stage, 1, 1, dict(os.environ)), "failed")

            numbered_output = root / "run_1" / "visualizations"
            numbered_output.mkdir(parents=True)
            self.assertEqual(PIPELINE.missing_paths([root / "run_N" / "visualizations"]), [])


class PipelinePathTests(unittest.TestCase):
    def test_linear_model2_mode_builds_current_inputs_before_training(self):
        """Pass the current work orders and exact Model 2 datasets through menu 4."""
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            argv = ["pipeline", "--mode", "model2-linear", "--work-root", str(root)]
            with (
                patch.object(sys, "argv", argv),
                patch.object(PIPELINE, "discover_datasets", return_value=["JOB_A", "JOB_B"]) as discover,
                patch.object(PIPELINE, "choose_cv_mode") as choose_cv,
                patch.object(PIPELINE, "ask_to_run", return_value="run"),
                patch.object(PIPELINE, "run_stage", return_value="completed") as execute,
            ):
                self.assertEqual(PIPELINE.main(), 0)
            discover.assert_called_once_with(root.resolve())
            choose_cv.assert_not_called()
            self.assertEqual(execute.call_count, 2)
            prepare, first, total, _ = execute.call_args_list[0].args
            stage, second, _, environment = execute.call_args_list[1].args
            self.assertEqual((first, second, total), (1, 2, 2))
            self.assertEqual(prepare.script, root / "code/03_build/build_model2_training_dataset.py")
            self.assertEqual(prepare.command[-3:], ["--work-orders", "JOB_A", "JOB_B"])
            self.assertEqual(stage.command[-2:], [str(path) for path in prepare.outputs])
            self.assertEqual(stage.inputs[:2], prepare.outputs)
            self.assertFalse(any("target_tests" in str(path) for path in prepare.inputs + stage.inputs))
            self.assertEqual(stage.script, root / "code/05_model/model2/train_model2_linear_residual.py")
            self.assertEqual(
                stage.outputs,
                [root / ANALYSIS_DIR_NAME / "model2/models/linear_residual_262/run_N"],
            )
            self.assertIn(Path("linear_residual_extra_trees_without_process.pkl"), stage.output_members)
            self.assertIn(Path("model2_performance_metrics.json"), stage.output_members)
            self.assertNotIn(Path("config.json"), stage.output_members)
            self.assertEqual(environment["TOOLPATH_WORK_ROOT"], str(root.resolve()))

    def test_dataset_argument_is_optional(self):
        """Allow no dataset while rejecting one runtime bundle shared across work orders."""
        with patch.object(sys, "argv", ["pipeline"]):
            self.assertIsNone(PIPELINE.parse_args().dataset)
        with patch.object(sys, "argv", ["pipeline", "--runtime-root", "bundle"]):
            with self.assertRaises(SystemExit):
                PIPELINE.parse_args()

    def test_validation_and_cycle_detection_share_the_selected_runtime(self):
        """Pass one selected bundle through both commands and into cycle detection."""
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            machining = root / "data" / "JOB" / "시계열 data" / "가공"
            for bundle in ("max3_JOB_raw_default", "max3_JOB_raw_selected"):
                (machining / bundle / "csv").mkdir(parents=True)
            selected = machining / "max3_JOB_raw_selected"
            paths = PIPELINE.get_dataset_paths("JOB", root, selected)
            stages = PIPELINE.build_stages(paths, work_orders=["JOB"])
            validator = next(stage for stage in stages if stage.script.name == "validate_source_data.py")
            detector = next(stage for stage in stages if stage.script.name == "detect_program_cycles.py")
            for stage in (validator, detector):
                self.assertEqual(stage.command[stage.command.index("--runtime-root") + 1], str(selected))
            with (
                patch.object(sys, "argv", detector.command[1:]),
                patch.object(CYCLE_DETECTION, "nc_index", return_value={}),
                patch.object(CYCLE_DETECTION.process_mapping, "build_execution_index", return_value=({}, [])) as executions,
                patch.object(CYCLE_DETECTION, "detect_segments", return_value=({}, {}, 0)) as samples,
            ):
                with self.assertRaisesRegex(ValueError, "검출된 회차가 없습니다"):
                    CYCLE_DETECTION.main()
            executions.assert_called_once_with(selected / "csv" / "runtime_program_executions.csv")
            samples.assert_called_once_with(selected / "csv" / "runtime_samples.csv", set(), {}, work_order="JOB")

    def test_selected_work_order_skips_global_stages_and_validation_choice(self):
        """Run only the selected work order in all and model modes."""
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for dataset in ("A", "B"):
                (root / "data" / dataset / "nc data").mkdir(parents=True)
            for mode in ("all", "model"):
                with self.subTest(mode=mode):
                    argv = ["pipeline", "--dataset", "B", "--mode", mode, "--work-root", str(root)]
                    with (
                        patch.object(sys, "argv", argv),
                        patch.object(PIPELINE, "discover_datasets") as discover,
                        patch.object(PIPELINE, "choose_cv_mode") as choose_cv,
                        patch.object(PIPELINE, "ask_to_run", return_value="run"),
                        patch.object(PIPELINE, "run_stage", return_value="completed") as execute,
                    ):
                        self.assertEqual(PIPELINE.main(), 0)
                    discover.assert_not_called()
                    choose_cv.assert_not_called()
                    stages = [call.args[0] for call in execute.call_args_list]
                    self.assertTrue(all(stage.scope == "dataset" for stage in stages))
                    self.assertIn("전처리 결과 검증", [stage.name for stage in stages])
                    self.assertIn("train_model1.py", [stage.script.name for stage in stages])
                    self.assertNotIn("train_model2.py", [stage.script.name for stage in stages])
                    self.assertEqual(
                        {call.args[3]["TOOLPATH_DATASET"] for call in execute.call_args_list},
                        {"B"},
                    )

    def test_batch_runs_all_work_orders_per_stage_then_global_models_once(self):
        """Complete each stage for four work orders before advancing and run shared models once."""
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            datasets = ["A", "B", "C", "D"]
            for dataset in reversed(datasets):
                (root / "data" / dataset / "nc data").mkdir(parents=True)
            (root / "data" / "notes").mkdir()
            self.assertEqual(PIPELINE.discover_datasets(root), datasets)
            paths_list = [PIPELINE.get_dataset_paths(name, root) for name in datasets]
            plan = PIPELINE.build_execution_plan(paths_list, "all", "kfold")
            shared = [(paths, stage) for paths, stage in plan if stage.scope == "global"]
            self.assertEqual([stage.name for _, stage in shared], ["Model 1 전체 학습", "Model 1 전체 시각화"])
            self.assertEqual(plan[-len(shared):], shared)
            local_plan = [(paths, stage) for paths, stage in plan if stage.scope == "dataset"]
            for start in range(0, len(local_plan), len(datasets)):
                group = local_plan[start:start + len(datasets)]
                self.assertEqual([paths.dataset_name for paths, _ in group], datasets)
                self.assertEqual(len({stage.name for _, stage in group}), 1)
            for dataset in datasets:
                local = [stage for paths, stage in plan if paths.dataset_name == dataset and stage.scope == "dataset"]
                self.assertEqual(sum(stage.name == "NC 파일 파싱" for stage in local), 1)
                parse_index = next(i for i, stage in enumerate(local) if stage.name == "NC 파일 파싱")
                self.assertEqual(local[parse_index + 1].name, "NC 파싱 결과 검증")
            preprocessing = PIPELINE.build_execution_plan(paths_list, "preprocessing", "kfold")
            self.assertTrue(all(stage.phase == "preprocessing" for _, stage in preprocessing))
            args = SimpleNamespace(dataset=None, work_root=root, runtime_root=None, mode="preprocessing")
            calls = []
            progress_numbers = []

            def record_stage(stage, index, total, environment):
                """Capture each mocked stage's dataset without running a pipeline script."""
                calls.append((stage.name, environment.copy()))
                progress_numbers.append((index, total))
                return "completed"

            with patch.object(PIPELINE, "parse_args", return_value=args), patch.object(PIPELINE, "ask_to_run", return_value="run") as ask, patch.object(PIPELINE, "run_stage", side_effect=record_stage):
                self.assertEqual(PIPELINE.main(), 0)
            self.assertEqual(ask.call_count, 13)
            parse_prompt = next(call.args[0] for call in ask.call_args_list if call.args[0].name == "NC 파일 파싱")
            self.assertEqual(len(parse_prompt.inputs), 4)
            self.assertEqual(len(parse_prompt.outputs), 4)
            self.assertEqual([item["TOOLPATH_DATASET"] for _, item in calls[:4]], datasets)
            self.assertEqual(len({name for name, _ in calls[:4]}), 1)
            self.assertEqual(progress_numbers, [(process, 13) for process in range(1, 14) for _ in datasets])
            for _, item in calls:
                expected = next(paths.runtime_root for paths in paths_list if paths.dataset_name == item["TOOLPATH_DATASET"])
                self.assertEqual(item["TOOLPATH_RUNTIME_BUNDLE"], str(expected))

            calls.clear()

            def skip_parsing(stage, index, total):
                """Skip the parsing process for every work order with one answer."""
                return "skip" if stage.name == "NC 파일 파싱" else "run"

            with patch.object(PIPELINE, "parse_args", return_value=args), patch.object(PIPELINE, "ask_to_run", side_effect=skip_parsing) as ask, patch.object(PIPELINE, "run_stage", side_effect=record_stage):
                self.assertEqual(PIPELINE.main(), 0)
            self.assertEqual(ask.call_count, 13)
            self.assertEqual(len(calls), 48)
            self.assertNotIn("NC 파일 파싱", [name for name, _ in calls])
            self.assertEqual(sum(name == "NC 파싱 결과 검증" for name, _ in calls), len(datasets))

            with patch.object(PIPELINE, "parse_args", return_value=args), patch.object(PIPELINE, "ask_to_run", return_value="stop"), patch.object(PIPELINE, "run_stage") as execute:
                self.assertEqual(PIPELINE.main(), 130)
                execute.assert_not_called()

    def make_paths(self, root: Path) -> DatasetPaths:
        """Create an isolated path object for pipeline contract tests."""
        data_root = root / "data" / "JOB"
        analysis_root = root / "analysis" / "JOB"
        runtime_root = data_root / "시계열 data" / "가공"
        return DatasetPaths(
            work_root=root,
            dataset_name="JOB",
            data_root=data_root,
            test_root=root / "분석 테스트 데이터" / "JOB",
            analysis_root=analysis_root,
            nc_root=data_root / "nc data",
            parsed_nc_root=analysis_root / "nc data",
            machining_root=runtime_root,
            runtime_root=runtime_root,
            runtime_csv_root=runtime_root,
            runtime_json_root=runtime_root / "json",
            raw_nc_root=data_root / "nc data",
        )

    def test_target_stage_rebuilds_both_files_using_original_nc_path(self):
        """Replace target and review from a cycle whose ID uses a different case."""
        with tempfile.TemporaryDirectory() as temp:
            paths = self.make_paths(Path(temp))
            nc_file = paths.nc_root / "Finish" / "A.H"
            nc_file.parent.mkdir(parents=True)
            nc_file.write_bytes(b"0 BEGIN PGM A MM\n10 L X1 F100\n11 END PGM A MM\n")
            self.assertEqual(TARGET_REVIEW.index_nc_files(paths.nc_root)["finish/a.h"].name, "A.H")

            stage = next(stage for stage in PIPELINE.build_stages(paths) if stage.name == "확정 Target 생성")
            cycles, events, runtime, _ = stage.inputs
            target, review = stage.outputs
            write_csv(events, ["work_order", "program_id", "cycle_no", "exclusion_reason",
                               "excluded_from_target", "segment_run_seconds"], [])
            write_csv(runtime, ["id", "epoch", "program_name", "program_line", "run_seconds_inc", "delta_seconds",
                                "feed_actual", "tool_no", "machine_id", "state"], [])
            cycle = {
                "work_order": "JOB", "program_id": "Finish/a.H", "program_file": "a.H", "process_folder": "Finish",
                "cycle_no": 1, "run_seconds": 60, "start_line": 0, "last_line": 10, "max_line": 10,
                "nc_last_line": 10, "mapping_method": "unique", "body_start_label": 1, "body_start_method": "test",
                "start_epoch": 0, "end_epoch": 120,
            }
            _, audit = CYCLE_TARGET.evaluate_cycles([{**cycle, "nc_last_line": ""}], paths.nc_root)
            self.assertEqual(audit[0]["nc_last_line"], 10)
            script = CODE_ROOT / "03_build" / stage.script.name
            stage = replace(stage, script=script, command=[stage.command[0], str(script), *stage.command[2:]])
            environment = {**os.environ, "TOOLPATH_DATASET": "JOB", "TOOLPATH_RUNTIME_BUNDLE": str(paths.runtime_root),
                           "PYTHONDONTWRITEBYTECODE": "1"}
            for seconds in (60, 120):
                write_csv(cycles, list(cycle), [{**cycle, "run_seconds": seconds}])
                self.assertEqual(PIPELINE.run_stage(stage, 1, 1, environment), "completed")
                with target.open(encoding="utf-8-sig", newline="") as stream:
                    row = next(csv.DictReader(stream))
                    self.assertEqual((row["program_id"], float(row["run_minutes_total"])), ("Finish/a.H", seconds / 60))
                with review.open(encoding="utf-8-sig", newline="") as stream:
                    row = next(csv.DictReader(stream))
                    self.assertEqual((row["status"], int(row["target_run_seconds"])), ("selected", seconds))

    def test_standard_pipeline_and_progress_exclude_acceleration(self):
        """Keep Model 1 and NC-derived stages independent of acceleration data."""
        with tempfile.TemporaryDirectory() as temp:
            paths = self.make_paths(Path(temp))
            paths.nc_root.mkdir(parents=True)
            stages = PIPELINE.build_stages(paths, "group-kfold")
            self.assertFalse(any("가감속" in stage.name or stage.name.startswith("Model 2") for stage in stages))
            self.assertFalse(any("acceleration_features.csv" in str(path) or "가감속 계산 data" in str(path)
                                 for stage in stages for path in stage.inputs + stage.outputs))
            self.assertNotIn("NC 파일과 요약 파일 매칭", [stage.name for stage in stages])
            self.assertNotIn("NC와 요약 파일 매칭", PROGRESS.PROCESSES)
            normalization = next(stage for stage in stages if stage.name == "원본 NC 경로 목록 생성")
            validation = next(stage for stage in stages if stage.name == "원천 데이터 사전 검증")
            parsing = next(stage for stage in stages if stage.name == "NC 파일 파싱")
            cycle_detection = next(stage for stage in stages if stage.name == "프로그램 실행 회차 검출")
            cycle_target = next(stage for stage in stages if stage.name == "회차 기준 Target 생성")
            self.assertNotIn("프로그램별 가공시간 산출", [stage.name for stage in stages])
            self.assertNotIn("NC와 가공시간 매칭", [stage.name for stage in stages])
            self.assertTrue(normalization.required)
            self.assertEqual(paths.nc_root, paths.data_root / "nc data")
            self.assertNotIn("--output", normalization.command)
            self.assertTrue(validation.required)
            self.assertLess(stages.index(normalization), stages.index(validation))
            self.assertLess(stages.index(validation), stages.index(cycle_detection))
            self.assertLess(stages.index(cycle_detection), stages.index(cycle_target))
            self.assertLess(stages.index(cycle_target), stages.index(parsing))
            features = next(stage for stage in stages if stage.name == "NC 프로그램 Feature 생성")
            engineered_path = paths.feature_engineering_root / "nc_engineered_features.csv"
            self.assertIn(engineered_path, features.outputs)
            self.assertEqual(features.command[features.command.index("--engineered-output") + 1], str(engineered_path))
            self.assertNotIn("NC 파생 Feature 생성", [stage.name for stage in stages])
            telemetry = next(stage for stage in stages if stage.name == "NC와 Telemetry 매칭")
            self.assertIn("--cycle-details", telemetry.command)
            self.assertIn("--source-nc-root", telemetry.command)
            self.assertEqual(telemetry.command[telemetry.command.index("--source-nc-root") + 1], str(paths.nc_root))
            self.assertIn(paths.nc_root, telemetry.inputs)
            training = next(stage for stage in stages if stage.name == "Model 1 학습 데이터 생성")
            result_validation = next(stage for stage in stages if stage.name == "전처리 결과 검증")
            self.assertIn("run_minutes_total", training.command)
            statistics = next(stage for stage in stages if stage.name == "Feature 및 학습 데이터 통계 생성")
            for stage, flag in ((training, "--target"), (result_validation, "--target"), (statistics, "--training-target")):
                self.assertEqual(stage.command[stage.command.index(flag) + 1], str(paths.reviewed_target_path))
                self.assertIn(paths.reviewed_target_path, stage.inputs)
            self.assertLess(stages.index(training), stages.index(result_validation))
            single_model1 = next(stage for stage in stages if stage.name == "Model 1 입력 데이터셋 학습")
            single_visualization = next(stage for stage in stages if stage.name == "Model 1 입력 데이터셋 시각화")
            model1 = next(stage for stage in stages if stage.name == "Model 1 전체 학습")
            visualization = next(stage for stage in stages if stage.name == "Model 1 전체 시각화")
            self.assertIn("--dataset", single_model1.command)
            self.assertIn(str(paths.model1.datasets_root / "model1_training_JOB.csv"), single_model1.command)
            self.assertEqual(
                single_model1.outputs,
                [paths.model1.models_root / "standard" / "by_work_order" / "JOB" / "kfold" / "run_N"],
            )
            self.assertIn("--dataset", single_visualization.command)
            self.assertIn(str(paths.model1.datasets_root / "model1_training_JOB.csv"), single_visualization.command)
            self.assertIn("run_minutes_total", model1.command)
            self.assertEqual(
                model1.outputs,
                [paths.model1.models_root / "standard" / "global" / "group-kfold" / "run_N"],
            )
            self.assertEqual(model1.command[-2:], ["--cv-mode", "group-kfold"])
            self.assertEqual(visualization.command[-2:], ["--cv-mode", "group-kfold"])
            self.assertNotIn("group-kfold", single_model1.command)
            start = model1.command.index("--datasets") + 1
            self.assertEqual(model1.command[start:start + len(model1.inputs)], [str(path) for path in model1.inputs])
            self.assertEqual(visualization.inputs, model1.outputs)
            self.assertLess(stages.index(single_model1), stages.index(single_visualization))
            self.assertLess(stages.index(single_visualization), stages.index(model1))
            self.assertLess(stages.index(model1), stages.index(visualization))

            (paths.nc_root / "P").mkdir()
            (paths.nc_root / "P" / "A.H").touch()
            detail = PROGRESS.build_detail_rows(paths)
            self.assertIn("NC 파일 파싱", [row["process_name"] for row in detail])
            self.assertNotIn("가감속 Feature 생성", [row["process_name"] for row in detail])
            self.assertNotIn("가감속 Feature 생성", PROGRESS.JOB_FIELDS)

            model_run = paths.model1.models_root / "JOB_1" / "with_process" / "models"
            model_run.mkdir(parents=True)
            (model_run / "ridge.pkl").write_bytes(b"model")
            model_record = PROGRESS.build_model_record(
                paths,
                {"program_id": "P/A.H", "process_folder": "P", "program_file": "A.H"},
                [{"program_id": "P/A.H"}],
            )
            self.assertEqual(model_record["status"], "완료")
            self.assertIn("JOB_1", model_record["output_path"])

    def test_model2_single_dataset_build_and_discovery(self):
        """Build and discover only the selected Model 2 work order."""
        with tempfile.TemporaryDirectory() as temp:
            analysis = Path(temp) / "analysis"
            model1_root = get_model_paths(analysis, "model1").datasets_root
            fields = ["program_id", "run_minutes_total"]
            write_csv(model1_root / "model1_training_JOB.csv", fields, [{"program_id": "P/A.H", "run_minutes_total": 1}])
            write_csv(model1_root / "model1_training_OTHER.csv", fields, [{"program_id": "P/B.H", "run_minutes_total": 2}])
            acceleration_fields = ["program_id", "accel_status", *MODEL2_DATASET.ACCEL_FEATURES]
            acceleration_row = {"program_id": "P/A.H", "accel_status": "success"}
            acceleration_row.update({field: 0.1 for field in MODEL2_DATASET.ACCEL_FEATURES})
            write_csv(
                get_feature_engineering_root(analysis, "JOB") / "acceleration_features.csv",
                acceleration_fields,
                [acceleration_row],
            )
            write_csv(
                get_feature_engineering_root(analysis, "JOB") / "nc_engineered_features.csv",
                ["program_id", "program_file", "process_folder", "engineered_metric"],
                [{"program_id": "P/A.H", "program_file": "A.H", "process_folder": "P", "engineered_metric": 0.5}],
            )
            output = get_model_paths(analysis, "model2").datasets_root
            MODEL2_DATASET.build_all_datasets(analysis, output, "JOB")
            for feature_set in ("nc_only", "nc_accel", "nc_engineered", "nc_acceleration_engineered"):
                selected = MODEL2.discover_datasets(output, feature_set, "JOB")
                self.assertEqual([path.name for path in selected], ["model1_training_JOB.csv"])
            self.assertFalse((output / "nc_only" / "model1_training_OTHER.csv").exists())
            backup = output / "nc_only" / "model1_training_JOB_backup.csv"
            backup.write_text("backup", encoding="utf-8")
            selected = output / "nc_only" / "model1_training_JOB.csv"
            self.assertEqual(MODEL2.resolve_training_files(output, None, [selected]), {"nc_only": [selected.resolve()]})
            with self.assertRaisesRegex(FileNotFoundError, "model1_training_OTHER.csv"):
                MODEL2.resolve_training_files(output, None, [selected, output / "nc_only" / "model1_training_OTHER.csv"])
            MODEL2_DATASET.build_all_datasets(
                analysis, output, model1_paths=[model1_root / "model1_training_JOB.csv"],
            )
            self.assertFalse((output / "nc_only" / "model1_training_OTHER.csv").exists())


if __name__ == "__main__":
    unittest.main()
