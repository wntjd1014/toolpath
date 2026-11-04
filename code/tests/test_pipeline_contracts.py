from __future__ import annotations

import csv
import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace


CODE_ROOT = Path(__file__).resolve().parents[1]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from common.paths import DatasetPaths, get_feature_engineering_root, get_model_paths  # noqa: E402


def load_module(name: str, relative_path: str):
    """Load a project script whose folder name is not a Python identifier."""
    path = CODE_ROOT / relative_path
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


FEATURES = load_module("test_build_program_features", "04_features/build_program_features.py")
MATCHING = load_module("test_build_nc_telemetry_match", "03_matching/build_nc_telemetry_match.py")
MODEL1 = load_module("test_train_model1", "05_model/train_model1.py")
MODEL1_VISUALIZER = load_module("visualize_model1", "05_model/visualize_model1.py")
MODEL2_DATASET = load_module("test_build_model2_training_dataset", "06_feature_engineering/build_model2_training_dataset.py")
MODEL2 = load_module("test_train_model2", "07_model2/train_model2.py")
MODEL2_VISUALIZER = load_module("test_visualize_model2", "07_model2/visualize_model2.py")
PIPELINE = load_module("test_run_toolpath_pipeline", "common/run_toolpath_pipeline.py")
PROGRESS = load_module("test_build_process_progress", "common/build_process_progress.py")
TARGET = load_module("test_build_program_machining_time", "02_target/build_program_machining_time.py")
DATASET = load_module("test_build_training_dataset", "04_features/build_training_dataset.py")
TARGET_MAPPING = load_module("test_build_target_with_process", "02_target/build_target_with_process.py")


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


class TelemetryMatchingTests(unittest.TestCase):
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
    def test_model1_visualizer_uses_requested_analysis_root(self):
        """Find Model 1 runs below the analysis root passed by the caller."""
        with tempfile.TemporaryDirectory() as temp:
            analysis_root = Path(temp)
            model1_paths = get_model_paths(analysis_root, "model1")
            dataset = model1_paths.datasets_root / "model1_training_JOB.csv"
            run_dir = model1_paths.models_root / "JOB_1"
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

    def test_model2_uses_structured_output_paths(self):
        """Separate model binaries, Feature weights, metrics and config files."""
        root = Path("output")
        paths = MODEL2.model_paths(root)
        self.assertEqual(paths["model"], root / "models" / "ridge.pkl")
        self.assertEqual(paths["coefficients"], root / "weights" / "ridge_coefficients.csv")
        self.assertEqual(paths["metrics"], root / "metrics.csv")
        self.assertEqual(paths["config"], root / "config.json")

    def test_model2_visualizer_uses_current_run_and_feature_names(self):
        """Resolve work-order runs and the two current Model 2 Feature folders."""
        with tempfile.TemporaryDirectory() as temp:
            analysis_root = Path(temp)
            run_dir = get_model_paths(analysis_root, "model2").models_root / "JOB_1"
            run_dir.mkdir(parents=True)
            (run_dir / "feature_set_process_mode_metrics.csv").write_text("model\n", encoding="utf-8")
            resolved = MODEL2_VISUALIZER.resolve_model_run(analysis_root, "JOB", None)
            self.assertEqual(resolved, run_dir)
            self.assertEqual(
                MODEL2_VISUALIZER.FEATURE_SETS,
                (("nc_only", "nc_only"), ("nc_acceleration", "nc_accel")),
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
        predictions = MODEL1.evaluate_cv(
            matrix, targets, metadata, 2, 1.0, 0.1, 0.5, 10, 1, 42, "kfold", "minutes"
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
    def test_identical_duplicate_uses_execution_context(self):
        """Use surrounding process context instead of the first identical NC candidate."""
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            nc_text = "1 TOOL CALL 5\n10 L X0 F100\n999 END PGM A MM\n"
            for relative in ("TB4/A.H", "무인/A.H"):
                path = root / relative
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(nc_text, encoding="utf-8")

            current = {
                "program_name": r"TNC:\\WORK\\A.H",
                "tool_no": "5",
                "max_program_line": "10",
                "_sequence": 1,
            }
            ordered = [
                {"program_name": r"TNC:\\WORK\\PREV.H", "_sequence": 0},
                current,
                {"program_name": r"TNC:\\WORK\\NEXT.H", "_sequence": 2},
            ]
            source_index = {
                "prev.h": [("TB6", "TB6/PREV.H"), ("무인", "무인/PREV.H")],
                "next.h": [("TB2", "TB2/NEXT.H"), ("무인", "무인/NEXT.H")],
            }
            process, source_path, method, _ = TARGET_MAPPING.resolve_execution_process(
                current,
                [("TB4", "TB4/A.H"), ("무인", "무인/A.H")],
                ordered,
                source_index,
                {},
                root,
            )
            self.assertEqual(process, "무인")
            self.assertEqual(source_path, "무인/A.H")
            self.assertEqual(method, "execution_context")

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

    def test_training_includes_positive_interrupted_target_only(self):
        """Include positive targets without a clean completion and reject zero time."""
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
                ["program_file", "process_folder", "program_id", "mapping_status", "clean_execution_count", "run_minutes_total"],
                [
                    {"program_file": "A.H", "process_folder": "P", "program_id": "P/A.H", "mapping_status": "matched", "clean_execution_count": 0, "run_minutes_total": 10},
                    {"program_file": "B.H", "process_folder": "P", "program_id": "P/B.H", "mapping_status": "matched", "clean_execution_count": 0, "run_minutes_total": 0},
                ],
            )
            DATASET.build_training_dataset(features, targets, output, "run_minutes_total", 0)
            with output.open(encoding="utf-8-sig") as handle:
                result = list(csv.DictReader(handle))
            self.assertEqual([row["program_id"] for row in result], ["P/A.H"])
            self.assertEqual(result[0]["run_minutes_total"], "10.0")


class PipelinePathTests(unittest.TestCase):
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
        )

    def test_pipeline_and_progress_use_current_acceleration_path(self):
        """Use feature_engineering/acceleration_features.csv across pipeline and progress code."""
        with tempfile.TemporaryDirectory() as temp:
            paths = self.make_paths(Path(temp))
            paths.data_root.mkdir(parents=True)
            stages = PIPELINE.build_stages(paths, "group-kfold")
            acceleration = next(stage for stage in stages if stage.name == "가감속 Feature 생성")
            expected = paths.feature_engineering_root / "acceleration_features.csv"
            self.assertEqual(acceleration.outputs, [expected])
            telemetry = next(stage for stage in stages if stage.name == "NC와 Telemetry 매칭")
            self.assertIn("--target-mapping", telemetry.command)
            training = next(stage for stage in stages if stage.name == "Model 1 학습 데이터 생성")
            self.assertIn("run_minutes_total", training.command)
            single_model1 = next(stage for stage in stages if stage.name == "Model 1 입력 데이터셋 학습")
            single_visualization = next(stage for stage in stages if stage.name == "Model 1 입력 데이터셋 시각화")
            model1 = next(stage for stage in stages if stage.name == "Model 1 전체 학습")
            visualization = next(stage for stage in stages if stage.name == "Model 1 전체 시각화")
            single_model2_data = next(stage for stage in stages if stage.name == "Model 2 입력 데이터셋 학습 데이터 생성")
            single_model2 = next(stage for stage in stages if stage.name == "Model 2 입력 데이터셋 학습 및 Model 1 비교")
            single_model2_visualization = next(stage for stage in stages if stage.name == "Model 2 입력 데이터셋 시각화")
            model2 = next(stage for stage in stages if stage.name == "Model 2 전체 학습 및 Model 1 비교")
            model2_visualization = next(stage for stage in stages if stage.name == "Model 2 전체 시각화")
            self.assertIn("--dataset", single_model1.command)
            self.assertIn(str(paths.model1.datasets_root / "model1_training_JOB.csv"), single_model1.command)
            self.assertEqual(single_model1.outputs, [paths.model1.models_root / "JOB_N"])
            self.assertIn("--dataset", single_visualization.command)
            self.assertIn(str(paths.model1.datasets_root / "model1_training_JOB.csv"), single_visualization.command)
            self.assertIn("run_minutes_total", model1.command)
            self.assertEqual(model1.outputs, [paths.model1.models_root / "total_N"])
            self.assertEqual(model1.command[-2:], ["--cv-mode", "group-kfold"])
            self.assertIn("--dataset", single_model2_data.command)
            self.assertIn("JOB", single_model2_data.command)
            self.assertIn("--dataset", single_model2.command)
            self.assertIn("JOB", single_model2.command)
            self.assertEqual(single_model2.outputs, [paths.model2.models_root / "JOB_N"])
            self.assertIn("--dataset", single_model2_visualization.command)
            self.assertNotIn("group-kfold", single_model1.command)
            self.assertNotIn("group-kfold", single_model2.command)
            self.assertEqual(model2.command[-2:], ["--cv-mode", "group-kfold"])
            self.assertEqual(model2.outputs, [paths.model2.models_root / "total_N"])
            self.assertNotIn("--dataset", model2_visualization.command)
            self.assertIn("run_minutes_total", model2.command)
            self.assertLess(stages.index(single_model1), stages.index(single_visualization))
            self.assertLess(stages.index(single_visualization), stages.index(model1))
            self.assertLess(stages.index(model1), stages.index(visualization))

            source = paths.data_root / "가감속 계산 data" / "A.H.json"
            source.parent.mkdir(parents=True)
            source.write_text("{}", encoding="utf-8")
            write_csv(expected, ["program_id"], [{"program_id": "P/A.H"}])
            record = PROGRESS.build_acceleration_record(
                paths,
                {"program_id": "P/A.H", "process_folder": "P", "program_file": "A.H"},
            )
            self.assertEqual(record["status"], "완료")
            self.assertEqual(record["output_exists"], "Y")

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
            output = get_model_paths(analysis, "model2").datasets_root
            MODEL2_DATASET.build_all_datasets(analysis, output, "JOB")
            selected = MODEL2.discover_datasets(output, "nc_only", "JOB")
            self.assertEqual([path.name for path in selected], ["model1_training_JOB.csv"])
            self.assertFalse((output / "nc_only" / "model1_training_OTHER.csv").exists())


if __name__ == "__main__":
    unittest.main()
