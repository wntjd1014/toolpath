r"""Check observed Feed slowdown by NC move length for selected programs.

    python analyze_nc_speed_slowdown.py --work-root "C:\Users\admin\Desktop\toolpath" --programs SS44 SS46 SS49

Slowdown means controller-reported actual Feed is below 80% of its target.
Rows are telemetry observations matched by program name and NC line label;
they do not cover every executed NC command. Requires pandas.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd


CODE_ROOT = Path(__file__).resolve().parents[1]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from common.paths import DatasetPaths, get_dataset_paths  # noqa: E402


SOURCE_COLUMNS = [
    "line_no", "feed_rate", "move_distance", "telemetry_feed_rate",
    "telemetry_feed_rate_target",
]


def match_path(root: Path, program: str) -> Path:
    """Find a unique matched NC/telemetry CSV for one program filename."""
    name = program.upper() if program.upper().endswith(".H") else f"{program.upper()}.H"
    paths = list(root.rglob(f"{name}_nc_blocks_telemetry_match.csv"))
    if len(paths) != 1:
        raise ValueError(f"Expected one match file for {name}, found {len(paths)}: {paths}")
    return paths[0]


def read_observed_samples(path: Path) -> tuple[pd.DataFrame, int]:
    """Keep positive numeric NC moves with valid actual and target Feed samples."""
    data = pd.read_csv(path, usecols=SOURCE_COLUMNS, dtype=str)
    total_nc_lines = data["line_no"].nunique()
    for column in SOURCE_COLUMNS[1:]:
        data[column] = pd.to_numeric(data[column], errors="coerce")
    valid = (
        data["feed_rate"].notna()
        & data["move_distance"].gt(0)
        & data["telemetry_feed_rate"].ge(0)
        & data["telemetry_feed_rate_target"].gt(0)
    )
    data = data.loc[valid].copy()
    data["actual_target_ratio"] = data["telemetry_feed_rate"] / data["telemetry_feed_rate_target"]
    data["short_move"] = data["move_distance"].le(1)
    data["slow_below_80pct"] = data["actual_target_ratio"].lt(0.8)
    data["nc_target_match"] = (data["feed_rate"] - data["telemetry_feed_rate_target"]).abs().le(1e-6)
    return data, total_nc_lines


def summarize_program(program: str, data: pd.DataFrame, total_nc_lines: int) -> tuple[list[dict], list[dict]]:
    """Summarize slowdown by distance and within exact target Feed levels."""
    by_move = []
    by_target = []
    for subset_name, subset in (
        ("all_numeric_nc", data),
        ("nc_feed_equals_target", data.loc[data["nc_target_match"]]),
    ):
        lines = subset.groupby(["line_no", "telemetry_feed_rate_target", "short_move"], as_index=False).agg(
            actual_target_ratio=("actual_target_ratio", "median")
        )
        lines["slow_below_80pct"] = lines["actual_target_ratio"].lt(0.8)
        for short in (True, False):
            samples = subset.loc[subset["short_move"].eq(short)]
            line_groups = lines.loc[lines["short_move"].eq(short)]
            by_move.append({
                "program_file": program,
                "sample_filter": subset_name,
                "move_distance_band": "le_1mm" if short else "gt_1mm",
                "matched_samples": len(samples),
                "slow_sample_count": int(samples["slow_below_80pct"].sum()),
                "slow_sample_ratio": samples["slow_below_80pct"].mean() if len(samples) else "",
                "median_actual_target_ratio": samples["actual_target_ratio"].median() if len(samples) else "",
                "unique_line_target_groups": len(line_groups),
                "slow_line_group_ratio": line_groups["slow_below_80pct"].mean() if len(line_groups) else "",
                "observed_unique_lines": subset["line_no"].nunique(),
                "total_nc_lines": total_nc_lines,
                "observed_line_coverage": subset["line_no"].nunique() / total_nc_lines if total_nc_lines else "",
            })
        for target, group in subset.groupby("telemetry_feed_rate_target"):
            short = group.loc[group["short_move"]]
            long = group.loc[~group["short_move"]]
            if min(len(short), len(long)) < 30:
                continue
            by_target.append({
                "program_file": program,
                "sample_filter": subset_name,
                "target_feed": target,
                "short_samples": len(short),
                "short_slow_ratio": short["slow_below_80pct"].mean(),
                "long_samples": len(long),
                "long_slow_ratio": long["slow_below_80pct"].mean(),
                "short_minus_long_slow_ratio": short["slow_below_80pct"].mean() - long["slow_below_80pct"].mean(),
            })
    return by_move, by_target


def run(paths: DatasetPaths, programs: list[str], output: Path) -> tuple[Path, Path]:
    """Analyze each selected program and save two compact diagnostics CSVs."""
    match_root = paths.telemetry_match_root
    by_move = []
    by_target = []
    for program in programs:
        path = match_path(match_root, program)
        samples, total_nc_lines = read_observed_samples(path)
        move_rows, target_rows = summarize_program(path.name.split("_nc_blocks_telemetry_match.csv")[0], samples, total_nc_lines)
        by_move.extend(move_rows)
        by_target.extend(target_rows)
        print(f"{program}: observed_samples={len(samples)} observed_lines={samples['line_no'].nunique()} of {total_nc_lines}", flush=True)
    output.mkdir(parents=True, exist_ok=True)
    move_path = output / "nc_speed_slowdown_by_move.csv"
    target_path = output / "nc_speed_slowdown_by_target.csv"
    pd.DataFrame(by_move).to_csv(move_path, index=False, encoding="utf-8-sig")
    pd.DataFrame(by_target).to_csv(target_path, index=False, encoding="utf-8-sig")
    return move_path, target_path


def main() -> None:
    """Parse program names and run the observed Feed slowdown check."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--work-root", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--dataset-name", default="26M2270D_F03")
    parser.add_argument("--programs", nargs="+", default=["SS44", "SS46", "SS49"])
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    paths = get_dataset_paths(args.dataset_name, args.work_root)
    output = args.output or paths.feature_engineering_root
    move_path, target_path = run(paths, args.programs, output)
    print(f"by_move={move_path}\nby_target={target_path}")


if __name__ == "__main__":
    main()
