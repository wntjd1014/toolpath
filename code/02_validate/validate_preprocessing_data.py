# 실행 명령 (CMD)
# python -B "D:\toolpath\code\02_validate\validate_preprocessing_data.py" 26M2270D_F03

"""NC 파싱·학습 기준 Target·Feature·학습 데이터셋 결과를 검증한다.

Run: python code/02_validate/validate_preprocessing_data.py 26M2270D_F03
Run: python code/02_validate/validate_preprocessing_data.py 26M3210D_F03
Run: python code/02_validate/validate_preprocessing_data.py 26M3710Z_F03
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
CODE_ROOT = PROJECT_ROOT / "code"
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from common.paths import ANALYSIS_DIR_NAME, WORK_ROOT, get_reviewed_target_path  # noqa: E402
from common.program_ids import normalize_program_id  # noqa: E402

TARGET_COLUMN = "run_minutes_total"
IDENTIFIER_COLUMNS = {"program_id", "program_file", "process_folder", "work_order"}
KNOWN_TARGET_COLUMNS = {
    "cut_seconds_total", "cut_minutes_total", "cut_hours_total", "cut_minutes_mean",
    "cut_seconds_min", "cut_seconds_max", "run_seconds_total", "run_minutes_total",
    "setup_seconds_total", "alarm_seconds_total", "observed_seconds_total",
}


def read_csv(path: Path) -> pd.DataFrame:
    """UTF-8-SIG, UTF-8, CP949 순서로 CSV를 읽는다."""
    for encoding in ("utf-8-sig", "utf-8", "cp949"):
        try:
            return pd.read_csv(path, encoding=encoding)
        except UnicodeDecodeError:
            continue
    raise UnicodeError(f"CSV 인코딩을 읽을 수 없습니다: {path}")


def numeric(series: pd.Series) -> pd.Series:
    """무한값과 숫자가 아닌 값을 결측값으로 변환한다."""
    return pd.to_numeric(series, errors="coerce").replace([np.inf, -np.inf], np.nan)


def normalized_program_ids(values: pd.Series) -> pd.Series:
    """Normalize path separators, component whitespace, and case for program IDs."""
    return values.fillna("").map(normalize_program_id)


def find_runtime_execution_file(work_root: Path, work_order: str) -> Path | None:
    """작업번호의 원천 runtime_program_executions.csv를 하나 찾는다."""
    machining_root = work_root / "data" / work_order / "시계열 data" / "가공"
    direct = machining_root / "runtime_program_executions.csv"
    if direct.is_file():
        return direct
    candidates = sorted(machining_root.rglob("runtime_program_executions.csv")) if machining_root.exists() else []
    return candidates[0] if len(candidates) == 1 else None


def add_program_count_summary(
    summary: list[dict[str, object]],
    work_root: Path,
    work_order: str,
    target_ids: pd.Series,
) -> None:
    """NC·실측 로그·학습 기준 Target 프로그램 수를 요약 첫 세 행에 추가한다."""
    nc_root = work_root / "data" / work_order / "nc data"
    nc_file_count = sum(1 for path in nc_root.rglob("*") if path.is_file() and path.suffix.casefold() == ".h") if nc_root.exists() else 0
    add_summary(summary, "nc_file_count", "pass" if nc_file_count else "warning", nc_file_count, "원본 NC .H 파일 수")

    runtime_file = find_runtime_execution_file(work_root, work_order)
    if runtime_file is None:
        add_summary(summary, "runtime_program_count", "warning", "", "runtime_program_executions.csv를 찾지 못했습니다.")
    else:
        runtime = read_csv(runtime_file)
        if "program_name" not in runtime.columns:
            add_summary(summary, "runtime_program_count", "warning", "", "runtime_program_executions.csv에 program_name 컬럼이 없습니다.")
        else:
            if "work_order_no" in runtime.columns:
                runtime = runtime.loc[runtime["work_order_no"].fillna("").astype(str).str.strip() == work_order]
            program_names = runtime["program_name"].fillna("").astype(str).str.strip().str.casefold()
            runtime_program_count = int(program_names.loc[program_names.ne("")].nunique())
            add_summary(summary, "runtime_program_count", "pass" if runtime_program_count else "warning", runtime_program_count, "runtime_program_executions.csv의 고유 program_name 수")

    target_program_count = int(target_ids.loc[target_ids.ne("")].nunique())
    add_summary(summary, "cycle_target_program_count", "pass" if target_program_count else "warning", target_program_count, "학습 기준 Target의 고유 program_id 수")


def add_summary(rows: list[dict[str, object]], name: str, result: str, value: object, detail: str) -> None:
    """전처리 검증 요약 행을 추가한다."""
    rows.append({"check_name": name, "result": result, "value": value, "detail": detail})


def issue(row: pd.Series | None, source: str, issue_type: str, column: str, value: object, severity: str, detail: str) -> dict[str, object]:
    """프로그램 단위 전처리 검증 이슈 행을 만든다."""
    return {
        "program_id": row.get("program_id") if row is not None else "",
        "program_file": row.get("program_file") if row is not None else "",
        "process_folder": row.get("process_folder") if row is not None else "",
        "source": source,
        "issue_type": issue_type,
        "issue_column": column,
        "value": value,
        "severity": severity,
        "detail": detail,
    }


def feature_quality(training: pd.DataFrame) -> pd.DataFrame:
    """학습 Feature의 결측·상수·무한값 여부를 계산한다."""
    excluded = IDENTIFIER_COLUMNS | KNOWN_TARGET_COLUMNS
    rows: list[dict[str, object]] = []
    for column in (column for column in training.columns if column not in excluded):
        series = training[column]
        values = numeric(series)
        numeric_like = pd.api.types.is_numeric_dtype(series) or values.notna().any()
        unique_count = int(series.nunique(dropna=True))
        infinite_count = int(np.isinf(pd.to_numeric(series, errors="coerce").fillna(0)).sum()) if numeric_like else 0
        rows.append({
            "feature": column,
            "dtype": str(series.dtype),
            "missing_count": int(series.isna().sum()),
            "missing_rate": float(series.isna().mean()),
            "unique_count": unique_count,
            "is_constant": unique_count <= 1,
            "is_numeric": bool(numeric_like),
            "infinite_count": infinite_count,
            "quality_status": "warning" if unique_count <= 1 or series.isna().any() or infinite_count else "pass",
        })
    return pd.DataFrame(rows)


def iqr_candidates(frame: pd.DataFrame, value_column: str, metric: str, minimum_group_size: int = 5) -> pd.DataFrame:
    """공정별 표본이 충분하면 공정별, 아니면 전체 IQR 이상치 후보를 계산한다."""
    records: list[dict[str, object]] = []
    groups = frame.groupby("process_folder", dropna=False) if "process_folder" in frame.columns else [("all", frame)]
    for _, group in groups:
        reference = group if len(group) >= minimum_group_size else frame
        scope = "process_folder" if len(group) >= minimum_group_size else "all_programs"
        values = numeric(reference[value_column]).dropna()
        if len(values) < 4:
            continue
        q1, q3 = values.quantile([0.25, 0.75])
        iqr = q3 - q1
        if iqr <= 0:
            continue
        lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        group_values = numeric(group[value_column])
        candidates = group.loc[(group_values < lower) | (group_values > upper)]
        for _, row in candidates.iterrows():
            records.append({
                "program_id": row.get("program_id"),
                "program_file": row.get("program_file"),
                "process_folder": row.get("process_folder"),
                "metric": metric,
                "value": row.get(value_column),
                "lower_bound": lower,
                "upper_bound": upper,
                "reference_scope": scope,
                "reference_program_count": len(reference),
                "status": "candidate",
                "detail": "통계적 이상치 후보이며 데이터 오류를 의미하지는 않습니다.",
            })
    return pd.DataFrame(records)


def build_ratio_frame(training: pd.DataFrame, cycle_targets: pd.DataFrame, issues: list[dict[str, object]]) -> pd.DataFrame:
    """확정 시간의 이동 지표와 자동 타깃의 회차 진단 지표를 계산한다."""
    ratio_frame = training.copy()
    ratio_frame["minutes_per_valid_cycle"] = np.nan
    if not cycle_targets.empty:
        cycle_ids = normalized_program_ids(cycle_targets["program_id"])
        unique = cycle_ids.ne("") & ~cycle_ids.duplicated(keep=False)
        cycle_targets = cycle_targets.loc[unique].set_index(cycle_ids.loc[unique])
        counts = numeric(cycle_targets["valid_cycle_count"])
        cycle_ratio = numeric(cycle_targets[TARGET_COLUMN]) / counts.where(counts.gt(0))
        ratio_frame["minutes_per_valid_cycle"] = normalized_program_ids(training["program_id"]).map(cycle_ratio)

    definitions = {
        "milliseconds_per_motion_block": ("motion_block_count", 60_000),
        "milliseconds_per_move_distance": ("total_move_distance", 60_000),
    }
    for metric, (denominator, multiplier) in definitions.items():
        if denominator not in ratio_frame.columns:
            ratio_frame[metric] = np.nan
            continue
        values = numeric(ratio_frame[denominator])
        invalid = values.isna() | (values <= 0)
        ratio_frame[metric] = numeric(ratio_frame[TARGET_COLUMN]) * multiplier / values
        for _, row in ratio_frame.loc[invalid].iterrows():
            issues.append(issue(row, "derived_ratio", "invalid_ratio_denominator", denominator, row.get(denominator), "warning", f"{metric} 계산에서 0 이하 또는 결측 분모입니다."))
    return ratio_frame


def write_csv(frame: pd.DataFrame, path: Path, columns: list[str]) -> None:
    """빈 결과도 헤더를 유지해 UTF-8-SIG CSV로 저장한다."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if frame.empty:
        frame = pd.DataFrame(columns=columns)
    result = frame.copy()
    for column in result.columns:
        result[column] = result[column].map(
            lambda value: round(float(value), 2)
            if isinstance(value, (float, np.floating)) and not pd.isna(value)
            else value
        )
    result.to_csv(path, index=False, encoding="utf-8-sig")


def main() -> int:
    """전처리 검증 결과를 저장하고 오류가 있으면 종료 코드 1을 반환한다."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work_order", help="작업번호. 예: 26M3210D_F03")
    parser.add_argument("--work-root", type=Path, default=WORK_ROOT)
    parser.add_argument("--target", type=Path, help="학습에 사용한 타깃 CSV. 기본값은 정식 확정 타깃.")
    args = parser.parse_args()

    analysis_root = args.work_root / ANALYSIS_DIR_NAME
    training_path = analysis_root / "model1" / "datasets" / f"model1_training_{args.work_order}.csv"
    target_path = args.target or get_reviewed_target_path(analysis_root, args.work_order)
    job_root = analysis_root / args.work_order
    cycle_target_path = job_root / "preprocessing" / "program_cycle_target.csv"
    output_root = job_root / "validation"
    if not training_path.is_file() or not target_path.is_file():
        raise FileNotFoundError(f"입력 CSV를 찾을 수 없습니다. training={training_path}, target={target_path}")

    training = read_csv(training_path)
    target = read_csv(target_path)
    required_training = {"program_id", "program_file", "process_folder", TARGET_COLUMN, "motion_block_count", "total_move_distance"}
    required_target = {"program_id", "program_file", TARGET_COLUMN}
    missing = (required_training - set(training.columns)) | (required_target - set(target.columns))
    if missing:
        raise ValueError(f"필수 컬럼이 없습니다: {sorted(missing)}")

    summary: list[dict[str, object]] = []
    issues: list[dict[str, object]] = []
    training_ids = normalized_program_ids(training["program_id"])
    target_ids = normalized_program_ids(target["program_id"])
    add_program_count_summary(summary, args.work_root, args.work_order, target_ids)

    training_duplicates = training_ids.ne("") & training_ids.duplicated(keep=False)
    target_duplicates = target_ids.ne("") & target_ids.duplicated(keep=False)
    for source, rows, ids, duplicates, duplicate_check in (
        ("training", training, training_ids, training_duplicates, "training_duplicate_program_id_rows"),
        ("target", target, target_ids, target_duplicates, "cycle_target_duplicate_program_id_rows"),
    ):
        missing_ids = ids.eq("")
        add_summary(summary, f"{source}_missing_program_id_rows", "error" if missing_ids.any() else "pass",
                    int(missing_ids.sum()), "program_id가 비어 있는 행 수")
        for _, row in rows.loc[missing_ids].iterrows():
            issues.append(issue(row, source, "missing_program_id", "program_id", row["program_id"],
                                "error", "program_id가 비어 있습니다."))
        add_summary(summary, duplicate_check, "error" if duplicates.any() else "pass",
                    int(duplicates.sum()), "표기를 정규화한 후 중복되는 program_id 행 수")
        for _, row in rows.loc[duplicates].iterrows():
            issues.append(issue(row, source, "duplicate_program_id", "program_id", row["program_id"],
                                "error", "표기를 정규화한 후 중복되는 program_id입니다."))

    only_training = set(training_ids) - set(target_ids) - {""}
    only_target = set(target_ids) - set(training_ids) - {""}
    add_summary(summary, "program_id_only_in_training", "error" if only_training else "pass", len(only_training), "학습 데이터에만 있는 program_id 수")
    add_summary(summary, "program_id_only_in_cycle_target", "warning" if only_target else "pass", len(only_target), "학습 기준 Target에만 있는 program_id 수")
    for _, row in training.loc[training_ids.isin(only_training)].iterrows():
        issues.append(issue(row, "training", "missing_in_cycle_target", "program_id", row["program_id"], "error", "학습 데이터에만 존재합니다."))

    time_values = numeric(training[TARGET_COLUMN])
    invalid_target = time_values.isna() | (time_values <= 0)
    add_summary(summary, "invalid_training_target_rows", "error" if invalid_target.any() else "pass", int(invalid_target.sum()), f"{TARGET_COLUMN} 결측 또는 0 이하 행 수")
    for _, row in training.loc[invalid_target].iterrows():
        issues.append(issue(row, "training", "invalid_target", TARGET_COLUMN, row[TARGET_COLUMN], "error", "가공시간 Target이 결측 또는 0 이하입니다."))

    training_unique = training.loc[training_ids.ne("") & ~training_duplicates]
    target_unique = target.loc[target_ids.ne("") & ~target_duplicates]
    target_minutes = target_unique.set_index(target_ids.loc[target_unique.index])[TARGET_COLUMN]
    matched_keys = training_ids.loc[training_unique.index]
    reconciled = training_unique.loc[matched_keys.isin(target_minutes.index), ["program_id", TARGET_COLUMN]].copy()
    reconciled["target_minutes"] = matched_keys.loc[reconciled.index].map(numeric(target_minutes))
    mismatch = ~np.isclose(numeric(reconciled[TARGET_COLUMN]), numeric(reconciled["target_minutes"]), rtol=0, atol=1e-9, equal_nan=True)
    add_summary(summary, "target_value_mismatch_rows", "error" if mismatch.any() else "pass", int(mismatch.sum()), "학습 Target과 매칭 Target의 시간 차이 행 수")
    training_by_id = training_unique.set_index("program_id")
    for _, row in reconciled.loc[mismatch].iterrows():
        source_row = training_by_id.loc[row["program_id"]]
        issues.append(issue(source_row, "training_target_join", "target_value_mismatch", TARGET_COLUMN, row[TARGET_COLUMN], "error", f"Target CSV 환산값={row['target_minutes']}분"))

    qualities = feature_quality(training)
    add_summary(summary, "feature_quality_warning_count", "warning" if (qualities["quality_status"] == "warning").any() else "pass", int((qualities["quality_status"] == "warning").sum()), "결측·상수·무한값이 있는 Feature 수")

    time_outliers = iqr_candidates(training, TARGET_COLUMN, TARGET_COLUMN)
    add_summary(summary, "program_time_outlier_candidate_count", "warning" if len(time_outliers) else "pass", len(time_outliers), "프로그램 가공시간 IQR 이상치 후보 수")

    cycle_targets = read_csv(cycle_target_path) if cycle_target_path.is_file() else pd.DataFrame()
    if {"program_id", "valid_cycle_count", TARGET_COLUMN} - set(cycle_targets.columns):
        add_summary(summary, "automatic_cycle_target", "warning", "", f"회차 진단에 필요한 자동 Target 또는 컬럼이 없습니다: {cycle_target_path}")
        cycle_targets = pd.DataFrame()
    ratios = build_ratio_frame(training_unique, cycle_targets, issues)
    ratio_frames = [
        iqr_candidates(ratios, "milliseconds_per_motion_block", "이동 명령당 가공시간(ms/명령)"),
        iqr_candidates(ratios, "milliseconds_per_move_distance", "이동거리당 가공시간(ms/거리단위)"),
        iqr_candidates(ratios, "minutes_per_valid_cycle", "자동 회차 타깃 시간 ÷ 유효 회차 수(분/회차)"),
    ]
    ratio_outliers = pd.concat(ratio_frames, ignore_index=True)
    add_summary(summary, "program_time_ratio_outlier_candidate_count", "warning" if len(ratio_outliers) else "pass", len(ratio_outliers), "가공시간 비율 IQR 이상치 후보 수")

    issue_columns = ["program_id", "program_file", "process_folder", "source", "issue_type", "issue_column", "value", "severity", "detail"]
    candidate_columns = ["program_id", "program_file", "process_folder", "metric", "value", "lower_bound", "upper_bound", "reference_scope", "reference_program_count", "status", "detail"]
    write_csv(pd.DataFrame(summary), output_root / "preprocessing_validation_summary.csv", ["check_name", "result", "value", "detail"])
    write_csv(pd.DataFrame(issues), output_root / "preprocessing_validation_issues.csv", issue_columns)
    write_csv(qualities, output_root / "feature_quality.csv", list(qualities.columns))
    write_csv(time_outliers, output_root / "program_time_outlier_candidates.csv", candidate_columns)
    write_csv(ratio_outliers, output_root / "program_time_ratio_candidates.csv", candidate_columns)
    if any(row["result"] == "error" for row in summary) or any(row["severity"] == "error" for row in issues):
        print(f"전처리·매칭 데이터 검증 실패. 보고서: {output_root}")
        return 1
    print(f"전처리·매칭 데이터 검증 완료: {output_root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
