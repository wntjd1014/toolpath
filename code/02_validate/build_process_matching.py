"""원본 NC 공정의 최종 폴더명을 기준으로 작업번호별 프로그램 수를 집계한다.

Run: python code/02_validate/build_process_matching.py
"""

from __future__ import annotations

import csv
from collections import Counter, defaultdict
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def normalize_process_path(value: str) -> str:
    """대소문자·공백·경로 구분자 차이를 제거한 공정 경로 키를 만든다."""
    parts = [part.replace(" ", "").casefold() for part in value.replace("\\", "/").split("/") if part.strip()]
    return "/".join(parts)


def read_process_counts(nc_root: Path) -> list[dict[str, object]]:
    """원본 NC 폴더에서 공정별 .H 파일 수를 읽는다."""
    work_order = nc_root.parent.name
    counts = Counter(
        str(path.parent.relative_to(nc_root)).replace("\\", "/")
        for path in nc_root.rglob("*")
        if path.is_file() and path.suffix.casefold() == ".h"
    )
    return [
        {"work_order": work_order, "process_folder": process, "program_count": count}
        for process, count in sorted(counts.items())
    ]


def read_training_counts(analysis_root: Path, work_order: str) -> Counter[str]:
    """모델 1 학습 CSV에서 최종 공정 폴더별 학습 프로그램 수를 읽는다."""
    path = analysis_root / "model1" / "datasets" / f"model1_training_{work_order}.csv"
    if not path.is_file():
        return Counter()
    with path.open("r", newline="", encoding="utf-8-sig") as handle:
        rows = csv.DictReader(handle)
        return Counter(
            normalize_process_path(row.get("process_folder", "")).split("/")[-1]
            for row in rows if row.get("process_folder", "").strip()
        )


def build_process_matching(analysis_root: Path) -> tuple[list[dict[str, object]], list[str]]:
    """최종 공정 폴더명 기준의 작업번호별 프로그램 수 표를 만든다."""
    data_root = PROJECT_ROOT / "data"
    source_rows: list[dict[str, object]] = []
    for path in sorted(data_root.iterdir()):
        nc_root = path / "nc data"
        if path.is_dir() and nc_root.is_dir():
            source_rows.extend(read_process_counts(nc_root))
    if not source_rows:
        raise FileNotFoundError(f"원본 NC 폴더가 없습니다: {data_root}")

    for row in source_rows:
        normalized_path = normalize_process_path(str(row["process_folder"]))
        row["normalized_process_path"] = normalized_path
        row["normalized_leaf_folder"] = normalized_path.split("/")[-1]

    work_orders = sorted({str(row["work_order"]) for row in source_rows})
    training_counts = {work_order: read_training_counts(analysis_root, work_order) for work_order in work_orders}
    groups: dict[str, list[dict[str, object]]] = defaultdict(list)
    for row in source_rows:
        groups[str(row["normalized_leaf_folder"])].append(row)

    output_rows: list[dict[str, object]] = []
    for leaf_key, members in groups.items():
        display_names = [str(member["process_folder"]).replace("\\", "/").split("/")[-1] for member in members]
        row: dict[str, object] = {"process_name": min(display_names, key=lambda value: (len(value), value.casefold()))}
        for work_order in work_orders:
            work_members = [member for member in members if member["work_order"] == work_order]
            raw_process_names = sorted({str(member["process_folder"]) for member in work_members})
            row[f"{work_order}_count"] = sum(int(member["program_count"]) for member in work_members)
            row[f"{work_order}_training_program_count"] = training_counts[work_order][leaf_key]
            row[f"{work_order}_process_name"] = "; ".join(raw_process_names)
        row["total_program_counts"] = sum(int(member["program_count"]) for member in members)
        row["total_training_program_counts"] = sum(training_counts[work_order][leaf_key] for work_order in work_orders)
        row["work_order_count"] = sum(1 for work_order in work_orders if row[f"{work_order}_count"] > 0)
        output_rows.append(row)
    return sorted(output_rows, key=lambda row: str(row["process_name"]).casefold()), work_orders


def main() -> None:
    """공정 매칭 상태 CSV를 analysis 폴더에 생성한다."""
    analysis_root = PROJECT_ROOT / "analysis"
    rows, work_orders = build_process_matching(analysis_root)
    output_path = analysis_root / "process_matching.csv"
    columns = ["process_name"]
    for work_order in work_orders:
        columns.extend([f"{work_order}_count", f"{work_order}_training_program_count", f"{work_order}_process_name"])
    columns.extend(["total_program_counts", "total_training_program_counts", "work_order_count"])
    with output_path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    print(f"공정 매칭 CSV 생성 완료: {output_path}")


if __name__ == "__main__":
    main()
