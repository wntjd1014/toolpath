from __future__ import annotations

import argparse
import csv
import re
import sys
from collections import defaultdict
from pathlib import Path

import openpyxl


CODE_ROOT = Path(__file__).resolve().parents[1]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from common.paths import ANALYSIS_ROOT, NC_ROOT  # noqa: E402


DEFAULT_SOURCE_ROOT = NC_ROOT
DEFAULT_OUTPUT = ANALYSIS_ROOT / "nc data" / "_관리" / "nc_tool_db_match.csv"

HEADERS = [
    "process",
    "program_name",
    "Tool D/B",
    "공구 번호",
    "여유량(XY)",
    "작업 내용",
    "존재 여부",
    "Tool D/B 일치 여부",
    "nc 데이터 상 Tool D/B",
    "참조 파일",
    "비고",
]


def normalize(value: object) -> str:
    """Normalize text for case-insensitive and whitespace-insensitive comparison."""
    return re.sub(r"\s+", " ", str(value or "").strip()).casefold()


def program_key(value: object) -> str:
    """Normalize program-name whitespace while preserving case."""
    return re.sub(r"\s+", " ", str(value or "").strip())


def display_value(value: object) -> str:
    """Convert spreadsheet values to CSV-friendly text."""
    if value is None:
        return ""
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value).strip()


def read_nc_metadata(path: Path) -> dict[str, object]:
    """Read the NC comment Tool D/B and TOOL CALL values."""
    comment = ""
    tool_name_line = ""
    tool_calls: list[str] = []

    with path.open("r", encoding="utf-8", errors="ignore") as handle:
        for line_no, line in enumerate(handle, start=1):
            lower_line = line.casefold()
            if "p/g name" in lower_line and not comment:
                comment = line.strip()
            if "tname" in lower_line and not tool_name_line:
                tool_name_line = line.strip()

            match = re.search(r"TOOL\s+CALL\s+(\d+)", line, flags=re.IGNORECASE)
            if match:
                tool_calls.append(match.group(1))

            # Tool metadata is near the beginning of the NC file.
            if line_no >= 500 and comment and tool_calls:
                break

    source = comment or tool_name_line
    nc_tool_db = ""
    # Supports orientation codes such as Z-F, P-F, P-M, O-R and F-P.
    match = re.search(
        r"\b[A-Z]-[A-Z]\s+(.*?)\s+D\s*[-+]?\d+(?:\.\d+)?\b",
        source,
        flags=re.IGNORECASE,
    )
    if match:
        nc_tool_db = match.group(1).strip()
    elif source:
        nc_tool_db = re.sub(r"^.*?:\s*", "", source).strip()

    return {"nc_tool_db": nc_tool_db, "tool_calls": tool_calls}


def find_reference_files(process_dir: Path) -> str:
    """List XLSX/PDF names only for folders with multiple XLSX files or any PDF."""
    xlsx_files = sorted(
        path.name
        for path in process_dir.iterdir()
        if path.is_file()
        and path.suffix.casefold() == ".xlsx"
        and not path.name.startswith("~$")
    )
    pdf_files = sorted(
        path.name
        for path in process_dir.iterdir()
        if path.is_file() and path.suffix.casefold() == ".pdf"
    )

    if not xlsx_files and not pdf_files:
        return ""
    return "; ".join(xlsx_files + pdf_files)


def load_pdf_rows(pdf_path: Path) -> list[dict[str, str]]:
    """Extract program rows from a text-based CAM report PDF table."""
    try:
        import pdfplumber
    except ImportError as exc:
        raise RuntimeError(
            "PDF files were found. Install pdfplumber with: python -m pip install pdfplumber"
        ) from exc

    rows: list[dict[str, str]] = []
    with pdfplumber.open(pdf_path) as pdf:
        for page in pdf.pages:
            for table in page.extract_tables() or []:
                for values in table:
                    if not values or not values[0]:
                        continue
                    program_name = str(values[0]).strip()
                    if not program_name.upper().endswith(".H"):
                        continue
                    rows.append(
                        {
                            "program_name": program_name,
                            "source_type": "pdf",
                            "source_name": pdf_path.name,
                            "tool_db": display_value(values[1] if len(values) > 1 else None),
                            "tool_no": display_value(values[2] if len(values) > 2 else None),
                            "allowance_xy": display_value(values[3] if len(values) > 3 else None),
                            "work_content": display_value(values[7] if len(values) > 7 else None),
                        }
                    )
    return rows


def load_summary_rows(source_root: Path) -> tuple[dict, dict[str, str]]:
    """Load XLSX/PDF program rows and process-level reference file names."""
    summary_rows = defaultdict(list)
    reference_files = {}

    for process_dir in sorted(path for path in source_root.iterdir() if path.is_dir()):
        reference_files[process_dir.name] = find_reference_files(process_dir)

    for xlsx_path in sorted(source_root.rglob("*.xlsx")):
        if xlsx_path.name.startswith("~$"):
            continue

        process = xlsx_path.parent.name
        workbook = openpyxl.load_workbook(xlsx_path, data_only=True, read_only=True)

        for worksheet in workbook.worksheets:
            for row_number, values in enumerate(worksheet.iter_rows(values_only=True), start=1):
                if not values or not isinstance(values[0], str):
                    continue

                program_name = values[0].strip()
                if not program_name.upper().endswith(".H"):
                    continue

                summary_rows[(program_key(process), program_key(program_name))].append(
                    {
                        "source_type": "xlsx",
                        "source_name": xlsx_path.name,
                        "xlsx_row": row_number,
                        "tool_db": display_value(values[1] if len(values) > 1 else None),
                        "tool_no": display_value(values[4] if len(values) > 4 else None),
                        "allowance_xy": display_value(values[5] if len(values) > 5 else None),
                        "work_content": display_value(values[6] if len(values) > 6 else None),
                    }
                )

    for pdf_path in sorted(source_root.rglob("*.pdf")):
        process = pdf_path.parent.name
        for pdf_row in load_pdf_rows(pdf_path):
            program_name = pdf_row.pop("program_name", None)
            # The PDF parser uses the first table column as the program name.
            # Keep the name in a temporary field to use the same source index.
            if program_name is not None:
                summary_rows[(program_key(process), program_key(program_name))].append(pdf_row)

    return summary_rows, reference_files


def build_rows(source_root: Path) -> list[dict[str, str]]:
    """Build one output row for every NC program file."""
    summary_rows, reference_files = load_summary_rows(source_root)
    rows: list[dict[str, str]] = []

    nc_files = sorted(
        (path for path in source_root.rglob("*") if path.is_file() and path.suffix.casefold() == ".h"),
        key=lambda path: (path.parent.name.casefold(), path.name.casefold()),
    )

    for nc_path in nc_files:
        process = nc_path.parent.name
        program_name = nc_path.name
        all_matches = summary_rows.get((program_key(process), program_key(program_name)), [])
        xlsx_matches = [item for item in all_matches if item["source_type"] == "xlsx"]
        pdf_matches = [item for item in all_matches if item["source_type"] == "pdf"]
        # Prefer XLSX when both sources contain the same program.
        matches = xlsx_matches or pdf_matches
        nc_info = read_nc_metadata(nc_path)
        nc_tool_db = str(nc_info["nc_tool_db"])
        tool_calls = [str(value) for value in nc_info["tool_calls"]]
        reference_file = reference_files.get(process, "")

        if not matches:
            rows.append(
                {
                    "process": process,
                    "program_name": program_name,
                    "Tool D/B": "",
                    "공구 번호": "",
                    "여유량(XY)": "",
                    "작업 내용": "",
                    "존재 여부": "x",
                    "Tool D/B 일치 여부": "",
                    "nc 데이터 상 Tool D/B": nc_tool_db,
                    "참조 파일": reference_file,
                    "비고": "" if nc_tool_db else "NC 데이터 Tool D/B 미확인",
                }
            )
            continue

        first = matches[0]
        xlsx_tool_db = first["tool_db"]
        xlsx_tool_no = first["tool_no"]
        db_equal = bool(
            xlsx_tool_db
            and nc_tool_db
            and normalize(xlsx_tool_db) == normalize(nc_tool_db)
        )
        tool_no_equal = bool(xlsx_tool_no and xlsx_tool_no in tool_calls)

        notes: list[str] = []
        if len(matches) > 1:
            source_label = "XLSX" if first["source_type"] == "xlsx" else "PDF"
            notes.append(f"요약 {source_label} 중복 매칭({len(matches)}건)")
            distinct = {
                (
                    normalize(item["tool_db"]),
                    normalize(item["tool_no"]),
                    normalize(item["allowance_xy"]),
                )
                for item in matches
            }
            if len(distinct) > 1:
                notes.append("중복 행의 Tool D/B·공구 번호·여유량 값 상이")
        if not tool_no_equal:
            notes.append(
                "공구 번호 불일치 또는 NC TOOL CALL 미확인"
                f"({','.join(tool_calls) or '없음'})"
            )
        if not nc_tool_db:
            notes.append("NC 데이터 Tool D/B 미확인")

        rows.append(
            {
                "process": process,
                "program_name": program_name,
                "Tool D/B": xlsx_tool_db,
                "공구 번호": xlsx_tool_no,
                "여유량(XY)": first["allowance_xy"],
                "작업 내용": first["work_content"],
                "존재 여부": "o",
                "Tool D/B 일치 여부": "o" if db_equal else "x",
                "nc 데이터 상 Tool D/B": "" if db_equal else nc_tool_db,
                "참조 파일": reference_file,
                "비고": "; ".join(notes),
            }
        )

    return rows


def write_csv(rows: list[dict[str, str]], output_path: Path) -> None:
    """Write the NC and XLSX matching result as UTF-8 CSV."""
    assert all(list(row) == HEADERS for row in rows)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=HEADERS)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    """Parse paths, match NC files to summary XLSX rows, and write the CSV."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-root", type=Path, default=DEFAULT_SOURCE_ROOT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    rows = build_rows(args.source_root)
    write_csv(rows, args.output)
    print(f"rows={len(rows)}")
    print(f"output={args.output}")


if __name__ == "__main__":
    main()
