"""Validate the work order and identity of samples before cycle aggregation."""

SAMPLE_IDENTITY_COLUMNS = {"work_order_no", "id"}


def check_sample_identity(
    row: dict[str, str], row_number: int, work_order: str, first_rows_by_id: dict[int, int],
) -> tuple[int | None, list[tuple[str, str, str]]]:
    """Return the integer sample ID and any identity errors for this CSV row."""
    errors = []
    actual_work_order = (row.get("work_order_no") or "").strip()
    if actual_work_order != work_order:
        errors.append(("work_order_mismatch", "work_order_no", f"예상 작업번호: {work_order}"))

    try:
        sample_id = int(row.get("id") or "")
    except ValueError:
        errors.append(("invalid_id", "id", "샘플 ID는 정수여야 합니다."))
        return None, errors

    first_row = first_rows_by_id.setdefault(sample_id, row_number)
    if first_row != row_number:
        errors.append(("duplicate_id", "id", f"동일 ID가 CSV {first_row}행에 이미 있습니다."))
    return sample_id, errors
