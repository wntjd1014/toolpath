"""Program ID rules shared by dataset creation and validation."""


def normalize_program_id(value: object) -> str:
    """Normalize the separators, component whitespace, and case of a program ID."""
    parts = [part.strip() for part in str(value or "").replace("\\", "/").split("/")]
    return "/".join(part for part in parts if part).casefold()
