"""Program ID rules shared by dataset creation and validation."""

from pathlib import Path


def normalize_program_id(value: object) -> str:
    """Normalize the separators, component whitespace, and case of a program ID."""
    parts = [part.strip() for part in str(value or "").replace("\\", "/").split("/")]
    return "/".join(part for part in parts if part).casefold()


def index_nc_files(nc_root: Path) -> dict[str, Path | None]:
    """Index original NC paths by normalized program ID, marking collisions."""
    files: dict[str, Path | None] = {}
    for path in nc_root.rglob("*"):
        if path.suffix.casefold() == ".h" and path.is_file():
            program_id = normalize_program_id(path.relative_to(nc_root).as_posix())
            files[program_id] = None if program_id in files else path
    return files
