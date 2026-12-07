"""Build a manifest of NC files at their original relative paths."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path


MANIFEST_FIELDS = [
    "source_relative_path",
    "normalized_relative_path",
    "program_file",
    "process_folder",
    "stripped_wrapper",
    "source_size_bytes",
]


def build_manifest_rows(source_root: Path) -> list[dict[str, object]]:
    """List NC files and check for duplicate case-insensitive relative paths."""
    nc_files = sorted(
        path for path in source_root.rglob("*")
        if path.suffix.casefold() == ".h" and path.is_file()
    )
    if not nc_files:
        raise FileNotFoundError(f"No .H NC files found under: {source_root}")

    manifest_rows = []
    seen_paths: dict[str, str] = {}
    for source in nc_files:
        relative = source.relative_to(source_root)
        relative_path = relative.as_posix()
        key = relative_path.casefold()
        if key in seen_paths:
            raise ValueError(f"NC path collision: {seen_paths[key]} and {relative_path}")
        seen_paths[key] = relative_path
        manifest_rows.append(
            {
                "source_relative_path": relative_path,
                "normalized_relative_path": relative_path,
                "program_file": relative.name,
                "process_folder": relative.parent.as_posix() if relative.parent != Path(".") else "",
                "stripped_wrapper": "",
                "source_size_bytes": source.stat().st_size,
            }
        )
    return manifest_rows


def normalize_nc_structure(source_root: Path, manifest_path: Path) -> int:
    """Write the NC path manifest using the original source folder structure."""
    source_root = source_root.resolve()
    if not source_root.is_dir():
        raise FileNotFoundError(f"NC source folder not found: {source_root}")

    manifest_rows = build_manifest_rows(source_root)

    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with manifest_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=MANIFEST_FIELDS)
        writer.writeheader()
        writer.writerows(manifest_rows)
    print(f"nc_files={len(manifest_rows)} source={source_root}")
    print(f"manifest={manifest_path}")
    return len(manifest_rows)


def main() -> None:
    """Read the source and manifest paths from the command line."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    args = parser.parse_args()
    normalize_nc_structure(args.source, args.manifest)


if __name__ == "__main__":
    main()
