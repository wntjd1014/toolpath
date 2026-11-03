"""Manage numbered model-output folders."""

from __future__ import annotations

import re
from pathlib import Path


def numbered_run_dirs(base_dir: Path, model_name: str) -> list[tuple[int, Path]]:
    """Return numbered model folders sorted by their numeric suffix."""
    base_dir = Path(base_dir)
    pattern = re.compile(rf"^{re.escape(model_name)}_(\d+)$", re.IGNORECASE)
    runs = []
    if base_dir.exists():
        for path in base_dir.iterdir():
            match = pattern.match(path.name) if path.is_dir() else None
            if match:
                runs.append((int(match.group(1)), path))
    return sorted(runs)


def create_run_dir(base_dir: Path, model_name: str) -> Path:
    """Create and return the next model_name_N output folder."""
    base_dir = Path(base_dir)
    runs = numbered_run_dirs(base_dir, model_name)
    next_number = runs[-1][0] + 1 if runs else 1
    run_dir = base_dir / f"{model_name}_{next_number}"
    run_dir.mkdir(parents=True, exist_ok=False)
    return run_dir


def latest_run_dir(base_dir: Path, model_name: str) -> Path:
    """Return the latest numbered folder or the legacy base folder."""
    runs = [(number, path) for number, path in numbered_run_dirs(base_dir, model_name) if any(path.iterdir())]
    return runs[-1][1] if runs else Path(base_dir)
