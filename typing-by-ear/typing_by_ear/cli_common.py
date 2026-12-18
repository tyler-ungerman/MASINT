"""Paths and helpers shared by the command modules."""

from pathlib import Path

DEFAULT_SESSIONS_DIRECTORY = Path("data/sessions")


def session_directories(root: Path) -> list[Path]:
    return sorted(path for path in Path(root).iterdir() if (path / "session.json").exists())
