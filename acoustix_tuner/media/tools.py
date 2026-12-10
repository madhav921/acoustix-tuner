"""Finds the FFmpeg programs, whether bundled with the app or installed on the system."""

from __future__ import annotations

import os
import shutil
import sys
from functools import lru_cache
from pathlib import Path
from typing import Iterator, Optional

from ..errors import FFmpegNotFound

ENV_DIR = "ACOUSTIX_FFMPEG_DIR"

# Stops a console window flashing up for every FFmpeg call on Windows.
NO_WINDOW = 0x08000000 if os.name == "nt" else 0


def _candidate_dirs() -> Iterator[Path]:
    if os.environ.get(ENV_DIR):
        yield Path(os.environ[ENV_DIR])
    if getattr(sys, "frozen", False):           # PyInstaller build
        bundle = Path(getattr(sys, "_MEIPASS", Path(sys.executable).parent))
        yield bundle / "ffmpeg"
        yield Path(sys.executable).parent / "ffmpeg"
        yield Path(sys.executable).parent


@lru_cache(maxsize=None)
def find_tool(name: str) -> Optional[str]:
    """Full path of ``ffmpeg`` or ``ffprobe``, or None. Bundled copies win."""
    filename = name + (".exe" if os.name == "nt" else "")
    for folder in _candidate_dirs():
        path = folder / filename
        if path.is_file():
            return str(path)
    return shutil.which(name)


def require_tool(name: str) -> str:
    path = find_tool(name)
    if path is None:
        raise FFmpegNotFound(f"{name} was not found")
    return path


def ffmpeg() -> str:
    return require_tool("ffmpeg")


def ffprobe() -> str:
    return require_tool("ffprobe")
