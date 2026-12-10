"""Remembered choices and the technical log, kept in the user's own app-data folder."""

from __future__ import annotations

import json
import logging
import logging.handlers
import os
import sys
from dataclasses import asdict, dataclass, fields
from pathlib import Path

log = logging.getLogger(__name__)


def data_dir() -> Path:
    if os.name == "nt":
        base = Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local")
    elif sys.platform == "darwin":
        base = Path.home() / "Library" / "Application Support"
    else:
        base = Path(os.environ.get("XDG_STATE_HOME") or Path.home() / ".local" / "state")
    folder = base / "AcoustixTuner"
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def log_dir() -> Path:
    folder = data_dir() / "logs"
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def setup_logging() -> Path:
    """Write detailed diagnostics to a rotating log file. Returns its path."""
    path = log_dir() / "acoustix-tuner.log"
    root = logging.getLogger()
    if not any(getattr(h, "_acoustix", False) for h in root.handlers):
        handler = logging.handlers.RotatingFileHandler(path, maxBytes=2_000_000, backupCount=5,
                                                       encoding="utf-8")
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
        handler._acoustix = True
        root.addHandler(handler)
        root.setLevel(logging.INFO)
    return path


@dataclass
class Settings:
    video_folder: str = ""
    audio_folder: str = ""
    enhance_voice: bool = True
    dark_theme: bool = False

    @classmethod
    def path(cls) -> Path:
        return data_dir() / "settings.json"

    @classmethod
    def load(cls) -> "Settings":
        try:
            data = json.loads(cls.path().read_text(encoding="utf-8"))
            known = {f.name for f in fields(cls)}
            return cls(**{k: v for k, v in data.items() if k in known})
        except FileNotFoundError:
            return cls()
        except (OSError, ValueError, TypeError) as error:
            log.warning("settings could not be read, using defaults: %s", error)
            return cls()

    def save(self) -> None:
        try:
            temp = self.path().with_suffix(".tmp")
            temp.write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")
            os.replace(temp, self.path())
        except OSError as error:
            log.warning("settings could not be saved: %s", error)
