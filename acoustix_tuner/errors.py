"""Exceptions shared by the whole package."""

from enum import Enum
from typing import Optional


class ProcessingError(Exception):
    """Processing failed."""


class Remedy(Enum):
    """Something the user can agree to that lets a stopped job continue."""

    FILL_FROM_CAMERA = "fill_from_camera"
    CONVERT_VIDEO = "convert_video"


class UserError(ProcessingError):
    """
    A problem explained in plain language, safe to show on the main screen.

    ``details`` goes to the log only. ``remedy`` is set when the job can continue
    once the user has agreed to something it must not do silently.
    """

    def __init__(self, message: str, details: str = "", remedy: Optional[Remedy] = None):
        super().__init__(message)
        self.message = message
        self.details = details
        self.remedy = remedy


class ProcessingCancelled(Exception):
    """The user cancelled the job."""


class FFmpegNotFound(Exception):
    """FFmpeg or FFprobe is not available."""
