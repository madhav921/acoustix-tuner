"""
Acoustix Tuner - Studio Quality Audio Enhancement
=================================================

Professional audio enhancement for lectures, podcasts, and presentations.

Features:
    - Noise reduction
    - Echo/reverb removal
    - Voice enhancement
    - De-harshing
    - Dynamic compression
    - Volume normalization
    - Auto file naming
    - Class Video Maker: joins a video with a separate microphone recording

Quick Start:
    >>> from acoustix_tuner import AudioProcessor, EnhancementSettings
    >>> processor = AudioProcessor()
    >>> processor.process_video("lecture.mp4")

GUI:
    $ acoustix-tuner

CLI:
    $ acoustix-tune lecture.mp4 --preset standard
"""

__version__ = "1.3.0"
__author__ = "Madhav"

from .processor import (
    AudioProcessor,
    EnhancementSettings,
    ProcessingError,
    ProcessingCancelled,
    FFmpegNotFound,
    check_ffmpeg,
    get_media_info,
)
from .class_video import ClassVideoMaker, ClassVideoOptions, ClassVideoResult
from .errors import Remedy, UserError

__all__ = [
    "AudioProcessor",
    "EnhancementSettings",
    "ProcessingError",
    "ProcessingCancelled",
    "FFmpegNotFound",
    "check_ffmpeg",
    "get_media_info",
    "ClassVideoMaker",
    "ClassVideoOptions",
    "ClassVideoResult",
    "Remedy",
    "UserError",
    "__version__",
]
