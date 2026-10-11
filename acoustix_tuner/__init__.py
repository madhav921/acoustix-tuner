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

Quick Start:
    >>> from acoustix_tuner import AudioProcessor, EnhancementSettings
    >>> processor = AudioProcessor()
    >>> processor.process_video("lecture.mp4")

GUI:
    $ acoustix-tuner

CLI:
    $ acoustix-tune lecture.mp4 --preset standard
"""

__version__ = "1.2.0"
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

__all__ = [
    "AudioProcessor",
    "EnhancementSettings",
    "ProcessingError",
    "ProcessingCancelled",
    "FFmpegNotFound",
    "check_ffmpeg",
    "get_media_info",
    "__version__",
]
