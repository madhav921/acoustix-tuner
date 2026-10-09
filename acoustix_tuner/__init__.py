"""
Acoustix Tuner - Professional Audio Enhancement for Lectures
============================================================

A Python library and application for enhancing audio quality in video recordings.
Perfect for lectures, podcasts, presentations, and any speech-based content.

Features:
    - Noise reduction (removes background noise, hum, hiss)
    - Voice enhancement (boosts speech clarity)
    - Dynamic compression (balances quiet/loud parts)
    - Volume normalization (consistent loudness)
    - De-essing (reduces harsh sibilants)

Quick Start:
    >>> from acoustix_tuner import AudioProcessor, EnhancementSettings
    >>> 
    >>> # Use a preset
    >>> settings = EnhancementSettings.preset_standard()
    >>> processor = AudioProcessor(settings)
    >>> processor.process_video("lecture.mp4", "enhanced.mp4")

For GUI:
    $ acoustix-tuner

For CLI:
    $ acoustix-tune input.mp4 output.mp4 --preset aggressive
"""

__version__ = "1.0.0"
__author__ = "Madhav"
__email__ = ""
__description__ = "Professional audio enhancement for lecture recordings"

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
