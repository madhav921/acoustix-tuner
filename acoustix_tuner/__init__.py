"""
Acoustix Tuner - Studio Quality Audio Enhancement
=================================================

Professional audio enhancement for lectures, podcasts, and presentations.
Delivers crystal-clear voice with no harshness, crackling, or echo.

Features:
    - Noise reduction (background noise, hum, hiss)
    - Echo/reverb removal
    - Voice enhancement with smooth EQ
    - De-harshing for pleasant sound
    - Dynamic compression for consistent volume
    - Volume normalization
    - Auto file naming with counters

Quick Start:
    >>> from acoustix_tuner import AudioProcessor, EnhancementSettings
    >>> 
    >>> processor = AudioProcessor()  # Uses studio-quality defaults
    >>> processor.process_video("lecture.mp4")  # Auto-names output
    
    >>> # Or with custom settings
    >>> settings = EnhancementSettings.preset_aggressive()
    >>> processor = AudioProcessor(settings)
    >>> processor.process_video("lecture.mp4", tag="cleaned")

GUI:
    $ acoustix-tuner

CLI:
    $ acoustix-tune lecture.mp4 --preset aggressive
"""

__version__ = "1.1.0"
__author__ = "Madhav"
__description__ = "Studio-quality audio enhancement for lectures and recordings"

from .processor import (
    AudioProcessor,
    EnhancementSettings,
    ProgressInfo,
    ProcessingStage,
    ProcessingError,
    ProcessingCancelled,
    FFmpegNotFound,
    check_ffmpeg,
    get_media_info,
)

__all__ = [
    "AudioProcessor",
    "EnhancementSettings",
    "ProgressInfo",
    "ProcessingStage",
    "ProcessingError",
    "ProcessingCancelled",
    "FFmpegNotFound",
    "check_ffmpeg",
    "get_media_info",
    "__version__",
]
