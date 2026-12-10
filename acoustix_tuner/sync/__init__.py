"""
Acoustix Tuner - Synchronization Engine
=======================================
Works out how an external microphone recording lines up with the sound the
camera recorded, using only the audio itself.

The engine knows nothing about files, FFmpeg or the GUI: it takes two arrays of
mono samples and returns a :class:`SyncResult`.

    >>> from acoustix_tuner.sync import SyncEngine
    >>> result = SyncEngine().synchronize(camera, microphone, sample_rate=8000)
    >>> result.ok, result.time_map.offset, result.drift_ppm
"""

from .models import (
    Confidence,
    Gap,
    MatchWindow,
    SyncConfig,
    SyncResult,
    SyncStatus,
    TimeMap,
)
from .sync_engine import SyncEngine

__all__ = [
    "Confidence",
    "Gap",
    "MatchWindow",
    "SyncConfig",
    "SyncEngine",
    "SyncResult",
    "SyncStatus",
    "TimeMap",
]
