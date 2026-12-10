"""Cheap, bounded-memory measurements on low-rate mono audio."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np

FEATURE_RATE = 100          # feature frames per second
_N_FFT = 256
_BAND_EDGES_HZ = (200, 400, 600, 850, 1150, 1550, 2050, 2700, 3600)
_FLOOR_DB = -90.0
_BLOCK_FRAMES = 20000       # frames analysed at once


def as_float(samples: np.ndarray) -> np.ndarray:
    """Return samples as float32 in -1..1 (copies only the slice it is given)."""
    if samples.dtype == np.int16:
        return samples.astype(np.float32) / 32768.0
    return samples.astype(np.float32, copy=False)


@dataclass
class TrackAnalysis:
    """Per-frame measurements of one recording, 100 frames per second."""

    samples: np.ndarray         # original mono samples (may be a memmap)
    sample_rate: int
    bands_db: np.ndarray        # (bands, frames) energy per speech band
    level_db: np.ndarray        # (frames,) broadband level in dBFS

    @property
    def duration(self) -> float:
        return len(self.samples) / self.sample_rate

    def slice(self, start: int, stop: int) -> np.ndarray:
        """Float samples start..stop, zero-padded outside the recording."""
        out = np.zeros(stop - start, dtype=np.float32)
        lo, hi = max(start, 0), min(stop, len(self.samples))
        if hi > lo:
            out[lo - start:hi - start] = as_float(self.samples[lo:hi])
        return out


def analyze(samples: np.ndarray, sample_rate: int) -> TrackAnalysis:
    """Measure band energies and level, reading ``samples`` block by block."""
    if samples.ndim != 1:
        raise ValueError("analysis needs mono audio")
    hop = sample_rate // FEATURE_RATE
    frames = max(0, (len(samples) - _N_FFT) // hop + 1)
    window = np.hanning(_N_FFT).astype(np.float32)
    freqs = np.fft.rfftfreq(_N_FFT, 1.0 / sample_rate)
    masks = [(freqs >= lo) & (freqs < hi)
             for lo, hi in zip(_BAND_EDGES_HZ[:-1], _BAND_EDGES_HZ[1:])]

    bands = np.full((len(masks), frames), _FLOOR_DB, dtype=np.float32)
    level = np.full(frames, _FLOOR_DB, dtype=np.float32)
    floor = 10 ** (_FLOOR_DB / 10)

    for first in range(0, frames, _BLOCK_FRAMES):
        count = min(_BLOCK_FRAMES, frames - first)
        block = as_float(samples[first * hop:(first + count - 1) * hop + _N_FFT])
        view = np.lib.stride_tricks.sliding_window_view(block, _N_FFT)[::hop]
        level[first:first + count] = 10 * np.log10(np.mean(view ** 2, axis=1) + floor)
        power = np.abs(np.fft.rfft(view * window, axis=1)) ** 2 / (_N_FFT ** 2)
        for i, mask in enumerate(masks):
            bands[i, first:first + count] = 10 * np.log10(power[:, mask].sum(axis=1) + floor)

    return TrackAnalysis(samples, sample_rate, bands, level)


def is_silent(track: TrackAnalysis, threshold_dbfs: float) -> bool:
    """True when even the loudest moments are below the threshold."""
    if track.level_db.size == 0:
        return True
    return float(np.percentile(track.level_db, 99.5)) < threshold_dbfs


def silent_runs(level_db: np.ndarray, threshold_dbfs: float,
                min_duration_s: float) -> List[Tuple[float, float]]:
    """Stretches (start, end seconds) that stay below ``threshold_dbfs``."""
    quiet = np.concatenate(([False], level_db < threshold_dbfs, [False]))
    edges = np.flatnonzero(np.diff(quiet.astype(np.int8)))
    runs = edges.reshape(-1, 2) / FEATURE_RATE
    return [(float(a), float(b)) for a, b in runs if b - a >= min_duration_s]


@dataclass(frozen=True)
class VoiceQuality:
    """Rough quality estimate used to choose how much enhancement to apply."""

    speech_dbfs: float
    noise_dbfs: float
    clipped_fraction: float
    quietest_start_s: Optional[float]   # best place to learn the background noise

    @property
    def snr_db(self) -> float:
        return self.speech_dbfs - self.noise_dbfs


def voice_quality(track: TrackAnalysis, noise_window_s: float = 1.0) -> VoiceQuality:
    """Estimate speech level, background noise level and clipping."""
    level = track.level_db
    live = level[level > -85.0]      # ignore digital silence (muted / not recording)
    if live.size < FEATURE_RATE:
        return VoiceQuality(_FLOOR_DB, _FLOOR_DB, 0.0, None)
    speech = float(np.percentile(live, 90))
    noise = float(np.percentile(live, 10))

    # Quietest stretch that is real room tone rather than digital silence.
    n = int(noise_window_s * FEATURE_RATE)
    quietest = None
    if level.size > n:
        blocks = level[:level.size // n * n].reshape(-1, n)
        loudest = blocks.max(axis=1)
        loudest[blocks.min(axis=1) <= -85.0] = np.inf
        best = int(np.argmin(loudest))
        if np.isfinite(loudest[best]) and loudest[best] < speech - 6:
            quietest = best * noise_window_s

    clipped = 0
    step = 1 << 22
    for i in range(0, len(track.samples), step):
        clipped += int(np.count_nonzero(np.abs(as_float(track.samples[i:i + step])) > 0.995))
    return VoiceQuality(speech, noise, clipped / max(1, len(track.samples)), quietest)
