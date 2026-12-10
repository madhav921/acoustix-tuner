"""
Fine search: exact delay between two short pieces of the same sound.

Uses generalised cross-correlation with (partial) phase transform. Whitening the
spectra keeps the peak sharp even when one microphone is across an echoing room.
"""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np
from scipy import fft as sfft

from .audio_analyzer import TrackAnalysis
from .models import MatchWindow, TimeMap

_BAND_HZ = (200.0, 3600.0)
_WHITENING = 0.85       # 1.0 = pure phase transform; slightly less resists noise


def phase_correlate(reference: np.ndarray, target: np.ndarray, sample_rate: int,
                    max_lag: int) -> Tuple[float, float]:
    """
    Delay of ``reference`` inside ``target``.

    ``target`` must start ``max_lag`` samples before the expected position and end
    ``max_lag`` after it. Returns ``(lag_samples, score)`` where the lag is relative
    to the expected position and the score is in standard deviations.
    """
    nfft = sfft.next_fast_len(len(target) + len(reference), real=True)
    taper = np.ones(len(reference), dtype=np.float32)
    edge = min(len(reference) // 8, sample_rate // 4)
    if edge > 1:
        ramp = np.hanning(edge * 2)[:edge].astype(np.float32)
        taper[:edge], taper[-edge:] = ramp, ramp[::-1]

    cross = sfft.rfft(target, nfft) * np.conj(sfft.rfft(reference * taper, nfft))
    freqs = np.arange(cross.size) * (sample_rate / nfft)
    cross[(freqs < _BAND_HZ[0]) | (freqs > _BAND_HZ[1])] = 0
    magnitude = np.abs(cross)
    peak_mag = magnitude.max()
    if not np.isfinite(peak_mag) or peak_mag <= 0:
        return 0.0, 0.0
    cross /= np.maximum(magnitude, peak_mag * 1e-9) ** _WHITENING

    corr = sfft.irfft(cross, nfft)[:2 * max_lag + 1]
    spread = 1.4826 * np.median(np.abs(corr)) + 1e-20
    peak = int(np.argmax(corr))
    score = float(corr[peak] / spread)

    lag = float(peak)
    if 0 < peak < corr.size - 1:     # parabolic interpolation
        left, mid, right = corr[peak - 1], corr[peak], corr[peak + 1]
        curve = left - 2 * mid + right
        if curve < 0:
            lag += float(0.5 * (left - right) / curve)
    return lag - max_lag, score


def match_window(camera: TrackAnalysis, microphone: TrackAnalysis, centre_s: float,
                 length_s: float, guess: TimeMap, margin_s: float) -> Optional[MatchWindow]:
    """Find the camera sound around ``centre_s`` in the microphone recording."""
    sr = camera.sample_rate
    n = int(length_s * sr)
    margin = int(margin_s * sr)
    start = int(round(centre_s * sr)) - n // 2
    reference = camera.slice(start, start + n)

    # Read the microphone along the guessed timeline, so that clock drift inside
    # the window does not blur the peak.
    positions = guess.offset * sr + guess.rate * np.arange(start - margin, start + n + margin,
                                                           dtype=np.float64)
    first = int(np.floor(positions[0]))
    raw = microphone.slice(first, int(np.ceil(positions[-1])) + 2)
    overlap = min(len(microphone.samples), first + raw.size) - max(0, first)
    if overlap < n * 0.6:
        return None
    if guess.rate == 1.0:
        target = raw[:positions.size]
    else:
        target = np.interp(positions - first, np.arange(raw.size), raw).astype(np.float32)

    if reference.std() < 1e-6 or target.std() < 1e-6:
        return None
    lag, score = phase_correlate(reference, target, sr, margin)
    centre = (start + n / 2) / sr
    return MatchWindow(centre, guess.to_audio(centre) + lag / sr * guess.rate, score)
