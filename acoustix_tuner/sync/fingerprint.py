"""
Coarse search: where in the microphone recording is this minute of video?

Each recording is reduced to the rise and fall of energy in eight speech bands,
100 times a second. That pattern survives a distant, echoing, noisy camera
microphone far better than the waveform does, and it is small enough to search a
two-hour recording in well under a second per window.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, List, Optional, Sequence, Tuple

import numpy as np
from scipy import fft as sfft
from scipy.ndimage import uniform_filter1d

from .audio_analyzer import FEATURE_RATE, TrackAnalysis

_CANDIDATES = 4


@dataclass(frozen=True)
class Anchor:
    """A candidate match for one video window."""

    window: int          # which video window this belongs to
    video_time: float    # window centre
    offset: float        # audio_time - video_time
    score: float         # standard deviations above the background


def modulation(track: TrackAnalysis) -> np.ndarray:
    """Band energies with steady noise and slow level changes removed."""
    bands = track.bands_db
    if bands.shape[1] == 0:
        return bands
    # Anything below the background is noise in both recordings: flatten it.
    floor = np.percentile(bands, 15, axis=1, keepdims=True).astype(np.float32)
    feat = np.maximum(bands, floor)
    feat = feat - uniform_filter1d(feat, size=FEATURE_RATE * 2, axis=1, mode="nearest")
    scale = feat.std(axis=1, keepdims=True)
    return feat / np.maximum(scale, 1e-3)


class FingerprintSearcher:
    """Finds video windows inside one microphone recording."""

    def __init__(self, camera: TrackAnalysis, microphone: TrackAnalysis):
        self._cam = modulation(camera)
        self._mic = modulation(microphone)
        self._nfft = sfft.next_fast_len(self._mic.shape[1] * 2, real=True)
        self._mic_fft = sfft.rfft(self._mic, self._nfft, axis=1)
        energy = np.sum(self._mic ** 2, axis=0, dtype=np.float64)
        self._mic_energy = np.concatenate(([0.0], np.cumsum(energy)))

    def pick_windows(self, start_s: float, end_s: float, count: int,
                     length_s: float) -> List[Tuple[int, int]]:
        """Choose the liveliest ``length_s`` window in each of ``count`` sections."""
        length = int(length_s * FEATURE_RATE)
        lo = max(0, int(start_s * FEATURE_RATE))
        hi = min(self._cam.shape[1], int(end_s * FEATURE_RATE))
        if hi - lo < length or length <= 0:
            return []
        activity = np.concatenate(([0.0], np.cumsum(np.sum(self._cam[:, lo:hi] ** 2, axis=0,
                                                           dtype=np.float64))))
        totals = activity[length:] - activity[:-length]
        starts = []
        for section in np.array_split(np.arange(totals.size), min(count, totals.size)):
            starts.append(lo + int(section[np.argmax(totals[section])]))
        return [(s, s + length) for s in sorted(set(starts))]

    def search(self, windows: Sequence[Tuple[int, int]], min_score: float,
               check_cancel: Optional[Callable[[], None]] = None) -> List[Anchor]:
        """Best few positions in the microphone recording for every video window."""
        anchors: List[Anchor] = []
        mic_frames = self._mic.shape[1]
        for index, (a, b) in enumerate(windows):
            if check_cancel:
                check_cancel()
            query = self._cam[:, a:b]
            length = b - a
            norm = float(np.sqrt(np.sum(query ** 2, dtype=np.float64)))
            if norm < 1e-6 or mic_frames < length // 2:
                continue
            # Zero-padding lets a window hang over either end of the recording.
            spectrum = np.sum(self._mic_fft * np.conj(sfft.rfft(query, self._nfft, axis=1)),
                              axis=0)
            corr = sfft.irfft(spectrum, self._nfft)
            lags = np.arange(-(length // 2), mic_frames - length // 2)
            corr = corr[lags]        # negative lags wrap around, as intended
            lo = np.clip(lags, 0, mic_frames)
            hi = np.clip(lags + length, 0, mic_frames)
            energy = self._mic_energy[hi] - self._mic_energy[lo]
            typical = self._mic_energy[-1] / mic_frames * length
            ncc = corr / (norm * np.sqrt(np.maximum(energy, 0.25 * typical) + 1e-9))

            spread = 1.4826 * float(np.median(np.abs(ncc - np.median(ncc)))) + 1e-9
            scores = (ncc - np.median(ncc)) / spread
            centre = (a + b) / 2 / FEATURE_RATE
            for _ in range(_CANDIDATES):
                peak = int(np.argmax(scores))
                if scores[peak] < min_score:
                    break
                offset = (lags[peak] - a) / FEATURE_RATE
                anchors.append(Anchor(index, centre, offset, float(scores[peak])))
                scores[max(0, peak - FEATURE_RATE):peak + FEATURE_RATE] = -np.inf
        return anchors


@dataclass(frozen=True)
class Consensus:
    """The offset most windows agree on."""

    members: List[Anchor]
    dissenters: List[Anchor]     # clear matches that point somewhere else
    rival_support: float         # strength of the best competing offset, 0..1


def find_consensus(anchors: Sequence[Anchor], max_drift_ppm: float) -> Optional[Consensus]:
    """Group anchors that could lie on one timeline and return the strongest group."""
    if not anchors:
        return None
    slope = max_drift_ppm * 1e-6

    def group(seed: Anchor) -> List[Anchor]:
        best = {}
        for a in anchors:
            tolerance = 0.06 + slope * abs(a.video_time - seed.video_time)
            if abs(a.offset - seed.offset) <= tolerance:
                if a.window not in best or a.score > best[a.window].score:
                    best[a.window] = a
        return list(best.values())

    groups = [group(a) for a in anchors]
    weights = [sum(a.score for a in g) for g in groups]
    winner = int(np.argmax(weights))
    members = sorted(groups[winner], key=lambda a: a.video_time)
    windows = {a.window for a in members}

    # The single best candidate of every other window that clearly disagrees.
    top = {}
    for a in anchors:
        if a.window not in top or a.score > top[a.window].score:
            top[a.window] = a
    dissenters = [a for w, a in sorted(top.items()) if w not in windows]

    centre = anchors[winner].offset
    rivals = [w for a, w in zip(anchors, weights)
              if abs(a.offset - centre) > 0.5 + slope * 7200]
    rival = max(rivals) / weights[winner] if rivals else 0.0
    return Consensus(members, dissenters, float(rival))
