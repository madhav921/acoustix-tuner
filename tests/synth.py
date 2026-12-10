"""
Ground-truth test signals.

``speech_like`` is pulse-excited, formant-filtered and broken into syllables, words
and pauses, so it has the structure (and the awkward silences) of real teaching.
``render_camera`` and ``render_microphone`` then "record" the same speech with two
different devices, each with its own clock, position, noise and start time.
"""

from __future__ import annotations

import numpy as np
from scipy import signal


def speech_like(duration: float, sr: int = 16000, seed: int = 0) -> np.ndarray:
    """Speech-like mono float32 signal that never repeats."""
    rng = np.random.default_rng(seed)
    out = np.zeros(int(duration * sr) + sr, dtype=np.float32)
    pos = int(0.05 * sr)
    while pos < duration * sr:
        for _ in range(rng.integers(2, 9)):                     # words in a phrase
            for _ in range(rng.integers(1, 4)):                 # syllables in a word
                n = int(sr * rng.uniform(0.09, 0.28))
                pitch = rng.uniform(140, 260) * np.linspace(1, rng.uniform(0.85, 1.15), n)
                phase = np.cumsum(pitch / sr)
                pulses = np.diff(np.floor(phase), prepend=0.0)
                voiced = signal.lfilter([1], [1, -0.95], pulses)
                syllable = np.zeros(n)
                for f, bw, g in ((rng.uniform(300, 900), 80, 1.0),
                                 (rng.uniform(1000, 2300), 110, 0.6),
                                 (rng.uniform(2400, 3300), 160, 0.35)):
                    r = np.exp(-np.pi * bw / sr)
                    a = [1, -2 * r * np.cos(2 * np.pi * f / sr), r * r]
                    syllable += g * signal.lfilter([1 - r], a, voiced)
                if rng.random() < 0.5:                          # leading consonant
                    k = int(sr * rng.uniform(0.02, 0.07))
                    hiss = np.diff(rng.standard_normal(k + 1)) * 0.06
                    syllable[:min(k, n)] += hiss[:n]
                syllable *= np.hanning(n) ** 0.5 * rng.uniform(0.4, 1.0)
                end = min(pos + n, out.size)
                if end <= pos:
                    break
                out[pos:end] += syllable[:end - pos]
                pos += n
            pos += int(sr * rng.uniform(0.03, 0.12))
        pos += int(sr * (rng.uniform(0.3, 1.2) if rng.random() < 0.85 else rng.uniform(1.5, 4)))
    out = out[:int(duration * sr)]
    return (out / (np.abs(out).max() + 1e-9) * 0.6).astype(np.float32)


def room(sr: int, rt60: float = 0.5, seed: int = 1) -> np.ndarray:
    """Impulse response of a reverberant classroom (direct sound at sample 0)."""
    rng = np.random.default_rng(seed)
    n = int(rt60 * sr)
    tail = rng.standard_normal(n) * 10 ** (-3 * np.arange(n) / n) * 0.12
    tail[:int(0.004 * sr)] = 0
    tail[0] = 1.0
    return tail


def add_noise(x: np.ndarray, snr_db: float, seed: int = 2) -> np.ndarray:
    """Pink-ish background noise relative to the level of the active signal."""
    rng = np.random.default_rng(seed)
    noise = signal.lfilter([1], [1, -0.9], rng.standard_normal(x.size))
    active = x[np.abs(x) > 0.02 * np.abs(x).max()]
    noise *= np.sqrt(np.mean(active ** 2)) / np.sqrt(np.mean(noise ** 2)) / 10 ** (snr_db / 20)
    return x + noise


def sample_at(x: np.ndarray, positions: np.ndarray) -> np.ndarray:
    """Band-limited-enough reading of ``x`` at fractional positions (0 outside)."""
    up = 4
    fine = signal.resample_poly(x, up, 1)
    return np.interp(positions * up, np.arange(fine.size), fine, left=0.0, right=0.0)


def render_camera(scene: np.ndarray, sr: int, snr_db: float = 15.0, rt60: float = 0.5,
                  seed: int = 3) -> np.ndarray:
    """The scene as heard by a camera across the room. Time 0 = scene time 0."""
    wet = signal.fftconvolve(scene, room(sr, rt60, seed))[:scene.size]
    return (add_noise(wet, snr_db, seed) * 0.25).astype(np.float32)


def render_microphone(scene: np.ndarray, sr: int, offset: float = 0.0, ppm: float = 0.0,
                      duration: float = None, snr_db: float = 35.0,
                      seed: int = 4) -> np.ndarray:
    """
    The scene as recorded by the microphone, where
    ``microphone_time = offset + (1 + ppm/1e6) * scene_time``.
    """
    rate = 1 + ppm * 1e-6
    if duration is None:
        duration = offset + rate * scene.size / sr
    t_mic = np.arange(int(duration * sr)) / sr
    x = sample_at(scene, (t_mic - offset) / rate * sr)
    return (add_noise(x, snr_db, seed) * 0.8).astype(np.float32)
