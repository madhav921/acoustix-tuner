"""Builds real media files with FFmpeg and measures results against ground truth."""

from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy import signal

import synth
from acoustix_tuner.media.tools import ffmpeg

SCENE_RATE = 16000


def run(*args) -> None:
    subprocess.run([ffmpeg(), "-y", "-v", "error", "-nostdin", *map(str, args)], check=True)


def make_video(path: Path, scene: np.ndarray, *, snr_db: float = 15, channels: int = 1,
               rate: int = 48000, video_args=("-c:v", "libx264", "-preset", "ultrafast",
                                              "-pix_fmt", "yuv420p"),
               audio_args=("-c:a", "aac", "-b:a", "96k"), audio_delay: float = 0.0,
               video_delay: float = 0.0, fps: int = 25, sound: bool = True) -> Path:
    """A test pattern filmed while ``scene`` plays; picture time = scene time."""
    seconds = scene.size / SCENE_RATE
    wav = path.with_suffix(".camera.wav")
    heard = synth.render_camera(scene, SCENE_RATE, snr_db)
    heard = heard[int(audio_delay * SCENE_RATE):]
    sf.write(wav, np.repeat(heard[:, None], channels, axis=1), SCENE_RATE)
    args = ["-itsoffset", video_delay, "-f", "lavfi", "-i",
            f"testsrc=s=320x180:r={fps}:d={seconds - video_delay}"]
    if sound:
        args += ["-itsoffset", audio_delay, "-i", wav, "-map", "0:v", "-map", "1:a",
                 *audio_args, "-ar", rate]
    run(*args, *video_args, path)
    wav.unlink()
    return path


def make_mic(path: Path, scene: np.ndarray, *, offset: float = 0.0, ppm: float = 0.0,
             rate: int = 48000, layout: str = "mono", duration: float = None,
             snr_db: float = 35, codec_args=()) -> Path:
    """The microphone's own file: mic_time = offset + (1 + ppm/1e6) * scene_time."""
    mono = synth.render_microphone(scene, SCENE_RATE, offset, ppm, duration, snr_db)
    data = {"mono": mono[:, None],
            "stereo": np.stack([mono, mono], 1),
            "left": np.stack([mono, np.zeros_like(mono)], 1),
            "inverted": np.stack([mono, -0.8 * mono], 1)}[layout]
    wav = path.with_suffix(".master.wav")
    sf.write(wav, data, SCENE_RATE, subtype="PCM_16")
    run("-i", wav, "-ar", rate, *codec_args, path)
    wav.unlink()
    return path


def decode(path: Path, stream: str = "0:a:0", channels: int = 1) -> np.ndarray:
    """Soundtrack on the file's own timeline (time 0 = earliest stream), at 16 kHz."""
    out = subprocess.run(
        [ffmpeg(), "-v", "error", "-nostdin", "-i", str(path), "-map", stream,
         "-af", "aresample=async=1:first_pts=0", "-ac", str(channels), "-ar", str(SCENE_RATE),
         "-f", "f32le", "-"], check=True, capture_output=True).stdout
    return np.frombuffer(out, dtype=np.float32).reshape(-1, channels)


def sync_errors(output: Path, scene: np.ndarray, at=(0.06, 0.5, 0.94), window: float = 8.0,
                channel: int = 0, channels: int = 1, picture_starts: float = 0.0) -> list:
    """
    Seconds by which the finished soundtrack is late against the picture, at the
    beginning, middle and end.

    Independent of the engine under test: plain cross-correlation with the clean scene.
    ``picture_starts`` is the scene time shown in the first video frame.
    """
    from acoustix_tuner.media.probe import probe
    # Scene time s is file time s + shift: the picture is the reference.
    shift = probe(str(output)).video_start - picture_starts
    heard = decode(output, channels=channels)[:, channel]
    heard = heard[int(round(shift * SCENE_RATE)):] if shift >= 0 else \
        np.concatenate((np.zeros(int(round(-shift * SCENE_RATE)), np.float32), heard))
    n, pad = int(window * SCENE_RATE), SCENE_RATE // 2
    errors = []
    for fraction in at:
        centre = int(np.clip(fraction * scene.size, n // 2, scene.size - n // 2))
        reference = scene[centre - n // 2:centre + n // 2]
        lo = centre - n // 2 - pad
        piece = np.zeros(n + 2 * pad, dtype=np.float32)
        a, b = max(0, lo), min(heard.size, lo + piece.size)
        piece[a - lo:b - lo] = heard[a:b]
        corr = signal.correlate(piece, reference, mode="valid")
        strength = np.max(corr) / (np.linalg.norm(reference) * np.linalg.norm(piece) + 1e-9)
        assert strength > 0.4, f"soundtrack does not contain the scene at {fraction:.0%}"
        errors.append((int(np.argmax(corr)) - pad) / SCENE_RATE)
    return errors


def video_packets_md5(path: Path) -> str:
    """Checksum of the compressed picture, independent of the container."""
    return subprocess.run([ffmpeg(), "-v", "error", "-nostdin", "-i", str(path), "-map", "0:v:0",
                           "-c", "copy", "-f", "md5", "-"], check=True,
                          capture_output=True).stdout.decode()
