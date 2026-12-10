"""
End-to-end self-test of an installed copy.

Makes a short video and microphone recording with known timing, runs the Class Video
Maker on them, and checks the result independently. Used by the Windows build to
prove that the packaged program (with its bundled FFmpeg) really works.

    AcoustixTuner.exe --self-test [report.txt]
    python -m acoustix_tuner --self-test
"""

from __future__ import annotations

import logging
import os
import subprocess
import sys
import tempfile
import time
import traceback
from pathlib import Path

import numpy as np
from scipy import signal

RATE = 16000
OFFSET, PPM = 3.25, 150.0   # 150 ppm moves the sound 11 ms over the clip


def _speech_like(seconds: float, seed: int = 1) -> np.ndarray:
    """Syllable-like bursts of voiced, formant-filtered sound with pauses."""
    rng = np.random.default_rng(seed)
    out = np.zeros(int(seconds * RATE), np.float32)
    pos = 0
    while pos < out.size:
        n = int(RATE * rng.uniform(0.1, 0.3))
        pitch = rng.uniform(120, 250)
        t = np.arange(n) / RATE
        voiced = signal.square(2 * np.pi * pitch * t, 0.1) + 0.3 * rng.standard_normal(n)
        f = rng.uniform(400, 2500)
        b, a = signal.butter(2, [f * 0.8 / (RATE / 2), min(0.95, f * 1.25 / (RATE / 2))], "band")
        burst = signal.lfilter(b, a, voiced) * np.hanning(n)
        end = min(out.size, pos + n)
        out[pos:end] = burst[:end - pos]
        pos += n + int(RATE * (rng.uniform(0.02, 0.1) if rng.random() < 0.7 else rng.uniform(0.3, 1.2)))
    return out / (np.abs(out).max() + 1e-9) * 0.5


def _write_wav(path: Path, samples: np.ndarray) -> None:
    import soundfile as sf
    sf.write(str(path), samples, RATE, subtype="PCM_16")


def run_self_test(work: Path) -> str:
    from . import __version__
    from .class_video import ClassVideoMaker, ClassVideoOptions
    from .media.tools import ffmpeg, ffprobe

    lines = [f"Acoustix Tuner {__version__} self-test",
             f"ffmpeg: {ffmpeg()}", f"ffprobe: {ffprobe()}"]
    scene = _speech_like(75)
    rng = np.random.default_rng(2)
    room = np.zeros(int(0.3 * RATE))
    room[0] = 1
    room[int(0.004 * RATE):] = rng.standard_normal(room.size - int(0.004 * RATE)) * 0.05 * \
        np.exp(-np.arange(room.size - int(0.004 * RATE)) / (0.06 * RATE))
    camera = signal.fftconvolve(scene, room)[:scene.size] * 0.3 + rng.standard_normal(scene.size) * 0.01
    rate = 1 + PPM * 1e-6
    t_mic = np.arange(int((OFFSET + 75 * rate + 2) * RATE)) / RATE
    mic = np.interp((t_mic - OFFSET) / rate * RATE, np.arange(scene.size), scene, 0, 0)
    _write_wav(work / "camera.wav", camera.astype(np.float32))
    _write_wav(work / "mic.wav", (mic * 0.8).astype(np.float32))

    video = work / "Self test class.mp4"
    subprocess.run([ffmpeg(), "-y", "-v", "error", "-f", "lavfi", "-i",
                    "testsrc=s=320x240:r=25:d=75", "-i", str(work / "camera.wav"),
                    "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
                    "-c:a", "aac", "-shortest", str(video)], check=True,
                   creationflags=0x08000000 if os.name == "nt" else 0)
    started = time.time()
    result = ClassVideoMaker(ClassVideoOptions()).create(str(video), str(work / "mic.wav"))
    lines.append(f"made {Path(result.output_path).name} in {time.time() - started:.1f}s")
    lines.append(f"offset {result.sync.offset:+.4f}s (true {OFFSET:+.4f}s), drift "
                 f"{result.sync.drift_ppm:+.1f} ppm (true {PPM:+.1f} ppm), "
                 f"enhancement {result.enhancement}")

    # Independent check: the finished sound must be the scene, on time.
    out = subprocess.run([ffmpeg(), "-v", "error", "-i", result.output_path, "-map", "0:a:0",
                          "-ac", "1", "-ar", str(RATE), "-f", "f32le", "-"], check=True,
                         capture_output=True,
                         creationflags=0x08000000 if os.name == "nt" else 0).stdout
    heard = np.frombuffer(out, np.float32)
    worst = 0.0
    for centre in (8, 37, 67):
        ref = scene[(centre - 4) * RATE:(centre + 4) * RATE]
        piece = heard[(centre - 5) * RATE:(centre + 5) * RATE]
        lag = (int(np.argmax(signal.correlate(piece, ref, "valid"))) - RATE) / RATE
        lines.append(f"sync at {centre}s: {lag * 1000:+.1f} ms")
        worst = max(worst, abs(lag))
    if worst > 0.03:
        raise AssertionError(f"sound is {worst * 1000:.0f} ms out of sync")
    if abs(result.sync.offset - OFFSET) > 0.01 or abs(result.sync.drift_ppm - PPM) > 5:
        raise AssertionError("timing was measured wrongly")
    lines.append("PASSED")
    return "\n".join(lines)


def main(argv=None) -> int:
    argv = sys.argv[2:] if argv is None else argv
    report_path = Path(argv[0]) if argv else None
    logging.basicConfig(level=logging.WARNING)
    with tempfile.TemporaryDirectory(prefix="acoustix_selftest_") as temp:
        try:
            report, code = run_self_test(Path(temp)), 0
        except Exception:                   # report every kind of failure
            report, code = "FAILED\n" + traceback.format_exc(), 1
    if report_path:
        report_path.write_text(report, encoding="utf-8")
    if sys.stdout:
        print(report)
    return code


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
