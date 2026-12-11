"""
Two-hour acceptance test.

Builds a 2-hour 720p class video (camera sound: reverberant, noisy, AAC) and a
2-hour-plus microphone recording (44.1 kHz stereo WAV, started earlier, with clock
drift), runs the real command-line program on them in its own process while
sampling its memory, then measures the result against the ground truth.

    python tests/long/run_two_hour_test.py [work folder]

Needs about 35 GB of free disk space (phone-like 15 GB video). Takes 15-30 minutes.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

import numpy as np
import psutil
import soundfile as sf
from scipy import signal

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import synth  # noqa: E402
from media_factory import SCENE_RATE, run, sync_errors  # noqa: E402

HOURS = float(os.environ.get("ACOUSTIX_TEST_HOURS", "2"))
SECONDS = int(HOURS * 3600)
OFFSET = 12.3          # microphone started 12.3 s before the camera
PPM = 37.0             # microphone clock runs 37 ppm fast (133 ms over 2 hours)
EXTRA = 40.0           # microphone kept running 40 s after the camera stopped
# Phone-like picture: 1080p H.264 at 17 Mbit/s is about 7.5 GB per hour.
VIDEO_MBPS = float(os.environ.get("ACOUSTIX_TEST_MBPS", "17"))
SIZE = os.environ.get("ACOUSTIX_TEST_SIZE", "1920x1080")


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def build_scene(path: Path) -> np.ndarray:
    total = SECONDS + int(EXTRA) + 30
    scene = np.lib.format.open_memmap(path, "w+", np.float32, (total * SCENE_RATE,))
    block = 600
    for i, start in enumerate(range(0, total, block)):
        n = min(block, total - start)
        scene[start * SCENE_RATE:(start + n) * SCENE_RATE] = synth.speech_like(n, SCENE_RATE, 100 + i)
    scene[1800 * SCENE_RATE:1890 * SCENE_RATE] = 0     # 90 s of silence (group work)
    scene.flush()
    return scene


def write_camera(scene: np.ndarray, wav: Path) -> None:
    """Room echo and noise, block by block with overlap-add."""
    ir = synth.room(SCENE_RATE, 0.5, 3)
    rng = np.random.default_rng(7)
    block = 60 * SCENE_RATE
    carry = np.zeros(ir.size - 1)
    with sf.SoundFile(wav, "w", SCENE_RATE, 1, "PCM_16") as out:
        for start in range(0, SECONDS * SCENE_RATE, block):
            x = scene[start:start + block].astype(np.float64)
            wet = signal.fftconvolve(x, ir)
            wet[:carry.size] += carry
            carry = wet[x.size:].copy()
            noise = signal.lfilter([1], [1, -0.9], rng.standard_normal(x.size)) * 0.03
            out.write(((wet[:x.size] + noise) * 0.2).astype(np.float32))


def write_microphone(scene: np.ndarray, wav: Path) -> None:
    """mic_time = OFFSET + (1 + PPM/1e6) * scene_time, read with 4x oversampling."""
    rate = 1 + PPM * 1e-6
    total = int((OFFSET + SECONDS * rate + EXTRA) * SCENE_RATE)
    block = 60 * SCENE_RATE
    rng = np.random.default_rng(8)
    with sf.SoundFile(wav, "w", SCENE_RATE, 1, "PCM_16") as out:
        for start in range(0, total, block):
            idx = np.arange(start, min(start + block, total))
            pos = (idx / SCENE_RATE - OFFSET) / rate * SCENE_RATE
            lo = int(np.floor(max(pos[0], 0))) - 64
            hi = int(np.ceil(max(pos[-1], 0))) + 64
            seg = np.zeros(hi - lo, np.float32)
            a, b = max(lo, 0), min(hi, scene.size)
            if b > a:
                seg[a - lo:b - lo] = scene[a:b]
            fine = signal.resample_poly(seg, 4, 1)
            x = np.interp((pos - lo) * 4, np.arange(fine.size), fine, left=0, right=0)
            x += rng.standard_normal(x.size) * 0.0015
            out.write((x * 0.8).astype(np.float32))


def make_inputs(work: Path):
    video, mic = work / "Class 2 hours.MOV", work / "Microphone 2 hours.wav"
    if video.exists() and mic.exists():
        return video, mic
    log("generating speech")
    scene = build_scene(work / "scene.npy")
    log("camera sound")
    write_camera(scene, work / "camera.wav")
    log("microphone sound")
    write_microphone(scene, work / "mic16k.wav")
    run("-i", work / "mic16k.wav", "-ar", 44100, "-ac", 2, "-c:a", "pcm_s16le", mic)
    log(f"one minute of {SIZE} picture at {VIDEO_MBPS:g} Mbit/s, repeated for the whole class")
    rate = f"{VIDEO_MBPS:g}M"
    run("-f", "lavfi", "-i", f"testsrc2=s={SIZE}:r=30:d=60", "-c:v", "libx264", "-preset",
        "ultrafast", "-b:v", rate, "-minrate", rate, "-maxrate", rate, "-bufsize", rate,
        "-x264-params", "nal-hrd=cbr", "-g", "60", "-pix_fmt", "yuv420p", work / "minute.mp4")
    # Phone-style: QuickTime file, portrait rotation flag, AAC sound.
    run("-stream_loop", "-1", "-display_rotation", "90", "-i", work / "minute.mp4",
        "-i", work / "camera.wav", "-map", "0:v", "-map", "1:a", "-t", SECONDS,
        "-c:v", "copy", "-c:a", "aac", "-b:a", "128k", video)
    for f in ("camera.wav", "mic16k.wav", "minute.mp4"):
        (work / f).unlink()
    return video, mic


class MemoryWatch(threading.Thread):
    """Samples the resident memory of a process and all its children."""

    def __init__(self, pid: int):
        super().__init__(daemon=True)
        self.root = psutil.Process(pid)
        self.python_peak = self.total_peak = 0
        self.running = True

    def run(self):
        while self.running:
            try:
                procs = [self.root] + self.root.children(recursive=True)
                sizes = [p.memory_info().rss for p in procs if p.is_running()]
                self.python_peak = max(self.python_peak, sizes[0])
                self.total_peak = max(self.total_peak, sum(sizes))
            except psutil.Error:
                pass
            time.sleep(0.25)


def main() -> int:
    work = Path(sys.argv[1] if len(sys.argv) > 1 else tempfile.mkdtemp(prefix="acoustix_2h_"))
    work.mkdir(parents=True, exist_ok=True)
    video, mic = make_inputs(work)
    log(f"inputs: video {video.stat().st_size / 1e9:.2f} GB, microphone "
        f"{mic.stat().st_size / 1e9:.2f} GB")
    out_dir = work / "out"
    out_dir.mkdir(exist_ok=True)
    for old in out_dir.glob("*"):
        old.unlink()

    log("running acoustix-class-video")
    started = time.time()
    process = subprocess.Popen([sys.executable, "-m", "acoustix_tuner.cli_class_video",
                                str(video), str(mic), "-o", str(out_dir), "--json", "-v"],
                               stdout=subprocess.PIPE, stderr=open(work / "app.log", "w"))
    watch = MemoryWatch(process.pid)
    watch.start()
    stdout, _ = process.communicate()
    watch.running = False
    elapsed = time.time() - started
    if process.returncode != 0:
        log(f"FAILED with code {process.returncode}; see {work / 'app.log'}")
        return 1
    result = json.loads(stdout)

    log("measuring the result against the ground truth")
    scene = np.load(work / "scene.npy", mmap_mode="r")
    points = (0.01, 0.25, 0.5, 0.75, 0.99)
    errors = sync_errors(Path(result["output"]), np.asarray(scene[:SECONDS * SCENE_RATE]),
                         at=points, window=10.0)
    probe = json.loads(subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "stream=codec_type,codec_name,duration,"
         "nb_frames,channels,sample_rate:stream_side_data=rotation", "-of", "json", result["output"]],
        capture_output=True, check=True).stdout)

    report = {
        "recording_hours": HOURS,
        "true_offset_s": OFFSET, "true_drift_ppm": PPM,
        "found_offset_s": round(result["offset_s"], 5),
        "found_drift_ppm": round(result["drift_ppm"], 3),
        "sync_error_ms": {f"{p:.0%}": round(e * 1000, 2) for p, e in zip(points, errors)},
        "processing_seconds": round(elapsed, 1),
        "stage_seconds": result["stage_seconds"],
        "peak_memory_python_MB": round(watch.python_peak / 1e6),
        "peak_memory_with_ffmpeg_MB": round(watch.total_peak / 1e6),
        "input_video_GB": round(video.stat().st_size / 1e9, 2),
        "output_GB": round(os.path.getsize(result["output"]) / 1e9, 3),
        "output_streams": probe["streams"],
        "enhancement": result["enhancement"],
        "verified_worst_sync_error_ms": round(result["verified_worst_sync_error_ms"], 2),
    }
    print(json.dumps(report, indent=2))
    (work / "report.json").write_text(json.dumps(report, indent=2))
    ok = max(map(abs, errors)) < 0.050 and len(probe["streams"]) == 2
    log("PASSED" if ok else "FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
