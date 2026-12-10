"""Proves that a finished video is what it should be before anyone sees it."""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from typing import Callable, List, Optional, Sequence

import numpy as np

from ..errors import ProcessingError
from ..sync.alignment import match_window
from ..sync.audio_analyzer import TrackAnalysis
from ..sync.models import TimeMap
from .audio_io import ANALYSIS_RATE, extract_camera_reference
from .probe import MediaInfo, ProbeError, probe
from .runner import FFmpegError, Job, run_ffmpeg

log = logging.getLogger(__name__)

MAX_SYNC_ERROR_S = 0.050
# Lags are only searched 0.2 s either way, so chance peaks stay near 4 deviations.
CONFIRM_SCORE = 7.0


class VerificationError(ProcessingError):
    """The output failed a check and must not be given to the user."""


@dataclass
class VerificationReport:
    duration: float
    worst_sync_error_s: float = 0.0
    sync_points: List[str] = field(default_factory=list)


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise VerificationError(message)


def verify_structure(path: str, source: MediaInfo, expected_audio: float,
                     converted: bool = False) -> MediaInfo:
    """Streams, durations and timestamps."""
    _require(os.path.isfile(path) and os.path.getsize(path) > 0, "output file is empty")
    try:
        out = probe(path)
    except ProbeError as error:
        raise VerificationError(f"output cannot be read: {error}") from error
    _require(out.video is not None, "output has no picture")
    _require(len(out.audio) == 1, f"output has {len(out.audio)} audio tracks, expected 1")

    src, dst = source.video, out.video
    if not converted:
        _require(dst.codec == src.codec, f"video codec changed: {src.codec} -> {dst.codec}")
        _require((dst.width, dst.height) == (src.width, src.height), "video size changed")
        _require(dst.rotation == src.rotation,
                 f"rotation changed: {src.rotation} -> {dst.rotation}")
        if src.frame_count and dst.frame_count:
            _require(abs(dst.frame_count - src.frame_count) <= 2,
                     f"frames lost: {src.frame_count} -> {dst.frame_count}")

    length = source.video_end - source.video_start
    if dst.duration and length:
        _require(abs(dst.duration - length) < max(0.5, 0.001 * length),
                 f"video length is {dst.duration:.2f}s, expected {length:.2f}s")
    sound = out.audio[0]
    if sound.duration:
        _require(abs(sound.duration - expected_audio) < 0.25,
                 f"sound length is {sound.duration:.2f}s, expected {expected_audio:.2f}s")
    # Sound and picture must keep the relative start that synchronization assumed.
    shift = (dst.start_time - sound.start_time) - source.video_start
    _require(abs(shift) < 0.030, f"picture moved {shift * 1000:+.0f} ms against the sound")
    return out


def verify_picture(path: str, info: MediaInfo, job: Job) -> None:
    """Decode a little video at the beginning, middle and end."""
    length = info.video.duration or info.duration or 0.0
    for fraction in (0.0, 0.5, 0.95):
        try:
            frames = run_ffmpeg(["-ss", f"{length * fraction:.3f}", "-i", path, "-map", "0:v:0",
                                 "-frames:v", "5", "-f", "null", "-"], job)
        except FFmpegError as error:
            raise VerificationError(f"picture cannot be decoded: {error}") from error
        _require(frames > 0, f"no picture at {fraction:.0%} of the video")


def verify_sound(path: str, info: MediaInfo, raw_path: str, camera: np.ndarray,
                 microphone: np.ndarray, time_map: TimeMap, check_times: Sequence[float],
                 window_s: float, job: Job,
                 progress: Optional[Callable[[float], None]] = None) -> VerificationReport:
    """
    Decode the whole soundtrack and measure it against both original recordings.

    It must be the microphone (not the camera) and must line up with the camera's
    sound at every place where the two recordings were matched.
    """
    expected = info.audio[0].duration or info.duration or 0.0
    try:
        final = extract_camera_reference(path, info.audio[0].index, raw_path, job, expected,
                                         progress)
    except FFmpegError as error:
        raise VerificationError(f"sound cannot be decoded: {error}") from error
    _require(len(final) / ANALYSIS_RATE > expected - 0.5, "the end of the sound is missing")

    def track(samples: np.ndarray) -> TrackAnalysis:
        empty = np.zeros((0, 0), dtype=np.float32)
        return TrackAnalysis(samples, ANALYSIS_RATE, empty, empty)

    out, cam, mic = track(final), track(camera), track(microphone)
    report = VerificationReport(duration=expected)
    errors, from_microphone = [], 0
    for t in check_times:
        job.check()
        with_mic = match_window(out, mic, t, window_s, time_map, 0.2)
        with_cam = match_window(cam, out, t, window_s, TimeMap(), 0.2)
        if with_mic and with_mic.score > CONFIRM_SCORE:
            drift = with_mic.audio_time - time_map.to_audio(with_mic.video_time)
            similar_to_camera = match_window(out, cam, t, window_s, TimeMap(), 0.2)
            if abs(drift) < 0.010 and (similar_to_camera is None
                                       or with_mic.score > similar_to_camera.score):
                from_microphone += 1
        if with_cam and with_cam.score > CONFIRM_SCORE:
            errors.append(with_cam.offset)
            report.sync_points.append(f"{t:.1f}s: {with_cam.offset * 1000:+.1f} ms")
    log.info("verification: %d/%d points are microphone sound; sync %s",
             from_microphone, len(check_times), ", ".join(report.sync_points))

    _require(from_microphone >= max(1, 0.6 * len(check_times)),
             f"soundtrack matches the microphone at only {from_microphone} of "
             f"{len(check_times)} points")
    _require(len(errors) >= max(1, 0.5 * len(check_times)),
             f"sync could be confirmed at only {len(errors)} of {len(check_times)} points")
    report.worst_sync_error_s = float(np.max(np.abs(errors)))
    _require(report.worst_sync_error_s <= MAX_SYNC_ERROR_S,
             f"sound is {report.worst_sync_error_s * 1000:.0f} ms out of sync")
    return report
