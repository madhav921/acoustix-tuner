"""Reads stream layout, timing and codecs with FFprobe."""

from __future__ import annotations

import json
import logging
import subprocess
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from ..errors import ProcessingError
from .tools import NO_WINDOW, ffprobe

log = logging.getLogger(__name__)


class ProbeError(ProcessingError):
    """The file could not be read as audio or video."""


@dataclass
class VideoStream:
    index: int
    codec: str
    width: int
    height: int
    frame_rate: float
    time_base: str
    start_time: float                 # container clock, seconds
    duration: Optional[float]
    rotation: int = 0
    frame_count: Optional[int] = None


@dataclass
class AudioStream:
    index: int
    codec: str
    sample_rate: int
    channels: int
    time_base: str
    start_time: float
    duration: Optional[float]


@dataclass
class MediaInfo:
    path: str
    format_name: str
    start_time: float                 # container clock, seconds
    duration: Optional[float]
    size: int
    video: Optional[VideoStream]
    audio: List[AudioStream] = field(default_factory=list)

    @property
    def video_start(self) -> float:
        """Start of the picture on the file's own timeline, which begins at 0."""
        return max(0.0, self.video.start_time - self.start_time) if self.video else 0.0

    @property
    def video_end(self) -> float:
        """End of the picture on the file's own timeline."""
        if self.video and self.video.duration:
            return self.video_start + self.video.duration
        return self.duration or 0.0


def _number(value: Any) -> Optional[float]:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None                   # FFprobe writes "N/A" or omits the field


def _fraction(value: Any) -> float:
    top, _, bottom = str(value or "0").partition("/")
    a, b = _number(top) or 0.0, _number(bottom or 1) or 0.0
    return a / b if b else 0.0


def _duration(stream: Dict[str, Any]) -> Optional[float]:
    value = _number(stream.get("duration"))
    if value:
        return value
    tag = next((v for k, v in stream.get("tags", {}).items()
                if k.upper().startswith("DURATION")), None)      # Matroska
    if tag and tag.count(":") == 2:
        h, m, s = tag.split(":")
        try:
            return int(h) * 3600 + int(m) * 60 + float(s) or None
        except ValueError:
            return None
    return None


def _run(path: str, *args: str) -> str:
    command = [ffprobe(), "-v", "error", *args, path]
    result = subprocess.run(command, capture_output=True, stdin=subprocess.DEVNULL,
                            creationflags=NO_WINDOW)
    if result.returncode != 0:
        raise ProbeError(result.stderr.decode("utf-8", "replace").strip() or "unreadable file")
    return result.stdout.decode("utf-8", "replace")


def parse(path: str, data: Dict[str, Any]) -> MediaInfo:
    """Turn FFprobe's JSON into a :class:`MediaInfo`, tolerating missing fields."""
    container = data.get("format", {})
    start = _number(container.get("start_time")) or 0.0
    video, audio = None, []
    for s in data.get("streams", []):
        begin = _number(s.get("start_time"))
        begin = start if begin is None else begin
        kind = s.get("codec_type")
        # Cover art is stored as a one-picture video stream.
        if kind == "video" and not s.get("disposition", {}).get("attached_pic") and video is None:
            rotation = next((int(d["rotation"]) for d in s.get("side_data_list", [])
                             if "rotation" in d), 0)
            frames = s.get("nb_frames", "")
            video = VideoStream(
                index=s["index"], codec=s.get("codec_name", "unknown"),
                width=s.get("width", 0), height=s.get("height", 0),
                frame_rate=_fraction(s.get("avg_frame_rate")) or _fraction(s.get("r_frame_rate")),
                time_base=s.get("time_base", ""), start_time=begin, duration=_duration(s),
                rotation=rotation, frame_count=int(frames) if str(frames).isdigit() else None)
        elif kind == "audio" and s.get("codec_name"):
            audio.append(AudioStream(
                index=s["index"], codec=s["codec_name"],
                sample_rate=int(_number(s.get("sample_rate")) or 0),
                channels=int(s.get("channels", 0)), time_base=s.get("time_base", ""),
                start_time=begin, duration=_duration(s)))
    return MediaInfo(path=path, format_name=container.get("format_name", ""), start_time=start,
                     duration=_number(container.get("duration")),
                     size=int(_number(container.get("size")) or 0), video=video, audio=audio)


def probe(path: str) -> MediaInfo:
    """Inspect a media file. Raises :class:`ProbeError` if it is not readable."""
    text = _run(path, "-print_format", "json", "-show_format", "-show_streams")
    info = parse(path, json.loads(text or "{}"))
    if info.video and not info.video.duration and not info.duration:
        # Browser recordings often carry no length at all: read the packet times.
        info.video.duration = _scan_duration(path, info.video)
    elif info.video and "matroska" in info.format_name and info.video.start_time > 0.02:
        # Matroska may state the end time instead of the length: look at the last packets.
        near_end = max(0.0, (info.duration or 0.0) - 30.0)
        info.video.duration = (_scan_duration(path, info.video, near_end)
                               or _scan_duration(path, info.video))
    log.info("probed %s: %s", path, info)
    return info


def _scan_duration(path: str, video: VideoStream,
                   from_time: Optional[float] = None) -> Optional[float]:
    """Length of the picture according to its packets (no decoding)."""
    interval = ["-read_intervals", f"{from_time:.3f}%"] if from_time else []
    text = _run(path, *interval, "-select_streams", str(video.index),
                "-show_entries", "packet=pts_time", "-of", "csv=p=0")
    times = [t for t in (_number(line.strip().strip(",")) for line in text.splitlines())
             if t is not None]
    if not times:
        return None
    frame = 1.0 / video.frame_rate if video.frame_rate else 0.0
    return max(times) - video.start_time + frame
