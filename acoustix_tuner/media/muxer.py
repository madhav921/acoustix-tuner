"""Combines the untouched picture with the finished microphone sound."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, List, Optional

from ..sync.models import Gap
from .audio_io import OUTPUT_RATE
from .probe import MediaInfo
from .runner import Job, run_ffmpeg

# Codecs that MP4 holds and ordinary players open. Anything else must be converted.
MP4_VIDEO_CODECS = {"h264", "hevc", "av1", "vp9", "mpeg4", "mpeg2video"}


def can_copy_video(info: MediaInfo) -> bool:
    return info.video is not None and info.video.codec in MP4_VIDEO_CODECS


@dataclass
class AudioSource:
    """Where the final sound comes from."""

    path: str
    filters: str                     # produces the exact video-timeline audio
    input_options: List[str]
    stream: str = "a:0"


@dataclass
class CameraFill:
    """Use the camera's own sound where there is no microphone sound."""

    stream_index: int
    gaps: List[Gap]
    fade: float = 0.05

    def volume_expression(self) -> str:
        """1 inside the gaps, 0 elsewhere, with short ramps reaching into the gaps."""
        parts = [f"clip(min((t-{g.start:.4f})/{self.fade}+{1 if g.start <= 0 else 0}\\,"
                 f"({g.end:.4f}-t)/{self.fade})\\,0\\,1)" for g in self.gaps]
        return "+".join(parts)


def build_command(video: MediaInfo, audio: AudioSource, output: str, channels: int,
                  output_frames: int, convert_video: bool = False,
                  camera_fill: Optional[CameraFill] = None) -> List[str]:
    """FFmpeg arguments for the final file (pure function, easy to test)."""
    layout = "stereo" if channels == 2 else "mono"
    graph = f"[1:{audio.stream}]{audio.filters}"
    if camera_fill:
        graph += (
            "[mic];"
            f"[0:{camera_fill.stream_index}]"
            f"aresample={OUTPUT_RATE}:async=1:min_hard_comp=0.02:first_pts=0,"
            f"aformat=channel_layouts={layout},"
            f"volume=volume={camera_fill.volume_expression()}:eval=frame[cam];"
            f"[mic][cam]amix=inputs=2:duration=first:normalize=0,"
            f"atrim=end_sample={output_frames}"
        )
    graph += f",aformat=channel_layouts={layout},asetpts=N/SR/TB[sound]"

    args = []
    if "avi" in video.format_name:
        args += ["-fflags", "+genpts"]           # AVI stores no presentation times
    args += ["-i", video.path, *audio.input_options, "-i", audio.path,
             "-filter_complex", graph,
             "-map", f"0:{video.video.index}", "-map", "[sound]",
             "-map_metadata", "0"]
    if convert_video:
        args += ["-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p"]
    else:
        args += ["-c:v", "copy"]
        if video.video.codec == "hevc":
            args += ["-tag:v", "hvc1"]           # the label Windows and Apple players expect
        if video.video.codec == "mpeg4" and "avi" in video.format_name:
            args += ["-bsf:v", "mpeg4_unpack_bframes"]
    # The "fast" AAC coder is twice as quick and, at this bitrate, measures closer to
    # the original than the default one.
    args += ["-c:a", "aac", "-aac_coder", "fast", "-b:a", "192k", "-ar", str(OUTPUT_RATE),
             "-metadata:s:a:0", "handler_name=Microphone",
             "-disposition:a:0", "default",
             "-max_muxing_queue_size", "9999", "-f", "mp4", output]
    return args


def mux(args: List[str], job: Job, duration: float,
        progress: Optional[Callable[[float], None]] = None) -> None:
    run_ffmpeg(args, job, duration, progress)
