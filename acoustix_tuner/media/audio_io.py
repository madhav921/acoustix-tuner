"""Decodes audio for analysis and builds the filters that retime the microphone."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Callable, List, Optional, Tuple

import numpy as np

from ..sync.models import TimeMap
from .runner import Job, run_ffmpeg

ANALYSIS_RATE = 8000
OUTPUT_RATE = 48000

Progress = Optional[Callable[[float], None]]


def extract_camera_reference(video: str, stream_index: int, raw_path: str, job: Job,
                             duration: float, progress: Progress = None) -> np.ndarray:
    """
    Camera sound as mono 8 kHz samples whose sample 0 is time 0 of the file.

    Unlike the microphone, the camera's timestamps matter: they tie its sound to its
    picture. Gaps in them are filled so that position in the array equals time.
    """
    run_ffmpeg(["-i", video, "-map", f"0:{stream_index}", "-vn",
                "-af", "aresample=async=1:min_hard_comp=0.02:first_pts=0",
                "-ac", "1", "-ar", str(ANALYSIS_RATE), "-f", "s16le", raw_path],
               job, duration, progress)
    return _open_raw(raw_path, 1)[:, 0]


def extract_microphone(audio: str, stream_index: int, channels: int, raw_path: str, job: Job,
                       duration: float, progress: Progress = None) -> np.ndarray:
    """Microphone recording as 8 kHz samples shaped (frames, 1 or 2)."""
    channels = min(2, max(1, channels))
    run_ffmpeg(["-i", audio, "-map", f"0:{stream_index}", "-vn",
                "-af", "asetpts=N/SR/TB",
                "-ac", str(channels), "-ar", str(ANALYSIS_RATE), "-f", "s16le", raw_path],
               job, duration, progress)
    return _open_raw(raw_path, channels)


def _open_raw(path: str, channels: int) -> np.ndarray:
    """Map a raw file instead of reading it into memory."""
    frames = os.path.getsize(path) // (2 * channels)
    if frames == 0:
        return np.zeros((0, channels), dtype=np.int16)
    return np.memmap(path, dtype=np.int16, mode="r", shape=(frames, channels))


@dataclass(frozen=True)
class ChannelPlan:
    """Which microphone channels carry sound, and what the output should contain."""

    channels: int                   # of the output: 1 or 2
    source: Optional[int] = None    # use only this input channel
    analysis: int = 0               # channel used for synchronization

    def filters(self) -> List[str]:
        if self.source is not None:
            return [f"pan=mono|c0=c{self.source}"]
        return ["aformat=channel_layouts=" + ("stereo" if self.channels == 2 else "mono")]


def plan_channels(samples: np.ndarray) -> ChannelPlan:
    """
    Wireless receivers often fill only one side of a stereo file, or both sides with
    the same sound. Either should come out of both loudspeakers, as mono.
    """
    if samples.shape[1] == 1:
        return ChannelPlan(1)
    power, difference, count = np.zeros(2), 0.0, 0
    step = 1 << 20
    for i in range(0, len(samples), step):
        block = samples[i:i + step].astype(np.float64)
        power += np.sum(block ** 2, axis=0)
        difference += float(np.sum((block[:, 0] - block[:, 1]) ** 2))
        count += len(block)
    louder = int(np.argmax(power))
    if power[1 - louder] < 1e-3 * power[louder]:            # other side 30 dB down
        return ChannelPlan(1, source=louder, analysis=louder)
    if difference < 1e-4 * power.sum():
        return ChannelPlan(1, source=0)
    return ChannelPlan(2, analysis=louder)


def speed_ratio(rate: float, sample_rate: int) -> Optional[Tuple[int, int]]:
    """
    Two whole-number sample rates whose ratio is ``rate``, or None when no change is
    needed. FFmpeg can only relabel audio with whole-number rates; at 48 kHz one step
    is 21 ppm (150 ms over two hours), so a suitable base rate is searched for.
    """
    error = rate - 1.0
    if abs(error) < 2e-7:                                   # 1.4 ms in two hours
        return None
    highest = 768000
    k = 1
    while (base := round(k / abs(error))) <= highest:
        if base >= sample_rate:
            return base, base + (k if error > 0 else -k)
        k += 1
    return (highest, round(highest * rate)) if round(highest * rate) != highest else None


def timeline_filters(time_map: TimeMap, sample_rate: int, plan: ChannelPlan,
                     output_frames: int) -> str:
    """
    FFmpeg filters that turn the microphone recording into exactly ``output_frames``
    frames of 48 kHz audio lying on the video timeline.

    Clock drift is undone by true resampling: for the tens of ppm between real devices
    the pitch changes by far less than anyone can hear, and unlike time-stretching it
    adds no artefacts.
    """
    steps = plan.filters() + ["asetpts=N/SR/TB"]
    if time_map.offset > 0:                 # microphone started first: skip its head
        steps += [f"atrim=start_sample={round(time_map.offset * sample_rate)}",
                  "asetpts=N/SR/TB"]
    ratio = speed_ratio(time_map.rate, sample_rate)
    if ratio:
        steps += [f"aresample={ratio[0]}:filter_size=64", f"asetrate={ratio[1]}"]
    steps.append(f"aresample={OUTPUT_RATE}:filter_size=64")
    if time_map.offset < 0:                 # microphone started later: leave room
        delay = round(time_map.to_video(0.0) * OUTPUT_RATE)
        if delay:
            steps.append(f"adelay=delays={delay}S:all=1")
    steps += [f"apad=whole_len={output_frames}", f"atrim=end_sample={output_frames}"]
    return ",".join(steps)
