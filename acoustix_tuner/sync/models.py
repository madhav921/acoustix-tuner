"""Structured inputs and results for the synchronization engine."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import List, Optional


class SyncStatus(Enum):
    """Outcome of a synchronization attempt. Only ``OK`` may be used for output."""

    OK = "ok"
    NO_REFERENCE = "no_reference"    # camera sound is missing or silent
    NO_MICROPHONE = "no_microphone"  # microphone recording is silent
    NO_MATCH = "no_match"            # recordings do not appear to belong together
    DISCONTINUITY = "discontinuity"  # one recording was paused or lost a section


class Confidence(Enum):
    HIGH = "high"
    MODERATE = "moderate"
    LOW = "low"


@dataclass(frozen=True)
class TimeMap:
    """
    Maps the video timeline to the microphone timeline::

        audio_time = offset + rate * video_time

    ``offset`` is positive when the microphone was started before the video.
    ``rate`` differs from 1 by the mismatch between the two devices' clocks.
    """

    offset: float = 0.0
    rate: float = 1.0

    def to_audio(self, video_time: float) -> float:
        return self.offset + self.rate * video_time

    def to_video(self, audio_time: float) -> float:
        return (audio_time - self.offset) / self.rate

    @property
    def drift_ppm(self) -> float:
        return (self.rate - 1.0) * 1e6


@dataclass
class MatchWindow:
    """One place where the same sound was found in both recordings."""

    video_time: float
    audio_time: float
    score: float             # peak height in standard deviations above chance
    residual: float = 0.0    # seconds away from the fitted timeline
    used: bool = False       # supports the fitted timeline

    @property
    def offset(self) -> float:
        return self.audio_time - self.video_time


@dataclass(frozen=True)
class Gap:
    """A stretch of the video timeline, in seconds."""

    start: float
    end: float

    @property
    def duration(self) -> float:
        return self.end - self.start


@dataclass
class SyncConfig:
    """Tunable thresholds. The defaults are validated by the test-suite."""

    # Coarse search (band-energy fingerprints, 10 ms resolution)
    coarse_window_s: float = 60.0
    coarse_windows: int = 12
    coarse_min_score: float = 7.0

    # Fine search (phase correlation, sub-millisecond resolution)
    fine_window_s: float = 12.0
    retry_window_s: float = 30.0
    fine_spacing_s: float = 30.0
    fine_min_windows: int = 12
    fine_max_windows: int = 240
    fine_min_score: float = 9.0
    search_margin_s: float = 1.0
    wide_margin_s: float = 120.0       # used only where the expected match is missing
    wide_min_score: float = 11.0

    # Timeline fit
    max_drift_ppm: float = 1000.0
    # People walk around: 5 m more between speaker and camera is 15 ms.
    inlier_tolerance_s: float = 0.025
    discontinuity_s: float = 0.040
    min_step_s: float = 0.030
    max_end_uncertainty_s: float = 0.020
    min_matches: int = 4
    min_correction_s: float = 0.005

    # Signal checks
    silence_dbfs: float = -70.0


@dataclass
class SyncResult:
    """Everything the engine learned about how two recordings line up."""

    status: SyncStatus
    confidence: Confidence = Confidence.LOW
    confidence_score: float = 0.0              # 0..1
    time_map: Optional[TimeMap] = None
    drift_detected: bool = False               # time_map.rate corrects real drift
    drift_uncertainty_ppm: float = 0.0
    residual_rms_s: float = 0.0
    end_uncertainty_s: float = 0.0             # worst-case 1-sigma at either end
    windows: List[MatchWindow] = field(default_factory=list)
    windows_tried: int = 0
    overlap_s: float = 0.0
    uncovered: List[Gap] = field(default_factory=list)   # video without microphone
    microphone_silences: List[Gap] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    used_retry: bool = False

    @property
    def ok(self) -> bool:
        return self.status is SyncStatus.OK

    @property
    def offset(self) -> float:
        return self.time_map.offset if self.time_map else 0.0

    @property
    def drift_ppm(self) -> float:
        return self.time_map.drift_ppm if self.time_map else 0.0

    @property
    def drift_ms_per_hour(self) -> float:
        return self.drift_ppm * 3.6

    @property
    def matches(self) -> List[MatchWindow]:
        """The windows that support the fitted timeline."""
        return [w for w in self.windows if w.used]

    def describe(self) -> str:
        """Multi-line technical summary for the log file."""
        lines = [
            f"status={self.status.value} confidence={self.confidence.value} "
            f"({self.confidence_score:.2f}) retry={self.used_retry}",
            f"windows tried={self.windows_tried} matched={len(self.windows)} "
            f"used={len(self.matches)}",
        ]
        if self.time_map:
            lines.append(
                f"offset={self.offset:+.4f}s drift={self.drift_ppm:+.2f}ppm "
                f"({self.drift_ms_per_hour:+.1f} ms/hour, "
                f"+/-{self.drift_uncertainty_ppm:.2f}ppm) corrected={self.drift_detected}"
            )
            lines.append(
                f"residual={self.residual_rms_s * 1000:.2f}ms rms, "
                f"end uncertainty={self.end_uncertainty_s * 1000:.2f}ms, "
                f"overlap={self.overlap_s:.2f}s"
            )
        for gap in self.uncovered:
            lines.append(f"no microphone sound for video {gap.start:.2f}s-{gap.end:.2f}s")
        for gap in self.microphone_silences:
            lines.append(f"microphone silent for video {gap.start:.1f}s-{gap.end:.1f}s")
        lines.extend(f"warning: {w}" for w in self.warnings)
        for w in self.windows:
            lines.append(
                f"  match video={w.video_time:9.2f}s audio={w.audio_time:9.4f}s "
                f"score={w.score:6.1f} residual={w.residual * 1000:+8.2f}ms "
                f"{'used' if w.used else 'rejected'}"
            )
        return "\n".join(lines)
