"""
Class Video Maker
=================
One call that turns a class video and a separate microphone recording into a single
finished MP4: synchronized, optionally enhanced, verified.

    >>> from acoustix_tuner import ClassVideoMaker
    >>> result = ClassVideoMaker().create("Class.mp4", "Microphone.wav")
    >>> result.output_path
    'Class_Final.mp4'

Nothing is ever written over an existing file, and the result only appears under its
final name after it has passed verification.
"""

from __future__ import annotations

import gc
import logging
import os
import shutil
import tempfile
import threading
import time
import traceback
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

from .errors import FFmpegNotFound, ProcessingCancelled, ProcessingError, Remedy, UserError
from .media import audio_io, muxer, validator
from .media.probe import MediaInfo, ProbeError, probe
from .media.runner import FFmpegError, FFmpegProcess, Job
from .media.tools import ffmpeg, ffprobe
from .processor import AudioProcessor, EnhancementSettings
from .sync import Gap, SyncEngine, SyncResult, SyncStatus
from .sync import audio_analyzer as analyzer

log = logging.getLogger(__name__)

VIDEO_EXTENSIONS = (".mp4", ".mov", ".mkv", ".avi", ".webm", ".m4v")
AUDIO_EXTENSIONS = (".wav", ".mp3", ".m4a", ".aac", ".flac", ".ogg", ".opus", ".wma")

NOT_SYNCED = ("Could not reliably synchronize the recordings. Please check that the correct "
              "video and microphone recording are selected.")

# Differences this small at either end are covered by silence, and reported.
EDGE_TOLERANCE_S = 0.5
PART_SUFFIX = ".acoustix-part"
TEMP_PREFIX = "acoustix_job_"
STALE_AFTER_S = 24 * 3600

ProgressCallback = Callable[[float, str], None]


@dataclass
class ClassVideoOptions:
    """Safe defaults; the main screen never asks about any of these."""

    enhance: bool = True
    enhancement: Optional[EnhancementSettings] = None   # None = choose from the recording
    fill_from_camera: bool = False      # agree to camera sound where the mic has none
    convert_video: bool = False         # agree to re-encode a picture MP4 cannot hold
    output_dir: Optional[str] = None    # None = next to the video


@dataclass
class ClassVideoResult:
    output_path: str
    sync: SyncResult
    verification: validator.VerificationReport
    enhancement: str                    # "none", "gentle", "standard" or "custom"
    duration: float
    notes: List[str] = field(default_factory=list)      # plain language, for the user
    stage_seconds: Dict[str, float] = field(default_factory=dict)


# --------------------------------------------------------------------- file names

def suggest_output_path(video_path: str, output_dir: Optional[str] = None) -> str:
    """``Class.mp4`` -> ``Class_Final.mp4``, then ``Class_Final_2.mp4`` and so on."""
    video = Path(video_path)
    folder = Path(output_dir) if output_dir else video.parent
    candidate = folder / f"{video.stem}_Final.mp4"
    number = 2
    while os.path.lexists(candidate):
        candidate = folder / f"{video.stem}_Final_{number}.mp4"
        number += 1
    return str(candidate)


def _writable(folder: Path) -> bool:
    try:
        handle, name = tempfile.mkstemp(suffix=PART_SUFFIX, dir=folder)
        os.close(handle)
        os.unlink(name)
        return True
    except OSError:
        return False


def _remove(path: str) -> None:
    for attempt in range(10):
        try:
            os.unlink(path)
            return
        except FileNotFoundError:
            return
        except OSError as error:        # Windows: FFmpeg or antivirus may still hold it
            if attempt == 9:
                log.warning("could not delete %s: %s", path, error)
            time.sleep(0.2)


def _remove_tree(folder: str) -> None:
    """Delete a working folder, waiting briefly for Windows to release its files."""
    for attempt in range(20):
        gc.collect()
        shutil.rmtree(folder, ignore_errors=True)
        if not os.path.exists(folder):
            return
        time.sleep(0.25)
    log.warning("could not delete %s; it will be removed on a later run", folder)


def _clean_stale(folder: Path) -> None:
    """Delete leftovers of jobs that crashed more than a day ago."""
    limit = time.time() - STALE_AFTER_S
    try:
        for part in folder.glob("*" + PART_SUFFIX):
            if part.stat().st_mtime < limit:
                part.unlink()
        for old in Path(tempfile.gettempdir()).glob(TEMP_PREFIX + "*"):
            if old.is_dir() and old.stat().st_mtime < limit:
                shutil.rmtree(old, ignore_errors=True)
    except OSError as error:
        log.info("stale file cleanup skipped: %s", error)


def describe_time(seconds: float) -> str:
    seconds = int(round(seconds))
    if seconds < 60:
        return f"{seconds} second{'' if seconds == 1 else 's'}"
    minutes, rest = divmod(seconds, 60)
    if minutes < 60:
        text = f"{minutes} minute{'' if minutes == 1 else 's'}"
        return text if minutes >= 5 or not rest else f"{text} {rest} seconds"
    hours, minutes = divmod(minutes, 60)
    text = f"{hours} hour{'' if hours == 1 else 's'}"
    return f"{text} {minutes} minutes" if minutes else text


# ----------------------------------------------------------------------- progress

class _Progress:
    """Combines measured progress of weighted stages into one rising percentage."""

    def __init__(self, callback: Optional[ProgressCallback], weights: Dict[str, float]):
        self._callback = callback
        self._weights = weights
        self._done: Dict[str, float] = {name: 0.0 for name in weights}
        self._lock = threading.Lock()
        self._highest = 0.0

    def stage(self, name: str, message: str) -> Callable[[float], None]:
        def update(fraction: float) -> None:
            with self._lock:
                self._done[name] = max(self._done[name], min(1.0, fraction))
                total = sum(self._weights[n] * f for n, f in self._done.items())
                self._highest = max(self._highest, 100 * total / sum(self._weights.values()))
                value = self._highest
            if self._callback:
                self._callback(value, message)
        update(0.0)
        return update


# ----------------------------------------------------------------------- pipeline

class ClassVideoMaker:
    """Runs the whole job. One instance handles one job at a time."""

    def __init__(self, options: Optional[ClassVideoOptions] = None,
                 engine: Optional[SyncEngine] = None):
        self.options = options or ClassVideoOptions()
        self.engine = engine or SyncEngine()
        self._job = Job()

    def cancel(self) -> None:
        """Stop as soon as possible. Safe to call from another thread."""
        self._job.cancel()

    def create(self, video_path: str, audio_path: str,
               progress_callback: Optional[ProgressCallback] = None) -> ClassVideoResult:
        """
        Make the finished video.

        Raises:
            UserError: a problem with a plain-language message. When ``remedy`` is set
                the same job succeeds once the matching option is switched on.
            ProcessingCancelled: :meth:`cancel` was called.
        """
        started = time.time()
        try:
            return self._create(video_path, audio_path, progress_callback)
        except (UserError, ProcessingCancelled) as error:
            log.warning("stopped after %.1fs: %s %s", time.time() - started, error,
                        getattr(error, "details", ""))
            raise
        except FFmpegNotFound as error:
            log.error("%s", error)
            raise UserError("A part of this program is missing (FFmpeg). "
                            "Please install the program again.", str(error)) from error
        except PermissionError as error:
            log.exception("permission problem")
            raise UserError("The computer did not allow access to one of the files. Please "
                            "close other programs that use them and try again.",
                            str(error)) from error
        except validator.VerificationError as error:
            log.exception("verification failed")
            raise UserError("The finished video did not pass the final check, so it was not "
                            "saved. Please try again.", str(error)) from error
        except (ProcessingError, OSError, MemoryError, ValueError) as error:
            log.exception("job failed")
            if _is_too_large(error):
                raise UserError("The finished video is too big for this drive (it is formatted "
                                "for small files only). Please copy the recordings to the "
                                "computer's own disk and try again.", str(error)) from error
            if _is_disk_full(error):
                raise UserError("There is not enough free space on the computer. Please delete "
                                "some files you no longer need and try again.",
                                str(error)) from error
            raise UserError("Something went wrong while making the video. Your original "
                            "recordings are safe. Please try again.", str(error)) from error

    # ------------------------------------------------------------------ steps

    def _create(self, video_path: str, audio_path: str,
                callback: Optional[ProgressCallback]) -> ClassVideoResult:
        job, options = self._job, self.options
        timings: Dict[str, float] = {}
        clock = [time.time()]

        def lap(name: str) -> None:
            now = time.time()
            timings[name] = round(now - clock[0], 2)
            clock[0] = now

        log.info("new job: video=%s microphone=%s options=%s", video_path, audio_path, options)
        ffmpeg(), ffprobe()
        # Weights are the measured share of time on a 2-hour class.
        progress = _Progress(callback, {
            "prepare": 1, "extract": 18, "sync": 12,
            "enhance": 45 if options.enhance else 0.001, "mux": 16, "verify": 8})
        progress.stage("prepare", "Preparing your recordings...")

        video, mic = self._inspect(os.path.abspath(video_path), os.path.abspath(audio_path))
        folder, moved = self._output_folder(Path(video.path))
        _clean_stale(folder)
        if not muxer.can_copy_video(video) and not options.convert_video:
            raise UserError(
                "This type of video has to be converted before it can be saved as MP4. "
                "That takes much longer, and the picture quality stays almost the same.",
                f"video codec {video.video.codec} cannot be copied into MP4",
                Remedy.CONVERT_VIDEO)
        self._check_space(folder, video, mic)
        lap("prepare")

        temp = tempfile.mkdtemp(prefix=TEMP_PREFIX)
        part = str(folder / f"{Path(video.path).stem}.{uuid.uuid4().hex[:8]}{PART_SUFFIX}")
        try:
            camera, microphone = self._extract(video, mic, temp, progress)
            plan = audio_io.plan_channels(microphone)
            voice = microphone[:, plan.analysis]
            lap("extract")

            sync, quality = self._synchronize(camera, voice, video, progress)
            notes, fill = self._check_coverage(sync, video)
            if moved:
                notes.append(f"The video was saved in {folder}, because the folder of the "
                             f"original video cannot be written to.")
            lap("sync")

            frames = round(video.video_end * audio_io.OUTPUT_RATE)
            stream = mic.audio[0]
            filters = audio_io.timeline_filters(sync.time_map, stream.sample_rate, plan, frames)
            source = muxer.AudioSource(mic.path, filters, [], str(stream.index))

            name, settings = self._choose_enhancement(quality)
            if settings:
                source = self._enhance(source, settings, quality, plan, frames, temp, progress)
            lap("enhance")

            update = progress.stage("mux", "Creating final video...")
            muxer.mux(muxer.build_command(video, source, part, plan.channels, frames,
                                          not muxer.can_copy_video(video), fill),
                      job, video.video_end, update)
            lap("mux")

            report = self._verify(part, video, sync, camera, voice, temp, frames, progress)
            lap("verify")

            job.check()
            output = self._publish(part, video.path, folder)
        except BaseException as error:
            # The finished inner calls still hold memory-mapped working files through
            # the traceback, and Windows cannot delete a mapped file.
            traceback.clear_frames(error.__traceback__.tb_next)
            raise
        finally:
            camera = microphone = voice = None      # noqa: F841
            _remove(part)
            _remove_tree(temp)

        log.info("finished %s\ntimings %s\nworst sync error %.1f ms", output, timings,
                 report.worst_sync_error_s * 1000)
        if callback:
            callback(100.0, "Your class video is ready!")
        return ClassVideoResult(output, sync, report, name, video.video_end, notes, timings)

    def _inspect(self, video_path: str, audio_path: str) -> Tuple[MediaInfo, MediaInfo]:
        for path, what in ((video_path, "video"), (audio_path, "microphone recording")):
            if not os.path.isfile(path):
                raise UserError(f"The {what} could not be found. Please select it again.", path)
            if os.path.getsize(path) == 0:
                raise UserError(f"The {what} is empty. Please copy it to the computer again.",
                                path)
        if os.path.samefile(video_path, audio_path):
            raise UserError("The same file was selected twice. Please select the video first and "
                            "the microphone recording second.")

        def read(path: str, what: str) -> MediaInfo:
            try:
                return probe(path)
            except ProbeError as error:
                raise UserError(f"The {what} cannot be opened. It may be damaged or not fully "
                                f"copied. Please copy it to the computer again.",
                                str(error)) from error

        video, mic = read(video_path, "video"), read(audio_path, "microphone recording")
        if video.video is None:
            if mic.video is not None:
                raise UserError("It looks like the two files were swapped. Please select the "
                                "video with button 1 and the microphone recording with button 2.")
            raise UserError("The first file is not a video. Please select your class video.")
        if video.video_end <= 0:
            raise UserError("The video cannot be opened. It may be damaged or not fully copied. "
                            "Please copy it to the computer again.", "no duration")
        if not mic.audio:
            raise UserError("The microphone file has no sound in it. Please select the microphone "
                            "recording.")
        if not video.audio:
            raise UserError("This video has no sound of its own, so it cannot be matched with the "
                            "microphone recording. Please keep the sound switched on in the "
                            "camera when recording.", "video has no audio stream")
        return video, mic

    def _output_folder(self, video: Path) -> Tuple[Path, bool]:
        """Next to the video, or the user's Videos folder if that is read-only."""
        wanted = Path(self.options.output_dir) if self.options.output_dir else video.parent
        if _writable(wanted):
            return wanted, False
        for fallback in (Path.home() / "Videos", Path.home()):
            if fallback.is_dir() and _writable(fallback):
                log.warning("%s is not writable; using %s", wanted, fallback)
                return fallback, True
        raise UserError("The finished video cannot be saved in this folder. Please copy the video "
                        "to your computer and try again.", str(wanted))

    def _check_space(self, folder: Path, video: MediaInfo, mic: MediaInfo) -> None:
        seconds = max(video.video_end, mic.duration or 0.0)
        output = video.size + seconds * 24000                       # 192 kbit/s sound
        working = seconds * audio_io.ANALYSIS_RATE * 2 * 4          # analysis copies
        if self.options.enhance:
            channels = min(2, max(1, mic.audio[0].channels))
            working += seconds * audio_io.OUTPUT_RATE * 4 * channels
        temp = Path(tempfile.gettempdir())
        needs = {folder: output * 1.02, temp: working}
        if os.stat(folder).st_dev == os.stat(temp).st_dev:
            needs = {folder: output * 1.02 + working}
        for place, need in needs.items():
            free = shutil.disk_usage(place).free
            log.info("space: need %.2f GB in %s, %.2f GB free", need / 1e9, place, free / 1e9)
            if free < need + 200e6:
                raise UserError(
                    f"There is not enough free space on the computer. About "
                    f"{(need + 200e6 - free) / 1e9:.1f} GB more is needed. Please delete some "
                    f"files you no longer need and try again.", str(place))

    def _extract(self, video: MediaInfo, mic: MediaInfo, temp: str,
                 progress: _Progress) -> Tuple[np.ndarray, np.ndarray]:
        """Decode low-rate copies of both recordings, side by side."""
        update = progress.stage("extract", "Checking microphone and video...")
        done = {"camera": 0.0, "mic": 0.0}

        def part(name: str) -> Callable[[float], None]:
            def report(fraction: float) -> None:
                done[name] = fraction
                update((done["camera"] + done["mic"]) / 2)
            return report

        def camera_sound() -> np.ndarray:
            best = None
            for i, stream in enumerate(video.audio):        # almost always exactly one
                samples = audio_io.extract_camera_reference(
                    video.path, stream.index, os.path.join(temp, f"camera{i}.raw"), self._job,
                    video.video_end, part("camera"))
                self._camera_stream = stream.index
                if len(samples) and np.abs(samples[::97]).max() > 10:
                    return samples
                best = samples if best is None else best
            return best

        def microphone_sound() -> np.ndarray:
            stream = mic.audio[0]
            return audio_io.extract_microphone(
                mic.path, stream.index, stream.channels, os.path.join(temp, "microphone.raw"),
                self._job, mic.duration or 0.0, part("mic"))

        with ThreadPoolExecutor(max_workers=2) as pool:
            jobs = (pool.submit(camera_sound), pool.submit(microphone_sound))
            results = []
            for future, what in zip(jobs, ("video", "microphone recording")):
                try:
                    results.append(future.result())
                except FFmpegError as error:
                    raise UserError(f"The sound in the {what} cannot be read. The file may be "
                                    f"damaged. Please copy it to the computer again.",
                                    str(error)) from error
        return results[0], results[1]

    def _synchronize(self, camera: np.ndarray, voice: np.ndarray, video: MediaInfo,
                     progress: _Progress) -> Tuple[SyncResult, analyzer.VoiceQuality]:
        update = progress.stage("sync", "Finding matching audio...")
        rate = audio_io.ANALYSIS_RATE
        cam_track = analyzer.analyze(camera, rate)
        update(0.15)
        self._job.check()
        mic_track = analyzer.analyze(voice, rate)
        update(0.30)

        def fine(fraction: float) -> None:
            message = ("Finding matching audio..." if fraction < 0.35
                       else "Synchronizing recordings...")
            progress.stage("sync", message)(0.30 + 0.70 * fraction)

        sync = self.engine.synchronize_tracks(cam_track, mic_track, video.video_start,
                                              video.video_end, fine, self._job.check)
        log.info("synchronization result\n%s", sync.describe())
        if sync.ok:
            quality = analyzer.voice_quality(mic_track)
            log.info("microphone quality: %s, speech is %.1f dB above noise", quality,
                     quality.snr_db)
            return sync, quality

        messages = {
            SyncStatus.NO_REFERENCE:
                "The video has no usable sound of its own, so it cannot be matched with the "
                "microphone recording. Please keep the sound switched on in the camera when "
                "recording.",
            SyncStatus.NO_MICROPHONE:
                "The microphone recording is silent. Please check that the correct file is "
                "selected and that the microphone was switched on.",
            SyncStatus.DISCONTINUITY:
                "One of the recordings seems to have been paused or interrupted, so they cannot "
                "be joined correctly. Please use recordings that were made without pausing.",
        }
        raise UserError(messages.get(sync.status, NOT_SYNCED), sync.describe())

    def _check_coverage(self, sync: SyncResult, video: MediaInfo
                        ) -> Tuple[List[str], Optional[muxer.CameraFill]]:
        """Decide what to do about stretches of video without microphone sound."""
        notes, missing = [], []
        for gap in sync.uncovered:
            (missing if gap.duration > EDGE_TOLERANCE_S else notes).append(gap)
        for gap in notes:
            message = f"{gap.duration * 1000:.0f} ms of silence added at {gap.start:.2f}s"
            sync.warnings.append(message)
            log.warning(message)
        notes = []

        for gap in sync.microphone_silences:
            notes.append(f"The microphone recorded nothing from {_clock(gap.start)} to "
                         f"{_clock(gap.end)}. Please check its battery next time.")
        if not missing:
            return notes, None

        parts = []
        for gap in missing:
            if gap.start <= video.video_start + 0.001:
                parts.append(f"the first {describe_time(gap.duration)}")
            else:
                parts.append(f"the last {describe_time(gap.duration)}")
        where = " and ".join(parts)
        if not self.options.fill_from_camera:
            raise UserError(
                f"There is no microphone sound for {where} of the video. "
                f"The camera's own sound can be used there instead.",
                f"uncovered: {sync.uncovered}", Remedy.FILL_FROM_CAMERA)
        notes.append(f"The camera's own sound is used for {where} of the video.")
        # Include anything before the first picture, so the sound starts at time zero.
        gaps = [Gap(0.0 if g.start <= video.video_start + 0.001 else g.start, g.end)
                for g in missing]
        return notes, muxer.CameraFill(self._camera_stream, gaps)

    def _choose_enhancement(self, quality: analyzer.VoiceQuality
                            ) -> Tuple[str, Optional[EnhancementSettings]]:
        """Do as little as the recording needs. Good microphones need very little."""
        if not self.options.enhance:
            return "none", None
        if self.options.enhancement:
            return "custom", self.options.enhancement
        if quality.snr_db < 15:
            name, settings = "standard", EnhancementSettings.preset_standard()
        elif quality.snr_db < 40 or quality.speech_dbfs < -24:
            name, settings = "gentle", EnhancementSettings.preset_gentle()
        else:
            log.info("the recording is already clean and loud; leaving it untouched")
            return "none", None
        # A microphone worn by the speaker hears no room echo worth removing, and the
        # echo stage dulls the start of words.
        settings.echo_reduction_enabled = False
        log.info("enhancement preset: %s", name)
        return name, settings

    def _enhance(self, source: muxer.AudioSource, settings: EnhancementSettings,
                 quality: analyzer.VoiceQuality, plan: audio_io.ChannelPlan, frames: int,
                 temp: str, progress: _Progress) -> muxer.AudioSource:
        """Stream the retimed microphone through AudioProcessor into a raw file."""
        update = progress.stage("enhance", "Enhancing voice...")
        job, rate, channels = self._job, audio_io.OUTPUT_RATE, plan.channels
        processor = AudioProcessor(settings)
        job.on_cancel(processor.cancel)
        raw_format = ["-f", "f32le", "-ar", str(rate), "-ac", str(channels)]

        profile = None
        if quality.quietest_start_s is not None:
            with FFmpegProcess(["-ss", f"{quality.quietest_start_s:.2f}", "-i", source.path,
                                "-map", f"0:{source.stream}", "-t", "1", "-ar", str(rate),
                                "-af", plan.filters()[0] + ",aformat=channel_layouts=mono",
                                "-f", "f32le", "-"], job, pipe_output=True) as process:
                profile = np.frombuffer(process.stdout.read(), dtype=np.float32)
            if profile.size < 8192:
                profile = None

        path = os.path.join(temp, "enhanced.raw")
        graph = f"[0:{source.stream}]{source.filters}[out]"
        with FFmpegProcess(["-i", source.path, "-filter_complex", graph, "-map", "[out]",
                            *raw_format, "-"], job, pipe_output=True) as process, \
                open(path, "wb") as out:
            frame_bytes = 4 * channels

            def read(count: int) -> np.ndarray:
                data = process.stdout.read(count * frame_bytes)     # blocks until complete
                usable = len(data) // frame_bytes * frame_bytes
                return np.frombuffer(data[:usable], dtype=np.float32).reshape(-1, channels)

            gain = processor.enhance_stream(
                read, lambda block: out.write(block.tobytes()), rate, profile,
                on_samples=lambda n: update(n / max(1, frames)))
        written = os.path.getsize(path) // frame_bytes
        if written != frames:
            raise ProcessingError(f"enhancement produced {written} of {frames} frames")
        log.info("loudness gain %.2f dB", 20 * np.log10(max(gain, 1e-9)))
        return muxer.AudioSource(path, f"volume={gain:.6f}:precision=float", raw_format)

    def _verify(self, part: str, video: MediaInfo, sync: SyncResult, camera: np.ndarray,
                voice: np.ndarray, temp: str, frames: int,
                progress: _Progress) -> validator.VerificationReport:
        update = progress.stage("verify", "Verifying output...")
        info = validator.verify_structure(part, video, frames / audio_io.OUTPUT_RATE,
                                          not muxer.can_copy_video(video))
        update(0.05)
        validator.verify_picture(part, info, self._job)
        update(0.15)
        times = [m.video_time for m in sync.matches]
        picks = sorted({round(i) for i in np.linspace(0, len(times) - 1, 12)})
        # Longer than the matching windows: a weak camera sound still confirms the sync.
        window = min(self.engine.config.retry_window_s, max(2.0, video.video_end / 5))
        return validator.verify_sound(
            part, info, os.path.join(temp, "final.raw"), camera, voice, sync.time_map,
            [times[i] for i in picks], window, self._job, lambda f: update(0.15 + 0.85 * f))

    @staticmethod
    def _publish(part: str, video_path: str, folder: Path) -> str:
        """Give the verified file its final name without replacing anything."""
        for _ in range(100):
            output = suggest_output_path(video_path, str(folder))
            try:
                if os.name == "nt":
                    os.rename(part, output)         # fails if the name was just taken
                else:
                    try:
                        os.link(part, output)       # same guarantee on POSIX
                        os.unlink(part)
                    except FileExistsError:
                        raise
                    except OSError:                 # file system without hard links
                        os.rename(part, output)
                return output
            except FileExistsError:
                continue
        raise ProcessingError("could not find a free output name")


def _clock(seconds: float) -> str:
    minutes, rest = divmod(int(seconds), 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours}:{minutes:02d}:{rest:02d}" if hours else f"{minutes}:{rest:02d}"


def _is_too_large(error: BaseException) -> bool:
    """FAT32 drives (USB sticks, SD cards) cannot hold files over 4 GB."""
    if isinstance(error, OSError) and error.errno == 27:          # EFBIG
        return True
    return "file too large" in str(error).lower()


def _is_disk_full(error: BaseException) -> bool:
    if isinstance(error, OSError) and (error.errno == 28 or
                                       getattr(error, "winerror", None) in (39, 112)):
        return True
    return "no space left on device" in str(error).lower() or \
        "not enough space on the disk" in str(error).lower()
