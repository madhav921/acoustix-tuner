"""Runs FFmpeg with real progress and reliable cancellation."""

from __future__ import annotations

import collections
import logging
import subprocess
import threading
from typing import IO, Callable, List, Optional, Sequence, Set

from ..errors import ProcessingCancelled, ProcessingError
from .tools import NO_WINDOW, ffmpeg

log = logging.getLogger(__name__)


class FFmpegError(ProcessingError):
    """FFmpeg reported a failure; the message holds its last lines of output."""


class Job:
    """Cancellation switch shared by every step of one processing job."""

    def __init__(self) -> None:
        self._cancelled = threading.Event()
        self._lock = threading.Lock()
        self._processes: Set[subprocess.Popen] = set()
        self._callbacks: List[Callable[[], None]] = []

    @property
    def cancelled(self) -> bool:
        return self._cancelled.is_set()

    def check(self) -> None:
        if self._cancelled.is_set():
            raise ProcessingCancelled("Processing was cancelled")

    def on_cancel(self, callback: Callable[[], None]) -> None:
        self._callbacks.append(callback)

    def cancel(self) -> None:
        """Stop the job. Safe to call from any thread, more than once."""
        self._cancelled.set()
        for callback in self._callbacks:
            callback()
        with self._lock:
            for process in self._processes:
                _kill(process)

    def _add(self, process: subprocess.Popen) -> None:
        with self._lock:
            self._processes.add(process)
            if self._cancelled.is_set():        # cancelled while it was starting
                _kill(process)

    def _remove(self, process: subprocess.Popen) -> None:
        with self._lock:
            self._processes.discard(process)


def _kill(process: subprocess.Popen) -> None:
    try:
        process.kill()
    except OSError:
        pass                                    # already gone


class FFmpegProcess:
    """
    One running FFmpeg. Use as a context manager; leaving the block always ends the
    process, and raises :class:`FFmpegError` if it failed.
    """

    def __init__(self, args: Sequence[str], job: Job, pipe_output: bool = False):
        self._job = job
        self.command = [ffmpeg(), "-hide_banner", "-nostdin", "-y", "-v", "warning"]
        if not pipe_output:
            self.command += ["-nostats", "-progress", "pipe:1"]
        self.command += list(args)
        self._errors: "collections.deque[str]" = collections.deque(maxlen=60)

    def __enter__(self) -> "FFmpegProcess":
        self._job.check()
        log.info("run: %s", subprocess.list2cmdline(self.command))
        self._process = subprocess.Popen(
            self.command, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
            stderr=subprocess.PIPE, creationflags=NO_WINDOW)
        self._job._add(self._process)
        # FFmpeg blocks if nobody reads its messages.
        self._drain = threading.Thread(target=self._read_errors, daemon=True)
        self._drain.start()
        return self

    def _read_errors(self) -> None:
        for line in self._process.stderr:
            self._errors.append(line.decode("utf-8", "replace").rstrip())

    @property
    def stdout(self) -> IO[bytes]:
        return self._process.stdout

    @property
    def messages(self) -> str:
        return "\n".join(self._errors)

    def __exit__(self, exc_type, exc, tb) -> None:
        if exc_type is not None:
            _kill(self._process)
        code = self._process.wait()
        self._drain.join(timeout=5)
        self._process.stdout.close()
        self._process.stderr.close()
        self._job._remove(self._process)
        if self.messages:
            log.info("ffmpeg said:\n%s", self.messages)
        if exc_type is None:
            self._job.check()
            if code != 0:
                raise FFmpegError(f"ffmpeg exited with code {code}: {self.messages}")


def run_ffmpeg(args: Sequence[str], job: Job, duration: float = 0.0,
               progress: Optional[Callable[[float], None]] = None) -> int:
    """
    Run FFmpeg to completion and return the number of video frames it wrote.

    ``progress`` receives 0..1, taken from FFmpeg's own machine-readable reports.
    """
    frames = 0
    with FFmpegProcess(args, job) as process:
        for raw in process.stdout:
            key, _, value = raw.decode("ascii", "replace").strip().partition("=")
            if key == "frame" and value.isdigit():
                frames = int(value)
            elif key == "out_time_us" and progress and duration > 0:
                try:
                    progress(min(1.0, max(0.0, int(value) / 1e6 / duration)))
                except ValueError:
                    pass                        # "N/A" until the first packet
    if progress:
        progress(1.0)
    return frames
