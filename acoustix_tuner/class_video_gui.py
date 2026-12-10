"""
Acoustix Tuner - Class Video Maker window
=========================================
Two buttons to choose the recordings, one button to make the video.

    $ acoustix-tuner
"""

from __future__ import annotations

import logging
import os
import queue
import subprocess
import sys
import threading
import time
from pathlib import Path
from tkinter import filedialog
from typing import Callable, Optional

import customtkinter as ctk

from . import __version__
from .app_settings import Settings, log_dir, setup_logging
from .class_video import (AUDIO_EXTENSIONS, VIDEO_EXTENSIONS, ClassVideoMaker, ClassVideoOptions,
                          ClassVideoResult)
from .errors import ProcessingCancelled, Remedy, UserError
from .media.tools import find_tool

log = logging.getLogger(__name__)

APP_TITLE = "Acoustix Tuner – Class Video Maker"
SUBTITLE = "Combine your video and microphone recording automatically."

# (light, dark) pairs. Warm, calm, high contrast.
PAGE = ("#F6F3EE", "#1C1B19")
CARD = ("#FFFFFF", "#272522")
INK = ("#1F2328", "#F2EFEA")
MUTED = ("#5B6168", "#B5AFA6")
LINE = ("#E4DED5", "#3A3733")
STEP = ("#E9F0FA", "#2B3440")
STEP_HOVER = ("#D5E3F5", "#34404F")
STEP_INK = ("#1D4E89", "#CFE0F7")
GO = ("#1E7B4C", "#2E9B62")
GO_HOVER = ("#17633D", "#268452")
DONE = ("#1E7B4C", "#5CC98E")
PROBLEM_BG = ("#FDF1E7", "#3A2C22")
PROBLEM_INK = ("#8A3B12", "#F3C7A6")
QUIET = ("#EDE8E0", "#34312D")
QUIET_HOVER = ("#E2DCD2", "#3E3A35")

FONT = "Segoe UI" if os.name == "nt" else None


def font(size: int, bold: bool = False) -> ctk.CTkFont:
    return ctk.CTkFont(family=FONT, size=size, weight="bold" if bold else "normal")


def open_path(path: str, reveal: bool = False) -> None:
    """Open a file or folder with the system; ``reveal`` selects the file in its folder."""
    try:
        if os.name == "nt":
            if reveal:
                subprocess.Popen(f'explorer /select,"{os.path.normpath(path)}"')
            else:
                os.startfile(path)  # noqa: S606 - opening the user's own file
        elif sys.platform == "darwin":
            subprocess.Popen(["open", "-R", path] if reveal else ["open", path])
        else:
            subprocess.Popen(["xdg-open", os.path.dirname(path) if reveal else path])
    except OSError as error:
        log.warning("could not open %s: %s", path, error)


class KeepAwake:
    """Stop Windows from going to sleep while a long video is being made."""

    def __enter__(self):
        if os.name == "nt":
            import ctypes
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)
        return self

    def __exit__(self, *exc):
        if os.name == "nt":
            import ctypes
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)


def friendly_duration(seconds: float) -> str:
    seconds = int(seconds)
    if seconds < 3600:
        return f"{seconds // 60}:{seconds % 60:02d}"
    return f"{seconds // 3600}:{seconds % 3600 // 60:02d}:{seconds % 60:02d}"


def time_left(elapsed: float, percent: float) -> Optional[str]:
    """A plain estimate, only once there is enough real progress to base it on."""
    if percent < 4 or elapsed < 15:
        return None
    left = elapsed * (100 - percent) / percent
    if left < 60:
        return "Less than a minute left"
    minutes = int(round(left / 60))
    return "About 1 minute left" if minutes == 1 else f"About {minutes} minutes left"


class ClassVideoApp(ctk.CTk):
    """The main window."""

    def __init__(self, settings: Optional[Settings] = None):
        self.settings = settings or Settings.load()
        ctk.set_appearance_mode("dark" if self.settings.dark_theme else "light")
        super().__init__(fg_color=PAGE)
        self.title(APP_TITLE)
        self.geometry("760x660")
        self.minsize(620, 560)
        self.protocol("WM_DELETE_WINDOW", self._on_close)
        self.report_callback_exception = self._report_error

        self.video: Optional[str] = None
        self.audio: Optional[str] = None
        self._events: "queue.Queue[tuple]" = queue.Queue()
        self._maker: Optional[ClassVideoMaker] = None
        self._worker: Optional[threading.Thread] = None
        self._started = 0.0
        self._percent = 0.0
        self._job_options = ClassVideoOptions()

        self._build_frame()
        self._show_choose()
        self.after(100, self._poll)
        if not (find_tool("ffmpeg") and find_tool("ffprobe")):
            self.after(300, lambda: self._show_problem(
                "A part of this program is missing (FFmpeg). Please install the program again."))

    # ---------------------------------------------------------------- layout

    def _build_frame(self) -> None:
        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(1, weight=1)

        header = ctk.CTkFrame(self, fg_color="transparent")
        header.grid(row=0, column=0, sticky="ew", padx=36, pady=(28, 8))
        header.grid_columnconfigure(0, weight=1)
        ctk.CTkLabel(header, text=APP_TITLE, font=font(26, True), text_color=INK,
                     anchor="w").grid(row=0, column=0, sticky="w")
        ctk.CTkLabel(header, text=SUBTITLE, font=font(16), text_color=MUTED,
                     anchor="w").grid(row=1, column=0, sticky="w", pady=(4, 0))
        self.settings_button = ctk.CTkButton(
            header, text="Settings", width=96, height=36, font=font(14), corner_radius=18,
            fg_color=QUIET, hover_color=QUIET_HOVER, text_color=INK, command=self._open_settings)
        self.settings_button.grid(row=0, column=1, rowspan=2, sticky="ne")

        self.card = ctk.CTkFrame(self, fg_color=CARD, corner_radius=20, border_width=1,
                                 border_color=LINE)
        self.card.grid(row=1, column=0, sticky="nsew", padx=36, pady=(12, 32))
        self.card.grid_columnconfigure(0, weight=1)

    def _clear(self) -> None:
        for child in self.card.winfo_children():
            child.destroy()
        for row in range(8):
            self.card.grid_rowconfigure(row, weight=0)

    def _step_button(self, row: int, text: str, command: Callable[[], None]) -> ctk.CTkLabel:
        button = ctk.CTkButton(self.card, text=text, command=command, height=68,
                               corner_radius=14, font=font(19, True), fg_color=STEP,
                               hover_color=STEP_HOVER, text_color=STEP_INK, anchor="w")
        button.grid(row=row, column=0, sticky="ew", padx=32, pady=(28 if row == 0 else 18, 4))
        chosen = ctk.CTkLabel(self.card, text="", font=font(16), anchor="w", justify="left",
                              wraplength=600)
        chosen.grid(row=row + 1, column=0, sticky="ew", padx=40)
        return chosen

    def _show_choose(self) -> None:
        self._clear()
        self.settings_button.configure(state="normal")
        self.video_label = self._step_button(0, "   1.  SELECT CLASS VIDEO", self._pick_video)
        self.audio_label = self._step_button(2, "   2.  SELECT MICROPHONE AUDIO", self._pick_audio)
        self.card.grid_rowconfigure(4, weight=1)
        self.create_button = ctk.CTkButton(
            self.card, text="CREATE MY CLASS VIDEO", command=self._start, height=78,
            corner_radius=16, font=font(21, True), fg_color=GO, hover_color=GO_HOVER,
            text_color="#FFFFFF", text_color_disabled=("#F4F4F4", "#9AA39E"))
        self.create_button.grid(row=5, column=0, sticky="ew", padx=32, pady=(8, 12))
        self.hint = ctk.CTkLabel(self.card, text="", font=font(14), text_color=MUTED)
        self.hint.grid(row=6, column=0, pady=(0, 24))
        self._refresh_choices()

    def _refresh_choices(self) -> None:
        for label, path, empty in ((self.video_label, self.video, "No video selected yet"),
                                   (self.audio_label, self.audio,
                                    "No microphone recording selected yet")):
            if path:
                label.configure(text=f"✓  {Path(path).name}", text_color=DONE)
            else:
                label.configure(text=empty, text_color=MUTED)
        ready = bool(self.video and self.audio)
        self.create_button.configure(state="normal" if ready else "disabled",
                                     fg_color=GO if ready else ("#A9C9B7", "#33463B"))
        self.hint.configure(text="" if ready else "Select both recordings to continue.")

    # ---------------------------------------------------------------- choosing

    def _pick(self, title: str, kinds: str, extensions, folder: str) -> Optional[str]:
        patterns = " ".join(f"*{e} *{e.upper()}" for e in extensions)
        path = filedialog.askopenfilename(
            parent=self, title=title, initialdir=folder if folder and os.path.isdir(folder) else None,
            filetypes=[(kinds, patterns), ("All files", "*.*")])
        return os.path.normpath(path) if path else None

    def _pick_video(self) -> None:
        path = self._pick("Select your class video", "Videos", VIDEO_EXTENSIONS,
                          self.settings.video_folder)
        if path:
            self.video = path
            self.settings.video_folder = os.path.dirname(path)
            if not self.settings.audio_folder:
                self.settings.audio_folder = self.settings.video_folder
            self.settings.save()
            self._refresh_choices()

    def _pick_audio(self) -> None:
        path = self._pick("Select the microphone recording", "Sound recordings",
                          AUDIO_EXTENSIONS + VIDEO_EXTENSIONS,
                          self.settings.audio_folder or self.settings.video_folder)
        if path:
            self.audio = path
            self.settings.audio_folder = os.path.dirname(path)
            self.settings.save()
            self._refresh_choices()

    # -------------------------------------------------------------- processing

    def _start(self, **agreed) -> None:
        if not (self.video and self.audio):
            return
        options = ClassVideoOptions(enhance=self.settings.enhance_voice)
        for key, value in agreed.items():
            setattr(options, key, value)
        self._job_options = options
        self._maker = ClassVideoMaker(options)
        self._show_working()
        self._started, self._percent = time.time(), 0.0
        maker, video, audio = self._maker, self.video, self.audio

        def work() -> None:
            # Runs in the background. Talks to the window only through the queue.
            try:
                with KeepAwake():
                    result = maker.create(
                        video, audio, lambda p, m: self._events.put(("progress", p, m)))
                self._events.put(("done", result))
            except ProcessingCancelled:
                self._events.put(("cancelled",))
            except UserError as error:
                self._events.put(("problem", error))
            except Exception:                   # never let a traceback reach the window
                log.exception("unexpected failure")
                self._events.put(("problem", UserError(
                    "Something went wrong while making the video. Your original recordings "
                    "are safe. Please try again.")))

        self._worker = threading.Thread(target=work, name="class-video", daemon=True)
        self._worker.start()
        self._tick()

    def _show_working(self) -> None:
        self._clear()
        self.settings_button.configure(state="disabled")
        self.card.grid_rowconfigure(0, weight=1)
        self.card.grid_rowconfigure(6, weight=1)
        self.stage_label = ctk.CTkLabel(self.card, text="Preparing your recordings...",
                                        font=font(22, True), text_color=INK)
        self.stage_label.grid(row=1, column=0, padx=32, pady=(0, 18))
        self.bar = ctk.CTkProgressBar(self.card, height=18, corner_radius=9,
                                      progress_color=GO, fg_color=QUIET)
        self.bar.grid(row=2, column=0, sticky="ew", padx=48)
        self.bar.set(0)
        self.percent_label = ctk.CTkLabel(self.card, text="0%", font=font(30, True),
                                          text_color=INK)
        self.percent_label.grid(row=3, column=0, pady=(16, 0))
        self.time_label = ctk.CTkLabel(self.card, text="", font=font(15), text_color=MUTED)
        self.time_label.grid(row=4, column=0, pady=(4, 0))
        ctk.CTkLabel(self.card, text="You can use the computer for other things meanwhile.",
                     font=font(14), text_color=MUTED).grid(row=5, column=0, pady=(18, 0))
        self.cancel_button = ctk.CTkButton(
            self.card, text="Cancel", width=110, height=36, font=font(14), corner_radius=18,
            fg_color=QUIET, hover_color=QUIET_HOVER, text_color=INK, command=self._cancel)
        self.cancel_button.grid(row=7, column=0, pady=(0, 24))

    def _tick(self) -> None:
        """Refresh the clock once a second, between progress reports too."""
        if not (self._worker and self._worker.is_alive()):
            return
        elapsed = time.time() - self._started
        text = f"Time taken {friendly_duration(elapsed)}"
        left = time_left(elapsed, self._percent)
        if left:
            text += f"   ·   {left}"
        self.time_label.configure(text=text)
        self.after(1000, self._tick)

    def _cancel(self) -> None:
        if self._maker:
            self._maker.cancel()
            self.stage_label.configure(text="Stopping...")
            self.cancel_button.configure(state="disabled")

    def _poll(self) -> None:
        """Apply what the background job reported. Runs on the window's own thread."""
        try:
            while True:
                event = self._events.get_nowait()
                kind = event[0]
                if kind == "progress" and hasattr(self, "bar") and self.bar.winfo_exists():
                    _, percent, message = event
                    self._percent = percent
                    self.bar.set(percent / 100)
                    self.percent_label.configure(text=f"{percent:.0f}%")
                    if self.cancel_button.cget("state") != "disabled":
                        self.stage_label.configure(text=message)
                elif kind == "done":
                    self._show_done(event[1])
                elif kind == "cancelled":
                    self._show_choose()
                elif kind == "problem":
                    self._show_problem(event[1].message, event[1].remedy)
        except queue.Empty:
            pass
        self.after(100, self._poll)

    # ---------------------------------------------------------------- results

    def _show_done(self, result: ClassVideoResult) -> None:
        self._clear()
        self.settings_button.configure(state="normal")
        self.card.grid_rowconfigure(0, weight=1)
        self.card.grid_rowconfigure(7, weight=1)
        ctk.CTkLabel(self.card, text="✓", font=font(54, True), text_color=DONE).grid(
            row=1, column=0)
        ctk.CTkLabel(self.card, text="Your class video is ready!", font=font(26, True),
                     text_color=INK).grid(row=2, column=0, pady=(0, 10))
        path = Path(result.output_path)
        ctk.CTkLabel(self.card, text=path.name, font=font(18, True), text_color=INK,
                     wraplength=600).grid(row=3, column=0, padx=32)
        ctk.CTkLabel(self.card, text=f"saved in {path.parent}", font=font(14), text_color=MUTED,
                     wraplength=600).grid(row=4, column=0, padx=32)
        buttons = ctk.CTkFrame(self.card, fg_color="transparent")
        buttons.grid(row=5, column=0, pady=(24, 6))
        ctk.CTkButton(buttons, text="Open Video", width=190, height=56, font=font(18, True),
                      corner_radius=14, fg_color=GO, hover_color=GO_HOVER,
                      command=lambda: open_path(str(path))).pack(side="left", padx=8)
        ctk.CTkButton(buttons, text="Open Folder", width=190, height=56, font=font(18, True),
                      corner_radius=14, fg_color=STEP, hover_color=STEP_HOVER,
                      text_color=STEP_INK,
                      command=lambda: open_path(str(path), reveal=True)).pack(side="left", padx=8)
        if result.notes:
            ctk.CTkLabel(self.card, text="\n".join(result.notes), font=font(14),
                         text_color=PROBLEM_INK, wraplength=600, justify="center").grid(
                row=6, column=0, padx=32, pady=(14, 0))
        ctk.CTkButton(self.card, text="Make another video", height=36, font=font(14),
                      corner_radius=18, fg_color=QUIET, hover_color=QUIET_HOVER, text_color=INK,
                      command=self._new).grid(row=8, column=0, pady=(0, 24))
        open_path(str(path), reveal=True)
        self.bell()

    def _show_problem(self, message: str, remedy: Optional[Remedy] = None) -> None:
        self._clear()
        self.settings_button.configure(state="normal")
        self.card.grid_rowconfigure(0, weight=1)
        self.card.grid_rowconfigure(5, weight=1)
        box = ctk.CTkFrame(self.card, fg_color=PROBLEM_BG, corner_radius=14)
        box.grid(row=1, column=0, sticky="ew", padx=32)
        ctk.CTkLabel(box, text=message, font=font(17), text_color=PROBLEM_INK, wraplength=560,
                     justify="left", anchor="w").pack(padx=22, pady=20, fill="x")
        buttons = ctk.CTkFrame(self.card, fg_color="transparent")
        buttons.grid(row=2, column=0, pady=(22, 0))
        if remedy is Remedy.FILL_FROM_CAMERA:
            continue_text = "Use the camera's sound there"
            agreed = {"fill_from_camera": True, "convert_video": self._job_options.convert_video}
        elif remedy is Remedy.CONVERT_VIDEO:
            continue_text = "Convert and continue"
            agreed = {"convert_video": True, "fill_from_camera": self._job_options.fill_from_camera}
        else:
            continue_text = None
        if continue_text:
            ctk.CTkButton(buttons, text=continue_text, height=54, font=font(17, True),
                          corner_radius=14, fg_color=GO, hover_color=GO_HOVER,
                          command=lambda: self._start(**agreed)).pack(side="left", padx=8)
        ctk.CTkButton(buttons, text="Choose other files" if continue_text else "Go back",
                      height=54, width=190, font=font(17, True), corner_radius=14,
                      fg_color=STEP, hover_color=STEP_HOVER, text_color=STEP_INK,
                      command=self._show_choose).pack(side="left", padx=8)

    def _new(self) -> None:
        self.video = self.audio = None
        self._show_choose()

    # ------------------------------------------------------------- settings

    def _open_settings(self) -> None:
        SettingsWindow(self)

    def apply_theme(self) -> None:
        ctk.set_appearance_mode("dark" if self.settings.dark_theme else "light")

    def _on_close(self) -> None:
        if self._worker and self._worker.is_alive():
            from tkinter import messagebox
            if not messagebox.askyesno("Stop making the video?",
                                       "Your video is not finished yet.\n\nStop and close?",
                                       parent=self):
                return
            self._maker.cancel()
            self._worker.join(timeout=10)
        self.destroy()

    def _report_error(self, *exc) -> None:
        log.error("window error", exc_info=exc)


class SettingsWindow(ctk.CTkToplevel):
    """The few choices there are, kept away from the main screen."""

    def __init__(self, app: ClassVideoApp):
        super().__init__(app, fg_color=PAGE)
        self.app = app
        self.title("Settings")
        self.geometry("520x430")
        self.resizable(False, False)
        self.transient(app)
        self.after(50, self.grab_set)

        ctk.CTkLabel(self, text="Settings", font=font(22, True), text_color=INK).pack(
            anchor="w", padx=28, pady=(24, 14))
        self.enhance = ctk.BooleanVar(value=app.settings.enhance_voice)
        self.dark = ctk.BooleanVar(value=app.settings.dark_theme)
        for text, note, var in (
                ("Improve the voice automatically", "Recommended. Turn off to keep the "
                 "microphone sound exactly as recorded.", self.enhance),
                ("Dark theme", "Light text on a dark background.", self.dark)):
            ctk.CTkSwitch(self, text=text, variable=var, font=font(16), text_color=INK,
                          progress_color=GO, command=self._save).pack(anchor="w", padx=28,
                                                                     pady=(10, 0))
            ctk.CTkLabel(self, text=note, font=font(13), text_color=MUTED, wraplength=380,
                         justify="left", anchor="w").pack(anchor="w", fill="x", padx=(78, 28))

        ctk.CTkFrame(self, height=1, fg_color=LINE).pack(fill="x", padx=28, pady=(22, 14))
        for text, command in (("Open the full audio tool", self._open_enhancer),
                              ("Show the technical log", lambda: open_path(str(log_dir())))):
            ctk.CTkButton(self, text=text, height=38, font=font(14), corner_radius=12,
                          fg_color=QUIET, hover_color=QUIET_HOVER, text_color=INK,
                          anchor="w", command=command).pack(fill="x", padx=28, pady=4)
        ctk.CTkLabel(self, text=f"Acoustix Tuner {__version__}", font=font(12),
                     text_color=MUTED).pack(side="bottom", pady=12)

    def _save(self) -> None:
        s = self.app.settings
        theme_changed = s.dark_theme != self.dark.get()
        s.enhance_voice, s.dark_theme = self.enhance.get(), self.dark.get()
        s.save()
        if theme_changed:
            self.app.apply_theme()

    def _open_enhancer(self) -> None:
        """The original waveform tool, in its own window."""
        if getattr(sys, "frozen", False):
            command = [sys.executable, "--enhancer"]
        else:
            command = [sys.executable, "-m", "acoustix_tuner", "--enhancer"]
        subprocess.Popen(command)


def main() -> None:
    path = setup_logging()
    log.info("Acoustix Tuner %s starting, log at %s", __version__, path)
    ClassVideoApp().mainloop()


if __name__ == "__main__":
    main()
