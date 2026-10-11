"""
Acoustix Tuner - GUI Application
================================
Modern graphical interface with real-time progress tracking and waveform visualization.

Features:
- Live waveform showing enhanced audio
- Processing stage checkpoints with ticks
- Accurate estimated time remaining
- Continuous progress updates (every 5-10s)
- Auto file naming with 'acoustix' tag
"""

import os
import sys
import threading
import tkinter as tk
from tkinter import filedialog, messagebox
from pathlib import Path
from typing import Optional, List
import tempfile
import time
import queue

import customtkinter as ctk
import numpy as np

from .processor import (
    AudioProcessor,
    EnhancementSettings,
    ProgressInfo,
    check_ffmpeg,
    ProcessingError,
    ProcessingCancelled,
    FFmpegNotFound
)

# Set appearance
ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("blue")


class WaveformCanvas(ctk.CTkCanvas):
    """Canvas widget for displaying audio waveform with selection and live updates."""
    
    def __init__(self, master, **kwargs):
        super().__init__(master, **kwargs)
        
        self.configure(bg='#1a1a2e', highlightthickness=0)
        
        self.waveform_data: Optional[np.ndarray] = None
        self.duration: float = 0.0
        self.selection_start: float = 0.0
        self.selection_end: float = 0.0
        self.has_selection: bool = False
        
        self.wave_color = '#4a90d9'
        self.wave_color_enhanced = '#50C878'  # Green for enhanced
        self.selection_color = '#3d5a80'
        self.handle_color = '#98c1d9'
        self.text_color = '#e0e0e0'
        
        self.dragging = None
        self.is_enhanced = False
        
        self.bind('<Button-1>', self._on_click)
        self.bind('<B1-Motion>', self._on_drag)
        self.bind('<ButtonRelease-1>', self._on_release)
        self.bind('<Configure>', self._on_resize)
        
        self._draw_empty()
    
    def _draw_empty(self):
        self.delete('all')
        w = self.winfo_width() or 600
        h = self.winfo_height() or 100
        self.create_text(w // 2, h // 2, text="Load a video to see waveform", 
                        fill='#666666', font=('Segoe UI', 12))
    
    def load_waveform(self, audio_data: np.ndarray, sample_rate: int = 44100, 
                      duration: float = 0.0, is_enhanced: bool = False):
        """Load and display waveform data."""
        if duration > 0:
            self.duration = duration
        elif sample_rate > 0:
            self.duration = len(audio_data) / sample_rate
        
        if not self.has_selection:
            self.selection_start = 0.0
            self.selection_end = self.duration
        
        self.is_enhanced = is_enhanced
        
        # Downsample for display
        target_points = 1000
        if len(audio_data) > target_points:
            step = len(audio_data) // target_points
            chunks = len(audio_data) // step
            self.waveform_data = np.array([
                np.max(np.abs(audio_data[i*step:(i+1)*step]))
                for i in range(chunks)
            ])
        else:
            self.waveform_data = np.abs(audio_data)
        
        max_val = np.max(self.waveform_data) if len(self.waveform_data) > 0 else 1.0
        if max_val > 0:
            self.waveform_data = self.waveform_data / max_val
        
        self._draw()
    
    def update_waveform(self, audio_data: np.ndarray):
        """Update waveform with new processed audio (called during processing)."""
        self.load_waveform(audio_data, is_enhanced=True)
    
    def clear(self):
        self.waveform_data = None
        self.duration = 0.0
        self.is_enhanced = False
        self._draw_empty()
    
    def get_selection(self) -> tuple:
        if self.has_selection:
            return (self.selection_start, self.selection_end)
        return (0.0, self.duration)
    
    def _time_to_x(self, time_val: float) -> int:
        w = self.winfo_width()
        if self.duration <= 0:
            return 0
        return int((time_val / self.duration) * w)
    
    def _x_to_time(self, x: int) -> float:
        w = self.winfo_width()
        if w <= 0:
            return 0.0
        return (x / w) * self.duration
    
    def _draw(self):
        self.delete('all')
        
        if self.waveform_data is None or len(self.waveform_data) == 0:
            self._draw_empty()
            return
        
        w = self.winfo_width()
        h = self.winfo_height()
        mid_y = h // 2
        
        # Selection background
        if self.has_selection:
            x1 = self._time_to_x(self.selection_start)
            x2 = self._time_to_x(self.selection_end)
            self.create_rectangle(x1, 0, x2, h, fill=self.selection_color, outline='')
        
        # Draw waveform bars
        points = len(self.waveform_data)
        x_step = w / points if points > 0 else 1
        color = self.wave_color_enhanced if self.is_enhanced else self.wave_color
        
        for i, amp in enumerate(self.waveform_data):
            x = int(i * x_step)
            bar_height = int(amp * (h * 0.8) / 2)
            if bar_height > 0:
                self.create_line(x, mid_y - bar_height, x, mid_y + bar_height, 
                               fill=color, width=1)
        
        # Selection handles
        if self.has_selection:
            x1 = self._time_to_x(self.selection_start)
            x2 = self._time_to_x(self.selection_end)
            self.create_line(x1, 0, x1, h, fill=self.handle_color, width=2)
            self.create_polygon(x1, 0, x1 + 10, 0, x1, 15, fill=self.handle_color, outline='')
            self.create_line(x2, 0, x2, h, fill=self.handle_color, width=2)
            self.create_polygon(x2, 0, x2 - 10, 0, x2, 15, fill=self.handle_color, outline='')
        
        self._draw_time_markers()
        
        # Enhanced indicator
        if self.is_enhanced:
            self.create_text(w - 10, 10, text="✓ Enhanced", fill='#50C878', 
                           font=('Segoe UI', 9), anchor='ne')
    
    def _draw_time_markers(self):
        if self.duration <= 0:
            return
        
        w = self.winfo_width()
        h = self.winfo_height()
        
        if self.duration < 60:
            interval = 10
        elif self.duration < 600:
            interval = 60
        elif self.duration < 3600:
            interval = 300
        else:
            interval = 600
        
        for t in range(0, int(self.duration) + 1, interval):
            x = self._time_to_x(t)
            self.create_line(x, h - 5, x, h, fill=self.text_color, width=1)
            
            if self.duration >= 3600:
                hours = t // 3600
                mins = (t % 3600) // 60
                label = f"{hours}:{mins:02d}"
            else:
                minutes = t // 60
                seconds = t % 60
                label = f"{minutes}:{seconds:02d}"
            
            self.create_text(x, h - 12, text=label, fill=self.text_color, 
                           font=('Segoe UI', 8), anchor='s')
    
    def _on_click(self, event):
        if self.waveform_data is None:
            return
        
        x = event.x
        start_x = self._time_to_x(self.selection_start)
        end_x = self._time_to_x(self.selection_end)
        
        if abs(x - start_x) < 10:
            self.dragging = 'start'
        elif abs(x - end_x) < 10:
            self.dragging = 'end'
        else:
            self.selection_start = self._x_to_time(x)
            self.selection_end = self.selection_start
            self.has_selection = True
            self.dragging = 'end'
        
        self._draw()
    
    def _on_drag(self, event):
        if not self.dragging or self.waveform_data is None:
            return
        
        time_val = max(0, min(self._x_to_time(event.x), self.duration))
        
        if self.dragging == 'start':
            self.selection_start = min(time_val, self.selection_end - 0.1)
        elif self.dragging == 'end':
            self.selection_end = max(time_val, self.selection_start + 0.1)
        
        self._draw()
    
    def _on_release(self, event):
        self.dragging = None
        if self.selection_start > self.selection_end:
            self.selection_start, self.selection_end = self.selection_end, self.selection_start
    
    def _on_resize(self, event):
        self._draw()


class ProgressPanel(ctk.CTkFrame):
    """Progress panel with stage checkpoints, progress bar, and time estimation."""
    
    STAGES = [
        ("extract", "📤 Extract audio"),
        ("noise", "🔇 Reduce noise"),
        ("echo", "🔊 Remove echo"),
        ("eq", "🎤 Enhance voice"),
        ("deharsh", "✨ Smooth harshness"),
        ("deess", "💨 Reduce sibilance"),
        ("compress", "📊 Balance dynamics"),
        ("smooth", "🎵 Final polish"),
        ("normalize", "🔊 Normalize volume"),
        ("merge", "🎬 Create video"),
    ]
    
    def __init__(self, master, **kwargs):
        super().__init__(master, **kwargs)
        
        self.configure(fg_color='#1e1e2e')
        
        # Header with status and time
        header = ctk.CTkFrame(self, fg_color='transparent')
        header.pack(fill='x', padx=10, pady=(10, 5))
        
        self.status_label = ctk.CTkLabel(
            header, text="Ready to process",
            font=ctk.CTkFont(size=14, weight="bold"), anchor='w'
        )
        self.status_label.pack(side='left')
        
        self.time_label = ctk.CTkLabel(
            header, text="",
            font=ctk.CTkFont(size=12), text_color='#888888', anchor='e'
        )
        self.time_label.pack(side='right')
        
        # Progress bar
        self.progress_bar = ctk.CTkProgressBar(self, height=20)
        self.progress_bar.pack(fill='x', padx=10, pady=10)
        self.progress_bar.set(0)
        
        # Percentage label
        self.percent_label = ctk.CTkLabel(
            self, text="0%",
            font=ctk.CTkFont(size=18, weight="bold")
        )
        self.percent_label.pack(pady=(0, 10))
        
        # Stage checkpoints in 2 columns
        self.stages_frame = ctk.CTkFrame(self, fg_color='transparent')
        self.stages_frame.pack(fill='x', padx=10, pady=5)
        
        self.stage_widgets = {}  # stage_id -> (check_label, text_label)
        
        for i, (stage_id, stage_name) in enumerate(self.STAGES):
            row = i // 2
            col = i % 2
            
            frame = ctk.CTkFrame(self.stages_frame, fg_color='transparent')
            frame.grid(row=row, column=col, sticky='w', padx=5, pady=2)
            
            check_label = ctk.CTkLabel(frame, text="○", width=20, 
                                       font=ctk.CTkFont(size=12))
            check_label.pack(side='left')
            
            text_label = ctk.CTkLabel(frame, text=stage_name,
                                      font=ctk.CTkFont(size=11),
                                      text_color='#666666', anchor='w')
            text_label.pack(side='left', padx=5)
            
            self.stage_widgets[stage_id] = (check_label, text_label)
        
        self.stages_frame.columnconfigure(0, weight=1)
        self.stages_frame.columnconfigure(1, weight=1)
        
        self._stage_order = [s[0] for s in self.STAGES]
    
    def reset(self):
        """Reset all progress indicators."""
        self.progress_bar.set(0)
        self.percent_label.configure(text="0%")
        self.status_label.configure(text="Ready to process")
        self.time_label.configure(text="")
        
        for stage_id, (check_lbl, text_lbl) in self.stage_widgets.items():
            check_lbl.configure(text="○")
            text_lbl.configure(text_color='#666666')
    
    def update_progress(self, info: ProgressInfo):
        """Update progress display from ProgressInfo."""
        # Update progress bar
        self.progress_bar.set(info.overall_progress)
        percent = int(info.overall_progress * 100)
        self.percent_label.configure(text=f"{percent}%")
        
        # Update status
        self.status_label.configure(text=info.stage_description)
        
        # Update time estimate
        if info.estimated_remaining > 0:
            if info.estimated_remaining < 60:
                time_str = f"~{int(info.estimated_remaining)}s remaining"
            elif info.estimated_remaining < 3600:
                mins = int(info.estimated_remaining // 60)
                secs = int(info.estimated_remaining % 60)
                time_str = f"~{mins}m {secs}s remaining"
            else:
                hours = int(info.estimated_remaining // 3600)
                mins = int((info.estimated_remaining % 3600) // 60)
                time_str = f"~{hours}h {mins}m remaining"
        else:
            elapsed = info.elapsed_time
            if elapsed < 60:
                time_str = f"{int(elapsed)}s elapsed"
            elif elapsed < 3600:
                mins = int(elapsed // 60)
                secs = int(elapsed % 60)
                time_str = f"{mins}m {secs}s elapsed"
            else:
                hours = int(elapsed // 3600)
                mins = int((elapsed % 3600) // 60)
                time_str = f"{hours}h {mins}m elapsed"
        
        self.time_label.configure(text=time_str)
        
        # Update stage checkpoints
        current_stage = info.current_stage
        current_idx = self._stage_order.index(current_stage) if current_stage in self._stage_order else -1
        
        for i, stage_id in enumerate(self._stage_order):
            check_lbl, text_lbl = self.stage_widgets[stage_id]
            
            if i < current_idx:
                # Completed
                check_lbl.configure(text="✓")
                text_lbl.configure(text_color='#4CAF50')  # Green
            elif i == current_idx:
                # In progress
                check_lbl.configure(text="⏳")
                text_lbl.configure(text_color='#4a90d9')  # Blue
            else:
                # Pending
                check_lbl.configure(text="○")
                text_lbl.configure(text_color='#666666')  # Gray
    
    def mark_complete(self):
        """Mark all stages as complete."""
        self.progress_bar.set(1.0)
        self.percent_label.configure(text="100%")
        self.status_label.configure(text="✅ Processing complete!")
        
        for stage_id, (check_lbl, text_lbl) in self.stage_widgets.items():
            check_lbl.configure(text="✓")
            text_lbl.configure(text_color='#4CAF50')
    
    def mark_error(self, message: str):
        """Show error state."""
        self.status_label.configure(text=f"❌ {message}")


class SettingsPanel(ctk.CTkFrame):
    """Settings panel with studio-quality defaults."""
    
    def __init__(self, master, **kwargs):
        super().__init__(master, **kwargs)
        
        self.configure(fg_color='#1e1e2e')
        
        title = ctk.CTkLabel(self, text="⚙️ Settings", 
                             font=ctk.CTkFont(size=14, weight="bold"))
        title.pack(pady=(10, 15), padx=10, anchor='w')
        
        settings_frame = ctk.CTkFrame(self, fg_color='transparent')
        settings_frame.pack(fill='x', padx=10, pady=5)
        
        # Sliders
        self._create_slider(settings_frame, "Noise Reduction", "noise_reduction", 
                           0.0, 1.0, 0.65, row=0)
        self._create_slider(settings_frame, "Voice Clarity", "voice_boost", 
                           0.0, 6.0, 2.5, row=1)
        self._create_slider(settings_frame, "Volume Boost", "volume_boost", 
                           0.0, 10.0, 4.0, row=2)
        self._create_slider(settings_frame, "Output Loudness", "loudness", 
                           -20.0, -10.0, -14.0, row=3)
        
        # Checkboxes
        self.echo_var = ctk.BooleanVar(value=True)
        echo_check = ctk.CTkCheckBox(settings_frame, text="Remove echo/reverb", 
                                     variable=self.echo_var)
        echo_check.grid(row=4, column=0, columnspan=3, sticky='w', pady=(10, 2))
        
        self.smooth_var = ctk.BooleanVar(value=True)
        smooth_check = ctk.CTkCheckBox(settings_frame, text="Smooth harsh frequencies", 
                                       variable=self.smooth_var)
        smooth_check.grid(row=5, column=0, columnspan=3, sticky='w', pady=2)
        
        self.deess_var = ctk.BooleanVar(value=True)
        deess_check = ctk.CTkCheckBox(settings_frame, text="Reduce sibilance (s/sh sounds)", 
                                      variable=self.deess_var)
        deess_check.grid(row=6, column=0, columnspan=3, sticky='w', pady=2)
        
        self.compress_var = ctk.BooleanVar(value=True)
        compress_check = ctk.CTkCheckBox(settings_frame, text="Balance dynamics", 
                                         variable=self.compress_var)
        compress_check.grid(row=7, column=0, columnspan=3, sticky='w', pady=2)
    
    def _create_slider(self, parent, label: str, attr: str, 
                       min_val: float, max_val: float, default: float, row: int):
        lbl = ctk.CTkLabel(parent, text=label, anchor='w')
        lbl.grid(row=row, column=0, sticky='w', pady=5)
        
        value_var = ctk.StringVar(value=f"{default:.1f}")
        value_lbl = ctk.CTkLabel(parent, textvariable=value_var, width=40)
        value_lbl.grid(row=row, column=2, padx=(5, 0))
        
        slider = ctk.CTkSlider(parent, from_=min_val, to=max_val, number_of_steps=50,
                               command=lambda v: value_var.set(f"{v:.1f}"))
        slider.set(default)
        slider.grid(row=row, column=1, sticky='ew', padx=10, pady=5)
        
        setattr(self, f"{attr}_slider", slider)
        parent.columnconfigure(1, weight=1)
    
    def get_settings(self) -> EnhancementSettings:
        return EnhancementSettings(
            noise_reduction_strength=self.noise_reduction_slider.get(),
            voice_boost_db=self.voice_boost_slider.get(),
            volume_gain_db=self.volume_boost_slider.get(),
            target_loudness_db=self.loudness_slider.get(),
            echo_reduction_enabled=self.echo_var.get(),
            smoothing_enabled=self.smooth_var.get(),
            deharshing_enabled=self.smooth_var.get(),
            deess_enabled=self.deess_var.get(),
            compression_enabled=self.compress_var.get()
        )
    
    def set_preset(self, preset: str):
        if preset == "gentle":
            settings = EnhancementSettings.preset_gentle()
        elif preset == "aggressive":
            settings = EnhancementSettings.preset_aggressive()
        else:
            settings = EnhancementSettings.preset_standard()
        
        self.noise_reduction_slider.set(settings.noise_reduction_strength)
        self.voice_boost_slider.set(settings.voice_boost_db)
        self.volume_boost_slider.set(settings.volume_gain_db)
        self.loudness_slider.set(settings.target_loudness_db)
        self.echo_var.set(settings.echo_reduction_enabled)
        self.smooth_var.set(settings.smoothing_enabled)
        self.deess_var.set(settings.deess_enabled)
        self.compress_var.set(settings.compression_enabled)


class AcoustixTunerApp(ctk.CTk):
    """Main application window."""
    
    def __init__(self):
        super().__init__()
        
        self.title("🎧 Acoustix Tuner - Studio Quality Audio")
        self.geometry("950x780")
        self.minsize(850, 700)
        
        self.input_file: Optional[str] = None
        self.processor: Optional[AudioProcessor] = None
        self.processing_thread: Optional[threading.Thread] = None
        self.audio_data: Optional[np.ndarray] = None
        self.sample_rate: int = 44100
        self.duration: float = 0.0
        
        # Queue for thread-safe waveform updates
        self.waveform_queue: queue.Queue = queue.Queue()
        
        if not check_ffmpeg():
            self.after(100, self._show_ffmpeg_warning)
        
        self._create_ui()
        
        # Start waveform update checker
        self._check_waveform_updates()
    
    def _show_ffmpeg_warning(self):
        messagebox.showwarning(
            "FFmpeg Required",
            "FFmpeg is not installed or not in PATH.\n\n"
            "Please install FFmpeg:\n"
            "• Windows: winget install FFmpeg\n"
            "• macOS: brew install ffmpeg\n"
            "• Linux: sudo apt install ffmpeg"
        )
    
    def _check_waveform_updates(self):
        """Check for waveform updates from processing thread."""
        try:
            while True:
                audio = self.waveform_queue.get_nowait()
                self.waveform.update_waveform(audio)
        except queue.Empty:
            pass
        
        # Schedule next check
        self.after(500, self._check_waveform_updates)
    
    def _create_ui(self):
        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(2, weight=1)
        
        # Header
        header = ctk.CTkFrame(self, fg_color='#1e1e2e', corner_radius=0)
        header.grid(row=0, column=0, sticky='ew')
        
        title_label = ctk.CTkLabel(header, text="🎧 Acoustix Tuner",
                                   font=ctk.CTkFont(size=24, weight="bold"))
        title_label.pack(pady=15)
        
        subtitle = ctk.CTkLabel(header,
                                text="Studio-quality audio • Crystal clear voice • No harshness",
                                font=ctk.CTkFont(size=12), text_color='#888888')
        subtitle.pack(pady=(0, 15))
        
        # File Selection
        file_frame = ctk.CTkFrame(self)
        file_frame.grid(row=1, column=0, sticky='ew', padx=20, pady=10)
        file_frame.grid_columnconfigure(1, weight=1)
        
        ctk.CTkLabel(file_frame, text="Input Video:", width=100, anchor='w').grid(
            row=0, column=0, padx=10, pady=10)
        self.input_entry = ctk.CTkEntry(file_frame, placeholder_text="Select a video file...")
        self.input_entry.grid(row=0, column=1, sticky='ew', padx=5, pady=10)
        
        browse_btn = ctk.CTkButton(file_frame, text="Browse", width=80, 
                                   command=self._browse_input)
        browse_btn.grid(row=0, column=2, padx=10, pady=10)
        
        # Tag entry
        ctk.CTkLabel(file_frame, text="Output Tag:", width=100, anchor='w').grid(
            row=1, column=0, padx=10, pady=10)
        self.tag_entry = ctk.CTkEntry(file_frame, placeholder_text="acoustix")
        self.tag_entry.insert(0, "acoustix")
        self.tag_entry.grid(row=1, column=1, sticky='ew', padx=5, pady=10)
        
        self.output_preview = ctk.CTkLabel(file_frame, 
                                           text="→ acoustix_001_filename.mp4",
                                           text_color='#666666', anchor='w')
        self.output_preview.grid(row=1, column=2, padx=10, pady=10)
        
        # Main Content
        content = ctk.CTkFrame(self, fg_color='transparent')
        content.grid(row=2, column=0, sticky='nsew', padx=20, pady=10)
        content.grid_columnconfigure(0, weight=2)
        content.grid_columnconfigure(1, weight=1)
        content.grid_rowconfigure(0, weight=1)
        
        # Left panel
        left_panel = ctk.CTkFrame(content)
        left_panel.grid(row=0, column=0, sticky='nsew', padx=(0, 10))
        left_panel.grid_rowconfigure(1, weight=1)
        left_panel.grid_columnconfigure(0, weight=1)
        
        waveform_label = ctk.CTkLabel(left_panel, text="📊 Audio Waveform (updates during processing)",
                                      font=ctk.CTkFont(size=12, weight="bold"), anchor='w')
        waveform_label.grid(row=0, column=0, sticky='w', padx=10, pady=(10, 5))
        
        self.waveform = WaveformCanvas(left_panel, height=140)
        self.waveform.grid(row=1, column=0, sticky='nsew', padx=10, pady=5)
        
        # Selection info
        selection_frame = ctk.CTkFrame(left_panel, fg_color='transparent')
        selection_frame.grid(row=2, column=0, sticky='ew', padx=10, pady=5)
        
        ctk.CTkLabel(selection_frame, text="Selection:").pack(side='left')
        self.selection_label = ctk.CTkLabel(selection_frame, text="Full video", 
                                            text_color='#4a90d9')
        self.selection_label.pack(side='left', padx=10)
        
        reset_btn = ctk.CTkButton(selection_frame, text="Reset", width=60, 
                                  command=self._reset_selection)
        reset_btn.pack(side='right')
        
        # Presets
        preset_frame = ctk.CTkFrame(left_panel, fg_color='transparent')
        preset_frame.grid(row=3, column=0, sticky='ew', padx=10, pady=5)
        
        ctk.CTkLabel(preset_frame, text="Presets:").pack(side='left', padx=(0, 10))
        
        for preset_name, preset_label in [
            ("gentle", "🌿 Gentle"),
            ("standard", "⚖️ Studio"),
            ("aggressive", "💪 Max Clarity")
        ]:
            btn = ctk.CTkButton(preset_frame, text=preset_label, width=90,
                               command=lambda p=preset_name: self._apply_preset(p))
            btn.pack(side='left', padx=3)
        
        # Progress panel
        self.progress_panel = ProgressPanel(left_panel)
        self.progress_panel.grid(row=4, column=0, sticky='ew', padx=10, pady=10)
        
        # Right panel - Settings
        right_panel = ctk.CTkFrame(content)
        right_panel.grid(row=0, column=1, sticky='nsew')
        
        self.settings_panel = SettingsPanel(right_panel)
        self.settings_panel.pack(fill='both', expand=True, padx=5, pady=5)
        
        # Bottom buttons
        bottom_frame = ctk.CTkFrame(self, fg_color='transparent')
        bottom_frame.grid(row=3, column=0, sticky='ew', padx=20, pady=15)
        bottom_frame.grid_columnconfigure(0, weight=1)
        
        button_frame = ctk.CTkFrame(bottom_frame, fg_color='transparent')
        button_frame.pack(side='right')
        
        self.cancel_btn = ctk.CTkButton(button_frame, text="Cancel", width=100,
                                        fg_color='#c0392b', hover_color='#e74c3c',
                                        state='disabled', command=self._cancel_processing)
        self.cancel_btn.pack(side='left', padx=5)
        
        self.process_btn = ctk.CTkButton(button_frame, text="🚀 Enhance Audio", 
                                         width=160, height=45,
                                         font=ctk.CTkFont(size=15, weight="bold"),
                                         command=self._start_processing)
        self.process_btn.pack(side='left', padx=5)
    
    def _browse_input(self):
        filetypes = [
            ("Video files", "*.mp4 *.mkv *.avi *.mov *.webm"),
            ("All files", "*.*")
        ]
        
        filepath = filedialog.askopenfilename(title="Select Video File", 
                                              filetypes=filetypes)
        
        if filepath:
            self.input_file = filepath
            self.input_entry.delete(0, 'end')
            self.input_entry.insert(0, filepath)
            
            tag = self.tag_entry.get().strip() or "acoustix"
            preview_name = AudioProcessor.generate_output_filename(filepath, tag=tag)
            self.output_preview.configure(text=f"→ {Path(preview_name).name}")
            
            self._load_audio_preview(filepath)
    
    def _load_audio_preview(self, video_path: str):
        self.progress_panel.status_label.configure(text="Loading preview...")
        self.waveform.clear()
        
        def load_thread():
            try:
                import soundfile as sf
                
                processor = AudioProcessor()
                self.duration = processor.get_video_duration(video_path)
                
                with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as tmp:
                    tmp_path = tmp.name
                
                if processor.extract_audio(video_path, tmp_path):
                    audio, sr = sf.read(tmp_path)
                    
                    if len(audio.shape) > 1:
                        audio = np.mean(audio, axis=1)
                    
                    self.audio_data = audio
                    self.sample_rate = sr
                    
                    self.after(0, lambda: self._on_audio_loaded(audio, sr))
                
                try:
                    os.unlink(tmp_path)
                except:
                    pass
                    
            except Exception as err:
                self.after(0, lambda: self._on_load_error(str(err)))
        
        threading.Thread(target=load_thread, daemon=True).start()
    
    def _on_audio_loaded(self, audio: np.ndarray, sample_rate: int):
        self.waveform.load_waveform(audio, sample_rate, self.duration, is_enhanced=False)
        self._update_selection_label()
        
        duration_str = self._format_time(self.duration)
        self.progress_panel.status_label.configure(text=f"Ready • Duration: {duration_str}")
        self.progress_panel.reset()
    
    def _on_load_error(self, error: str):
        self.progress_panel.status_label.configure(text=f"Error: {error}")
        self.waveform.clear()
    
    def _format_time(self, seconds: float) -> str:
        if seconds >= 3600:
            hours = int(seconds // 3600)
            mins = int((seconds % 3600) // 60)
            secs = int(seconds % 60)
            return f"{hours}:{mins:02d}:{secs:02d}"
        else:
            minutes = int(seconds // 60)
            secs = int(seconds % 60)
            return f"{minutes}:{secs:02d}"
    
    def _update_selection_label(self):
        start, end = self.waveform.get_selection()
        
        if not self.waveform.has_selection:
            self.selection_label.configure(text="Full video")
        else:
            start_str = self._format_time(start)
            end_str = self._format_time(end)
            dur_str = self._format_time(end - start)
            self.selection_label.configure(text=f"{start_str} → {end_str} ({dur_str})")
    
    def _reset_selection(self):
        self.waveform.has_selection = False
        self.waveform.selection_start = 0
        self.waveform.selection_end = self.duration
        self.waveform._draw()
        self._update_selection_label()
    
    def _apply_preset(self, preset: str):
        self.settings_panel.set_preset(preset)
        preset_names = {"gentle": "Gentle", "standard": "Studio", "aggressive": "Max Clarity"}
        self.progress_panel.status_label.configure(
            text=f"Applied {preset_names.get(preset, preset)} preset")
    
    def _start_processing(self):
        input_path = self.input_entry.get().strip()
        
        if not input_path:
            messagebox.showerror("Error", "Please select an input video file.")
            return
        
        if not os.path.exists(input_path):
            messagebox.showerror("Error", "Input file does not exist.")
            return
        
        settings = self.settings_panel.get_settings()
        start_time, end_time = self.waveform.get_selection()
        use_selection = self.waveform.has_selection
        tag = self.tag_entry.get().strip() or "acoustix"
        
        # Disable UI
        self.process_btn.configure(state='disabled')
        self.cancel_btn.configure(state='normal')
        self.progress_panel.reset()
        
        # Reset waveform to original
        if self.audio_data is not None:
            self.waveform.load_waveform(self.audio_data, self.sample_rate, 
                                        self.duration, is_enhanced=False)
        
        # Create processor
        self.processor = AudioProcessor(settings)
        
        def waveform_callback(audio: np.ndarray):
            """Called from processing thread to update waveform."""
            try:
                self.waveform_queue.put_nowait(audio)
            except:
                pass
        
        def process_thread():
            try:
                def progress_callback(info: ProgressInfo):
                    # Capture info by value using default argument
                    self.after(0, lambda i=info: self.progress_panel.update_progress(i))
                
                if use_selection:
                    output_path = self.processor.process_video(
                        input_path,
                        progress_callback=progress_callback,
                        start_time=start_time,
                        end_time=end_time,
                        tag=tag,
                        waveform_callback=waveform_callback
                    )
                else:
                    output_path = self.processor.process_video(
                        input_path,
                        progress_callback=progress_callback,
                        tag=tag,
                        waveform_callback=waveform_callback
                    )
                
                self.after(0, lambda: self._on_complete(output_path))
                
            except ProcessingCancelled:
                self.after(0, self._on_cancelled)
            except FFmpegNotFound as err:
                self.after(0, lambda: self._on_error(str(err)))
            except Exception as err:
                self.after(0, lambda: self._on_error(str(err)))
        
        self.processing_thread = threading.Thread(target=process_thread, daemon=True)
        self.processing_thread.start()
    
    def _cancel_processing(self):
        if self.processor:
            self.processor.cancel()
            self.progress_panel.status_label.configure(text="Cancelling...")
    
    def _on_complete(self, output_path: str):
        self.process_btn.configure(state='normal')
        self.cancel_btn.configure(state='disabled')
        self.progress_panel.mark_complete()
        
        if messagebox.askyesno("Complete", 
                              f"Audio enhancement complete!\n\n"
                              f"Output: {Path(output_path).name}\n\n"
                              f"Open containing folder?"):
            folder = os.path.dirname(output_path)
            if os.name == 'nt':
                os.startfile(folder)
            else:
                os.system(f'open "{folder}"')
    
    def _on_cancelled(self):
        self.process_btn.configure(state='normal')
        self.cancel_btn.configure(state='disabled')
        self.progress_panel.reset()
        self.progress_panel.status_label.configure(text="Processing cancelled")
        
        # Restore original waveform
        if self.audio_data is not None:
            self.waveform.load_waveform(self.audio_data, self.sample_rate,
                                        self.duration, is_enhanced=False)
    
    def _on_error(self, error: str):
        self.process_btn.configure(state='normal')
        self.cancel_btn.configure(state='disabled')
        self.progress_panel.mark_error(error)
        messagebox.showerror("Processing Error", f"An error occurred:\n\n{error}")
        
        # Restore original waveform
        if self.audio_data is not None:
            self.waveform.load_waveform(self.audio_data, self.sample_rate,
                                        self.duration, is_enhanced=False)


def main():
    app = AcoustixTunerApp()
    app.mainloop()


if __name__ == "__main__":
    main()
