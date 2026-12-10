"""
Acoustix Tuner - GUI Application
================================
Modern graphical interface for enhancing lecture audio in video files.

Launch with:
    $ acoustix-tuner
    
Or:
    $ python -m acoustix_tuner.gui
"""

import os
import sys
import threading
import tkinter as tk
from tkinter import filedialog, messagebox
from pathlib import Path
from typing import Optional
import tempfile

import customtkinter as ctk
import numpy as np

from .processor import (
    AudioProcessor,
    EnhancementSettings,
    check_ffmpeg,
    ProcessingError,
    ProcessingCancelled,
    FFmpegNotFound
)



class WaveformCanvas(ctk.CTkCanvas):
    """Canvas widget for displaying audio waveform with selection."""
    
    def __init__(self, master, **kwargs):
        super().__init__(master, **kwargs)
        
        self.configure(bg='#1a1a2e', highlightthickness=0)
        
        self.waveform_data: Optional[np.ndarray] = None
        self.duration: float = 0.0
        self.selection_start: float = 0.0
        self.selection_end: float = 0.0
        self.has_selection: bool = False
        
        # Colors
        self.wave_color = '#4a90d9'
        self.selection_color = '#3d5a80'
        self.handle_color = '#98c1d9'
        self.text_color = '#e0e0e0'
        
        # Interaction state
        self.dragging = None
        self.drag_offset = 0
        
        # Bind events
        self.bind('<Button-1>', self._on_click)
        self.bind('<B1-Motion>', self._on_drag)
        self.bind('<ButtonRelease-1>', self._on_release)
        self.bind('<Configure>', self._on_resize)
        
        self._draw_empty()
    
    def _draw_empty(self):
        """Draw empty state."""
        self.delete('all')
        w = self.winfo_width() or 600
        h = self.winfo_height() or 100
        
        self.create_text(
            w // 2, h // 2,
            text="No video loaded",
            fill='#666666',
            font=('Segoe UI', 12)
        )
    
    def load_waveform(self, audio_data: np.ndarray, sample_rate: int, duration: float):
        """Load and display waveform data."""
        self.duration = duration
        self.selection_start = 0.0
        self.selection_end = duration
        self.has_selection = False
        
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
        
        # Normalize
        max_val = np.max(self.waveform_data)
        if max_val > 0:
            self.waveform_data = self.waveform_data / max_val
        
        self._draw()
    
    def clear(self):
        """Clear the waveform."""
        self.waveform_data = None
        self.duration = 0.0
        self._draw_empty()
    
    def set_selection(self, start: float, end: float):
        """Set the selection range."""
        self.selection_start = max(0, min(start, self.duration))
        self.selection_end = max(0, min(end, self.duration))
        self.has_selection = True
        self._draw()
    
    def get_selection(self) -> tuple:
        """Get current selection (start, end) in seconds."""
        if self.has_selection:
            return (self.selection_start, self.selection_end)
        return (0.0, self.duration)
    
    def _time_to_x(self, time: float) -> int:
        """Convert time to x coordinate."""
        w = self.winfo_width()
        if self.duration <= 0:
            return 0
        return int((time / self.duration) * w)
    
    def _x_to_time(self, x: int) -> float:
        """Convert x coordinate to time."""
        w = self.winfo_width()
        if w <= 0:
            return 0.0
        return (x / w) * self.duration
    
    def _draw(self):
        """Draw the waveform with selection."""
        self.delete('all')
        
        if self.waveform_data is None:
            self._draw_empty()
            return
        
        w = self.winfo_width()
        h = self.winfo_height()
        mid_y = h // 2
        
        # Draw selection background
        if self.has_selection:
            x1 = self._time_to_x(self.selection_start)
            x2 = self._time_to_x(self.selection_end)
            self.create_rectangle(x1, 0, x2, h, fill=self.selection_color, outline='')
        
        # Draw waveform
        points = len(self.waveform_data)
        x_step = w / points
        
        for i, amp in enumerate(self.waveform_data):
            x = int(i * x_step)
            bar_height = int(amp * (h * 0.8) / 2)
            
            self.create_line(
                x, mid_y - bar_height,
                x, mid_y + bar_height,
                fill=self.wave_color,
                width=1
            )
        
        # Draw selection handles
        if self.has_selection:
            x1 = self._time_to_x(self.selection_start)
            x2 = self._time_to_x(self.selection_end)
            
            # Start handle
            self.create_line(x1, 0, x1, h, fill=self.handle_color, width=2)
            self.create_polygon(
                x1, 0, x1 + 10, 0, x1, 15,
                fill=self.handle_color, outline=''
            )
            
            # End handle
            self.create_line(x2, 0, x2, h, fill=self.handle_color, width=2)
            self.create_polygon(
                x2, 0, x2 - 10, 0, x2, 15,
                fill=self.handle_color, outline=''
            )
        
        # Draw time markers
        self._draw_time_markers()
    
    def _draw_time_markers(self):
        """Draw time markers on the waveform."""
        if self.duration <= 0:
            return
        
        w = self.winfo_width()
        h = self.winfo_height()
        
        if self.duration < 60:
            interval = 10
        elif self.duration < 300:
            interval = 30
        else:
            interval = 60
        
        for t in range(0, int(self.duration) + 1, interval):
            x = self._time_to_x(t)
            self.create_line(x, h - 5, x, h, fill=self.text_color, width=1)
            
            minutes = t // 60
            seconds = t % 60
            label = f"{minutes}:{seconds:02d}"
            self.create_text(
                x, h - 12,
                text=label,
                fill=self.text_color,
                font=('Segoe UI', 8),
                anchor='s'
            )
    
    def _on_click(self, event):
        """Handle mouse click."""
        if self.waveform_data is None:
            return
        
        x = event.x
        time = self._x_to_time(x)
        
        start_x = self._time_to_x(self.selection_start)
        end_x = self._time_to_x(self.selection_end)
        
        if abs(x - start_x) < 10:
            self.dragging = 'start'
        elif abs(x - end_x) < 10:
            self.dragging = 'end'
        else:
            self.selection_start = time
            self.selection_end = time
            self.has_selection = True
            self.dragging = 'end'
        
        self._draw()
    
    def _on_drag(self, event):
        """Handle mouse drag."""
        if not self.dragging or self.waveform_data is None:
            return
        
        time = self._x_to_time(event.x)
        time = max(0, min(time, self.duration))
        
        if self.dragging == 'start':
            self.selection_start = min(time, self.selection_end - 0.1)
        elif self.dragging == 'end':
            self.selection_end = max(time, self.selection_start + 0.1)
        
        self._draw()
    
    def _on_release(self, event):
        """Handle mouse release."""
        self.dragging = None
        if self.selection_start > self.selection_end:
            self.selection_start, self.selection_end = self.selection_end, self.selection_start
    
    def _on_resize(self, event):
        """Handle resize."""
        self._draw()


class SettingsPanel(ctk.CTkScrollableFrame):
    """Advanced settings panel with scrolling support."""
    
    def __init__(self, master, **kwargs):
        super().__init__(master, **kwargs)
        
        self.configure(fg_color='#1e1e2e')
        
        # Title
        title = ctk.CTkLabel(
            self,
            text="⚙️ Advanced Settings",
            font=ctk.CTkFont(size=14, weight="bold")
        )
        title.pack(pady=(10, 15), padx=10, anchor='w')
        
        # Settings container
        settings_frame = ctk.CTkFrame(self, fg_color='transparent')
        settings_frame.pack(fill='x', padx=10, pady=5)
        
        # Noise Reduction
        self._create_slider(settings_frame, "Noise Reduction", "noise_reduction", 0.0, 1.0, 0.75, row=0)
        
        # Voice Boost
        self._create_slider(settings_frame, "Voice Clarity Boost (dB)", "voice_boost", 0.0, 10.0, 4.0, row=1)
        
        # Volume Boost
        self._create_slider(settings_frame, "Volume Boost (dB)", "volume_boost", 0.0, 12.0, 6.0, row=2)
        
        # Compression Ratio
        self._create_slider(settings_frame, "Compression Ratio", "compression", 1.0, 10.0, 4.0, row=3)
        
        # Target Loudness
        self._create_slider(settings_frame, "Target Loudness (dB)", "loudness", -24.0, -6.0, -12.0, row=4)
        
        # De-essing checkbox
        self.deess_var = ctk.BooleanVar(value=True)
        deess_check = ctk.CTkCheckBox(
            settings_frame,
            text="Enable De-essing (reduce harsh 's' sounds)",
            variable=self.deess_var
        )
        deess_check.grid(row=5, column=0, columnspan=3, sticky='w', pady=(15, 5))
        
        # Compression checkbox
        self.compression_enabled_var = ctk.BooleanVar(value=True)
        comp_check = ctk.CTkCheckBox(
            settings_frame,
            text="Enable Dynamic Compression",
            variable=self.compression_enabled_var
        )
        comp_check.grid(row=6, column=0, columnspan=3, sticky='w', pady=5)
    
    def _create_slider(self, parent, label: str, attr: str, 
                       min_val: float, max_val: float, default: float, row: int):
        """Create a labeled slider."""
        lbl = ctk.CTkLabel(parent, text=label, anchor='w')
        lbl.grid(row=row, column=0, sticky='w', pady=5)
        
        value_var = ctk.StringVar(value=f"{default:.1f}")
        value_lbl = ctk.CTkLabel(parent, textvariable=value_var, width=50)
        value_lbl.grid(row=row, column=2, padx=(10, 0))
        
        slider = ctk.CTkSlider(
            parent,
            from_=min_val,
            to=max_val,
            number_of_steps=100,
            command=lambda v: value_var.set(f"{v:.1f}")
        )
        slider.set(default)
        slider.grid(row=row, column=1, sticky='ew', padx=10, pady=5)
        
        setattr(self, f"{attr}_slider", slider)
        setattr(self, f"{attr}_var", value_var)
        
        parent.columnconfigure(1, weight=1)
    
    def get_settings(self) -> EnhancementSettings:
        """Get current settings as EnhancementSettings object."""
        return EnhancementSettings(
            noise_reduction_strength=self.noise_reduction_slider.get(),
            voice_boost_db=self.voice_boost_slider.get(),
            volume_gain_db=self.volume_boost_slider.get(),
            compression_ratio=self.compression_slider.get(),
            compression_enabled=self.compression_enabled_var.get(),
            target_loudness_db=self.loudness_slider.get(),
            deess_enabled=self.deess_var.get()
        )
    
    def set_preset(self, preset: str):
        """Apply a preset."""
        if preset == "gentle":
            settings = EnhancementSettings.preset_gentle()
        elif preset == "aggressive":
            settings = EnhancementSettings.preset_aggressive()
        else:
            settings = EnhancementSettings.preset_standard()
        
        self.noise_reduction_slider.set(settings.noise_reduction_strength)
        self.voice_boost_slider.set(settings.voice_boost_db)
        self.volume_boost_slider.set(settings.volume_gain_db)
        self.compression_slider.set(settings.compression_ratio)
        self.loudness_slider.set(settings.target_loudness_db)
        self.deess_var.set(settings.deess_enabled)
        self.compression_enabled_var.set(settings.compression_enabled)


class AcoustixTunerApp(ctk.CTk):
    """Main application window."""
    
    def __init__(self):
        ctk.set_appearance_mode("dark")
        ctk.set_default_color_theme("blue")
        super().__init__()
        
        self.title("🎧 Acoustix Tuner - Audio Enhancement")
        self.geometry("900x700")
        self.minsize(800, 600)
        
        # State
        self.input_file: Optional[str] = None
        self.output_file: Optional[str] = None
        self.processor: Optional[AudioProcessor] = None
        self.processing_thread: Optional[threading.Thread] = None
        self.audio_data: Optional[np.ndarray] = None
        self.sample_rate: int = 44100
        self.duration: float = 0.0
        
        # Check FFmpeg
        if not check_ffmpeg():
            self.after(100, self._show_ffmpeg_warning)
        
        self._create_ui()
    
    def _show_ffmpeg_warning(self):
        """Show FFmpeg installation warning."""
        messagebox.showwarning(
            "FFmpeg Required",
            "FFmpeg is not installed or not in PATH.\n\n"
            "Please install FFmpeg to use this application:\n"
            "1. Download from https://ffmpeg.org/download.html\n"
            "2. Add to system PATH\n"
            "3. Restart this application"
        )
    
    def _create_ui(self):
        """Create the user interface."""
        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(2, weight=1)
        
        # === Header ===
        header = ctk.CTkFrame(self, fg_color='#1e1e2e', corner_radius=0)
        header.grid(row=0, column=0, sticky='ew')
        
        title_label = ctk.CTkLabel(
            header,
            text="🎧 Acoustix Tuner",
            font=ctk.CTkFont(size=24, weight="bold")
        )
        title_label.pack(pady=15)
        
        subtitle = ctk.CTkLabel(
            header,
            text="Professional audio enhancement for lectures, podcasts, and presentations",
            font=ctk.CTkFont(size=12),
            text_color='#888888'
        )
        subtitle.pack(pady=(0, 15))
        
        # === File Selection ===
        file_frame = ctk.CTkFrame(self)
        file_frame.grid(row=1, column=0, sticky='ew', padx=20, pady=10)
        file_frame.grid_columnconfigure(1, weight=1)
        
        ctk.CTkLabel(file_frame, text="Input Video:", width=100, anchor='w').grid(row=0, column=0, padx=10, pady=10)
        self.input_entry = ctk.CTkEntry(file_frame, placeholder_text="Select a video file...")
        self.input_entry.grid(row=0, column=1, sticky='ew', padx=5, pady=10)
        
        browse_btn = ctk.CTkButton(file_frame, text="Browse", width=80, command=self._browse_input)
        browse_btn.grid(row=0, column=2, padx=10, pady=10)
        
        ctk.CTkLabel(file_frame, text="Output Video:", width=100, anchor='w').grid(row=1, column=0, padx=10, pady=10)
        self.output_entry = ctk.CTkEntry(file_frame, placeholder_text="Output file name...")
        self.output_entry.grid(row=1, column=1, sticky='ew', padx=5, pady=10)
        
        save_btn = ctk.CTkButton(file_frame, text="Save As", width=80, command=self._browse_output)
        save_btn.grid(row=1, column=2, padx=10, pady=10)
        
        # === Main Content ===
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
        
        waveform_label = ctk.CTkLabel(
            left_panel,
            text="📊 Audio Waveform (drag to select region)",
            font=ctk.CTkFont(size=12, weight="bold"),
            anchor='w'
        )
        waveform_label.grid(row=0, column=0, sticky='w', padx=10, pady=(10, 5))
        
        self.waveform = WaveformCanvas(left_panel, height=150)
        self.waveform.grid(row=1, column=0, sticky='nsew', padx=10, pady=5)
        
        selection_frame = ctk.CTkFrame(left_panel, fg_color='transparent')
        selection_frame.grid(row=2, column=0, sticky='ew', padx=10, pady=5)
        
        ctk.CTkLabel(selection_frame, text="Selection:").pack(side='left')
        self.selection_label = ctk.CTkLabel(selection_frame, text="Full video", text_color='#4a90d9')
        self.selection_label.pack(side='left', padx=10)
        
        reset_btn = ctk.CTkButton(selection_frame, text="Reset Selection", width=100, command=self._reset_selection)
        reset_btn.pack(side='right')
        
        # Preset buttons
        preset_frame = ctk.CTkFrame(left_panel, fg_color='transparent')
        preset_frame.grid(row=3, column=0, sticky='ew', padx=10, pady=10)
        
        ctk.CTkLabel(preset_frame, text="Quick Presets:").pack(side='left', padx=(0, 10))
        
        for preset_name, preset_label in [
            ("gentle", "🌿 Gentle"),
            ("standard", "⚖️ Standard"),
            ("aggressive", "💪 Aggressive")
        ]:
            btn = ctk.CTkButton(
                preset_frame, text=preset_label, width=100,
                command=lambda p=preset_name: self._apply_preset(p)
            )
            btn.pack(side='left', padx=5)
        
        # Right panel
        right_panel = ctk.CTkFrame(content)
        right_panel.grid(row=0, column=1, sticky='nsew')
        right_panel.grid_rowconfigure(0, weight=1)
        right_panel.grid_columnconfigure(0, weight=1)
        
        self.settings_panel = SettingsPanel(right_panel)
        self.settings_panel.pack(fill='both', expand=True, padx=5, pady=5)
        
        # === Bottom ===
        bottom_frame = ctk.CTkFrame(self)
        bottom_frame.grid(row=3, column=0, sticky='ew', padx=20, pady=20)
        bottom_frame.grid_columnconfigure(0, weight=1)
        
        progress_frame = ctk.CTkFrame(bottom_frame, fg_color='transparent')
        progress_frame.grid(row=0, column=0, sticky='ew', pady=(0, 10))
        progress_frame.grid_columnconfigure(0, weight=1)
        
        self.status_label = ctk.CTkLabel(progress_frame, text="Ready - Select a video file to begin", anchor='w')
        self.status_label.grid(row=0, column=0, sticky='w')
        
        self.progress_bar = ctk.CTkProgressBar(progress_frame)
        self.progress_bar.grid(row=1, column=0, sticky='ew', pady=5)
        self.progress_bar.set(0)
        
        # === Stages Panel ===
        self.stages_frame = ctk.CTkFrame(progress_frame, fg_color='transparent')
        self.stages_frame.grid(row=2, column=0, sticky='ew', pady=(5, 0))
        
        self.STAGES = [
            ("extract", "📤 Extract"),
            ("noise", "🔇 Denoise"),
            ("echo", "🔊 De-echo"),
            ("voice", "🎤 Voice"),
            ("smooth", "✨ Smooth"),
            ("compress", "📊 Compress"),
            ("normalize", "🔊 Normalize"),
            ("merge", "🎬 Merge"),
        ]
        
        self.stage_labels = {}
        for i, (stage_id, stage_name) in enumerate(self.STAGES):
            lbl = ctk.CTkLabel(
                self.stages_frame, 
                text=f"○ {stage_name}",
                font=ctk.CTkFont(size=11),
                text_color='#555555'  # Dull/gray initially
            )
            lbl.grid(row=0, column=i, padx=8, pady=2)
            self.stage_labels[stage_id] = lbl
        
        button_frame = ctk.CTkFrame(bottom_frame, fg_color='transparent')
        button_frame.grid(row=1, column=0, sticky='e')
        
        self.cancel_btn = ctk.CTkButton(
            button_frame, text="Cancel", width=100,
            fg_color='#c0392b', hover_color='#e74c3c',
            state='disabled', command=self._cancel_processing
        )
        self.cancel_btn.pack(side='left', padx=5)
        
        self.process_btn = ctk.CTkButton(
            button_frame, text="🚀 Enhance Audio", width=150, height=40,
            font=ctk.CTkFont(size=14, weight="bold"),
            command=self._start_processing
        )
        self.process_btn.pack(side='left', padx=5)
    
    def _browse_input(self):
        """Browse for input video file."""
        filetypes = [
            ("Video files", "*.mp4 *.mkv *.avi *.mov *.webm"),
            ("MP4 files", "*.mp4"),
            ("All files", "*.*")
        ]
        
        filepath = filedialog.askopenfilename(title="Select Video File", filetypes=filetypes)
        
        if filepath:
            self.input_file = filepath
            self.input_entry.delete(0, 'end')
            self.input_entry.insert(0, filepath)
            
            input_path = Path(filepath)
            output_name = f"{input_path.stem}_enhanced{input_path.suffix}"
            output_path = input_path.parent / output_name
            
            self.output_entry.delete(0, 'end')
            self.output_entry.insert(0, str(output_path))
            self.output_file = str(output_path)
            
            self._load_audio_preview(filepath)
    
    def _browse_output(self):
        """Browse for output location."""
        filetypes = [("MP4 files", "*.mp4"), ("All files", "*.*")]
        filepath = filedialog.asksaveasfilename(
            title="Save Enhanced Video As",
            filetypes=filetypes,
            defaultextension=".mp4"
        )
        
        if filepath:
            self.output_file = filepath
            self.output_entry.delete(0, 'end')
            self.output_entry.insert(0, filepath)
    
    def _load_audio_preview(self, video_path: str):
        """Load audio from video for waveform preview."""
        self.status_label.configure(text="Loading audio preview...")
        self.progress_bar.set(0)
        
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
                    
            except Exception as e:
                load_error = str(e)
                self.after(0, lambda err=load_error: self._on_load_error(err))
        
        threading.Thread(target=load_thread, daemon=True).start()
    
    def _on_audio_loaded(self, audio: np.ndarray, sample_rate: int):
        """Called when audio is loaded."""
        self.waveform.load_waveform(audio, sample_rate, self.duration)
        self._update_selection_label()
        
        duration_str = self._format_time(self.duration)
        self.status_label.configure(text=f"Ready - Duration: {duration_str}")
        self.progress_bar.set(0)
    
    def _on_load_error(self, error: str):
        """Called when audio loading fails."""
        self.status_label.configure(text=f"Error loading audio: {error}")
        self.waveform.clear()
    
    def _format_time(self, seconds: float) -> str:
        """Format seconds as MM:SS."""
        minutes = int(seconds // 60)
        secs = int(seconds % 60)
        return f"{minutes}:{secs:02d}"
    
    def _update_selection_label(self):
        """Update the selection info label."""
        start, end = self.waveform.get_selection()
        
        if not self.waveform.has_selection:
            self.selection_label.configure(text="Full video")
        else:
            start_str = self._format_time(start)
            end_str = self._format_time(end)
            duration = end - start
            dur_str = self._format_time(duration)
            self.selection_label.configure(text=f"{start_str} → {end_str} ({dur_str})")
    
    def _reset_selection(self):
        """Reset to full video selection."""
        self.waveform.has_selection = False
        self.waveform.selection_start = 0
        self.waveform.selection_end = self.duration
        self.waveform._draw()
        self._update_selection_label()
    
    def _apply_preset(self, preset: str):
        """Apply a preset to settings."""
        self.settings_panel.set_preset(preset)
        self.status_label.configure(text=f"Applied {preset} preset")
    
    def _start_processing(self):
        """Start the enhancement process."""
        input_path = self.input_entry.get().strip()
        output_path = self.output_entry.get().strip()
        
        if not input_path:
            messagebox.showerror("Error", "Please select an input video file.")
            return
        
        if not os.path.exists(input_path):
            messagebox.showerror("Error", "Input file does not exist.")
            return
        
        if not output_path:
            messagebox.showerror("Error", "Please specify an output file.")
            return
        
        if os.path.exists(output_path):
            if not messagebox.askyesno("Confirm", f"Output file already exists:\n{output_path}\n\nOverwrite?"):
                return
        
        settings = self.settings_panel.get_settings()
        start_time, end_time = self.waveform.get_selection()
        use_selection = self.waveform.has_selection
        
        self.process_btn.configure(state='disabled')
        self.cancel_btn.configure(state='normal')
        self._reset_stages()  # Reset stage indicators
        
        self.processor = AudioProcessor(settings)
        
        def process_thread():
            try:
                if use_selection:
                    self.processor.process_video(
                        input_path, output_path,
                        progress_callback=self._on_progress,
                        start_time=start_time,
                        end_time=end_time
                    )
                else:
                    self.processor.process_video(
                        input_path, output_path,
                        progress_callback=self._on_progress
                    )
                
                self.after(0, self._on_complete)
                
            except ProcessingCancelled:
                self.after(0, lambda: self._on_cancelled())
            except FFmpegNotFound as e:
                ffmpeg_error = str(e)
                self.after(0, lambda err=ffmpeg_error: self._on_error(err))
            except Exception as e:
                error_msg = str(e)
                self.after(0, lambda msg=error_msg: self._on_error(msg))
        
        self.processing_thread = threading.Thread(target=process_thread, daemon=True)
        self.processing_thread.start()
    
    def _on_progress(self, progress: float, stage: str):
        """Progress callback from processor."""
        self.after(0, lambda p=progress, s=stage: self._update_progress(s, p))
    
    def _update_progress(self, stage: str, progress: float):
        """Update progress UI."""
        self.status_label.configure(text=stage)
        self.progress_bar.set(progress / 100.0)  # Convert 0-100 to 0-1
        
        # Update stage indicators
        stage_map = {
            "Extracting audio...": "extract",
            "Trimming video...": "extract",
            "Loading audio...": "extract",
            "Reducing noise...": "noise",
            "Removing echo...": "echo",
            "Enhancing voice...": "voice",
            "Smoothing harshness...": "smooth",
            "Reducing sibilance...": "smooth",
            "Balancing dynamics...": "compress",
            "Final polish...": "compress",
            "Normalizing volume...": "normalize",
            "Saving audio...": "merge",
            "Creating video...": "merge",
            "Complete!": "done",
        }
        
        current_stage_id = stage_map.get(stage, None)
        
        # Find index of current stage
        stage_ids = [s[0] for s in self.STAGES]
        current_idx = stage_ids.index(current_stage_id) if current_stage_id in stage_ids else -1
        
        for i, (stage_id, stage_name) in enumerate(self.STAGES):
            lbl = self.stage_labels[stage_id]
            if i < current_idx:
                # Completed - green with checkmark
                lbl.configure(text=f"✓ {stage_name}", text_color='#4CAF50')
            elif i == current_idx:
                # In progress - blue with spinner
                lbl.configure(text=f"⏳ {stage_name}", text_color='#4a90d9')
            else:
                # Pending - gray with circle
                lbl.configure(text=f"○ {stage_name}", text_color='#555555')
        
        # If complete, mark all as done
        if current_stage_id == "done":
            for stage_id, stage_name in self.STAGES:
                self.stage_labels[stage_id].configure(text=f"✓ {stage_name}", text_color='#4CAF50')
    
    def _reset_stages(self):
        """Reset all stage indicators to initial state."""
        for stage_id, stage_name in self.STAGES:
            self.stage_labels[stage_id].configure(text=f"○ {stage_name}", text_color='#555555')
    
    def _cancel_processing(self):
        """Cancel ongoing processing."""
        if self.processor:
            self.processor.cancel()
            self.status_label.configure(text="Cancelling...")
    
    def _on_complete(self):
        """Called when processing completes."""
        self.process_btn.configure(state='normal')
        self.cancel_btn.configure(state='disabled')
        self.progress_bar.set(1.0)
        self.status_label.configure(text="✅ Enhancement complete!")
        
        output_path = self.output_entry.get().strip()
        if messagebox.askyesno("Complete", f"Audio enhancement complete!\n\nOutput: {output_path}\n\nOpen containing folder?"):
            folder = os.path.dirname(output_path)
            os.startfile(folder) if os.name == 'nt' else os.system(f'open "{folder}"')
    
    def _on_cancelled(self):
        """Called when processing is cancelled."""
        self.process_btn.configure(state='normal')
        self.cancel_btn.configure(state='disabled')
        self.progress_bar.set(0)
        self.status_label.configure(text="Processing cancelled")
        self._reset_stages()
    
    def _on_error(self, error: str):
        """Called when processing fails."""
        self.process_btn.configure(state='normal')
        self.cancel_btn.configure(state='disabled')
        self.progress_bar.set(0)
        self.status_label.configure(text=f"Error: {error}")
        messagebox.showerror("Processing Error", f"An error occurred:\n\n{error}")


def main():
    """
    Run the GUI application.
    
    Opens the Class Video Maker. ``--enhancer`` opens the audio enhancement tool.
    """
    if "--enhancer" in sys.argv[1:]:
        enhancer_main()
    else:
        from .class_video_gui import main as class_video_main
        class_video_main()


def enhancer_main():
    """Run the audio enhancement tool (waveform, presets and settings)."""
    app = AcoustixTunerApp()
    app.mainloop()


if __name__ == "__main__":
    main()
