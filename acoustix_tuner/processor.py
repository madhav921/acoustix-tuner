"""
Acoustix Tuner - Audio Processing Engine
========================================
Studio-quality audio enhancement optimized for long-form content (1-2hr videos).

Features:
- Crystal clear voice with no harshness or crackling
- Smooth, warm sound without sharp artifacts
- Echo/reverb reduction
- Fast chunked processing with continuous progress updates
- Optimized for 1080p 30-60fps videos
"""

import os
import re
import subprocess
import tempfile
import time
from dataclasses import dataclass, field
from typing import Callable, Optional, List
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import threading

import numpy as np
import noisereduce as nr
from scipy import signal
from scipy.ndimage import uniform_filter1d, median_filter
import soundfile as sf


@dataclass
class ProgressInfo:
    """Detailed progress information with stage tracking."""
    current_stage: str
    stage_description: str
    overall_progress: float  # 0.0 to 1.0
    stage_progress: float  # 0.0 to 1.0 for current stage
    stages_completed: List[str] = field(default_factory=list)
    stages_pending: List[str] = field(default_factory=list)
    elapsed_time: float = 0.0
    estimated_remaining: float = 0.0
    processing_speed: str = ""  # e.g., "2.3x realtime"


@dataclass
class EnhancementSettings:
    """Configuration for audio enhancement - tuned for studio quality."""
    
    # Noise reduction - moderate to preserve voice quality
    noise_reduction_strength: float = 0.65
    
    # Voice enhancement - gentler for smoothness
    voice_boost_db: float = 2.5
    bass_cut_freq: int = 100
    presence_freq: int = 3000
    
    # Smoothing - reduces crackling and sharpness
    smoothing_enabled: bool = True
    smoothing_strength: float = 0.3
    
    # De-harsh - reduces harsh frequencies
    deharshing_enabled: bool = True
    harsh_freq_start: int = 4000
    deharshing_amount: float = 0.4
    
    # Echo reduction
    echo_reduction_enabled: bool = True
    echo_reduction_strength: float = 0.5
    
    # Volume boost - gentler with soft saturation
    volume_gain_db: float = 4.0
    
    # Dynamics - gentler compression
    compression_enabled: bool = True
    compression_ratio: float = 3.0
    compression_threshold_db: float = -20.0
    
    # Output
    target_loudness_db: float = -14.0
    
    # De-essing - gentler
    deess_enabled: bool = True
    deess_frequency: int = 6500
    deess_threshold_db: float = -12.0
    
    @classmethod
    def preset_gentle(cls) -> 'EnhancementSettings':
        """Gentle enhancement - minimal processing, very smooth."""
        return cls(
            noise_reduction_strength=0.4,
            voice_boost_db=1.5,
            volume_gain_db=2.0,
            compression_ratio=2.0,
            compression_threshold_db=-18.0,
            target_loudness_db=-16.0,
            smoothing_strength=0.2,
            deharshing_amount=0.3,
            echo_reduction_strength=0.3,
            deess_enabled=False
        )
    
    @classmethod
    def preset_standard(cls) -> 'EnhancementSettings':
        """Standard enhancement - balanced, studio quality."""
        return cls()
    
    @classmethod
    def preset_aggressive(cls) -> 'EnhancementSettings':
        """Aggressive enhancement - maximum clarity while staying smooth."""
        return cls(
            noise_reduction_strength=0.8,
            voice_boost_db=3.5,
            volume_gain_db=6.0,
            compression_ratio=4.0,
            compression_threshold_db=-24.0,
            target_loudness_db=-12.0,
            smoothing_strength=0.4,
            deharshing_amount=0.5,
            echo_reduction_strength=0.7,
            deess_enabled=True
        )


class AudioProcessor:
    """
    Studio-quality audio enhancement processor.
    Optimized for long-form content with continuous progress updates.
    """
    
    # Processing stages with descriptions and weights
    STAGES = [
        ("extract", "Extracting audio", 0.05),
        ("noise", "Reducing noise", 0.25),
        ("echo", "Removing echo", 0.12),
        ("eq", "Voice enhancement", 0.08),
        ("deharsh", "Smoothing harshness", 0.08),
        ("deess", "Reducing sibilance", 0.07),
        ("compress", "Balancing dynamics", 0.12),
        ("smooth", "Final polish", 0.06),
        ("normalize", "Normalizing volume", 0.07),
        ("merge", "Creating video", 0.10),
    ]
    
    def __init__(self, settings: Optional[EnhancementSettings] = None):
        self.settings = settings or EnhancementSettings()
        self._cancelled = False
        self._start_time = 0.0
        self._progress_lock = threading.Lock()
        self._current_audio: Optional[np.ndarray] = None  # For waveform updates
    
    def cancel(self):
        """Cancel ongoing processing."""
        self._cancelled = True
    
    def reset(self):
        """Reset cancellation flag."""
        self._cancelled = False
        self._current_audio = None
    
    def _check_cancelled(self):
        """Raise exception if cancelled."""
        if self._cancelled:
            raise ProcessingCancelled("Processing was cancelled by user")
    
    def get_current_audio(self) -> Optional[np.ndarray]:
        """Get the current processed audio for waveform updates."""
        with self._progress_lock:
            return self._current_audio.copy() if self._current_audio is not None else None
    
    def _update_current_audio(self, audio: np.ndarray):
        """Update current audio for waveform display."""
        with self._progress_lock:
            self._current_audio = audio.copy()
    
    # =========================================================================
    # Progress Tracking
    # =========================================================================
    
    def _create_progress_tracker(self, progress_callback: Optional[Callable[[ProgressInfo], None]]):
        """Create a progress tracking context."""
        stage_weights = {name: weight for name, _, weight in self.STAGES}
        stage_descriptions = {name: desc for name, desc, _ in self.STAGES}
        stage_order = [name for name, _, _ in self.STAGES]
        
        class ProgressTracker:
            def __init__(tracker_self):
                tracker_self.completed = []
                tracker_self.current_stage = None
                tracker_self.current_stage_progress = 0.0
                tracker_self.cumulative_weight = 0.0
                tracker_self.last_update_time = 0
                tracker_self.update_interval = 0.1  # Update every 100ms minimum
            
            def start_stage(tracker_self, stage_name: str):
                if tracker_self.current_stage and tracker_self.current_stage != stage_name:
                    # Complete previous stage
                    tracker_self.completed.append(tracker_self.current_stage)
                    tracker_self.cumulative_weight += stage_weights.get(tracker_self.current_stage, 0)
                
                tracker_self.current_stage = stage_name
                tracker_self.current_stage_progress = 0.0
                tracker_self._report()
            
            def update_progress(tracker_self, progress: float):
                """Update progress within current stage (0.0 to 1.0)."""
                tracker_self.current_stage_progress = min(1.0, max(0.0, progress))
                
                # Throttle updates
                now = time.time()
                if now - tracker_self.last_update_time >= tracker_self.update_interval:
                    tracker_self._report()
                    tracker_self.last_update_time = now
            
            def complete_stage(tracker_self, stage_name: str = None):
                if stage_name:
                    tracker_self.current_stage = stage_name
                tracker_self.current_stage_progress = 1.0
                tracker_self._report()
            
            def _report(tracker_self):
                if not progress_callback:
                    return
                
                elapsed = time.time() - self._start_time
                
                # Calculate overall progress
                stage_weight = stage_weights.get(tracker_self.current_stage, 0)
                overall = (tracker_self.cumulative_weight + stage_weight * tracker_self.current_stage_progress)
                total_weight = sum(stage_weights.values())
                overall_pct = overall / total_weight if total_weight > 0 else 0
                
                # Estimate remaining time
                if overall_pct > 0.03:
                    estimated_total = elapsed / overall_pct
                    remaining = max(0, estimated_total - elapsed)
                else:
                    remaining = -1
                
                # Calculate processing speed
                speed_str = ""
                if elapsed > 2:
                    # This would need actual audio duration context
                    pass
                
                # Build pending stages list
                current_idx = stage_order.index(tracker_self.current_stage) if tracker_self.current_stage in stage_order else 0
                pending = stage_order[current_idx + 1:]
                
                info = ProgressInfo(
                    current_stage=tracker_self.current_stage or "starting",
                    stage_description=stage_descriptions.get(tracker_self.current_stage, "Initializing..."),
                    overall_progress=overall_pct,
                    stage_progress=tracker_self.current_stage_progress,
                    stages_completed=[stage_descriptions.get(s, s) for s in tracker_self.completed],
                    stages_pending=[stage_descriptions.get(s, s) for s in pending],
                    elapsed_time=elapsed,
                    estimated_remaining=remaining,
                    processing_speed=speed_str
                )
                progress_callback(info)
        
        return ProgressTracker()
    
    # =========================================================================
    # File Naming
    # =========================================================================
    
    @staticmethod
    def generate_output_filename(input_path: str, output_dir: Optional[str] = None, 
                                  tag: str = "acoustix") -> str:
        """
        Generate output filename with tag and counter.
        Format: [TAG]_[COUNTER]_originalname.mp4
        """
        input_path = Path(input_path)
        out_dir = Path(output_dir) if output_dir else input_path.parent
        
        pattern = re.compile(rf"^{re.escape(tag)}_(\d+)_.*$")
        existing_counters = set()
        
        if out_dir.exists():
            for f in out_dir.iterdir():
                if f.is_file():
                    match = pattern.match(f.name)
                    if match:
                        existing_counters.add(int(match.group(1)))
        
        counter = 1
        while counter in existing_counters:
            counter += 1
        
        new_name = f"{tag}_{counter:03d}_{input_path.stem}{input_path.suffix}"
        return str(out_dir / new_name)
    
    # =========================================================================
    # FFmpeg Operations
    # =========================================================================
    
    def get_video_duration(self, video_path: str) -> float:
        """Get video duration in seconds."""
        cmd = [
            'ffprobe', '-v', 'error',
            '-show_entries', 'format=duration',
            '-of', 'default=noprint_wrappers=1:nokey=1',
            video_path
        ]
        try:
            result = subprocess.run(
                cmd, capture_output=True, text=True,
                creationflags=subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0
            )
            return float(result.stdout.strip())
        except:
            return 0.0
    
    def extract_audio(self, video_path: str, audio_path: str, 
                      progress_callback: Optional[Callable[[float], None]] = None) -> bool:
        """Extract audio from video using FFmpeg with progress."""
        duration = self.get_video_duration(video_path)
        
        cmd = [
            'ffmpeg', '-y', '-i', video_path,
            '-vn', '-acodec', 'pcm_s16le',
            '-ar', '44100', '-ac', '1',
            audio_path
        ]
        
        try:
            # Use stderr for progress (FFmpeg outputs progress to stderr)
            process = subprocess.Popen(
                cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                creationflags=subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0
            )
            
            # Read stderr for progress updates
            last_progress_time = time.time()
            
            while process.poll() is None:
                self._check_cancelled()
                
                # Simulate progress based on time if duration known
                if duration > 0 and progress_callback:
                    elapsed = time.time() - last_progress_time
                    # Estimate extraction takes about 0.1x realtime
                    estimated_progress = min(0.95, elapsed / (duration * 0.1))
                    progress_callback(estimated_progress)
                
                time.sleep(0.5)  # Check every 500ms
            
            # Wait for completion
            process.wait()
            
            if progress_callback:
                progress_callback(1.0)
            
            return process.returncode == 0
        except FileNotFoundError:
            raise FFmpegNotFound("FFmpeg not found. Please install FFmpeg.")
    
    def merge_audio_video(self, video_path: str, audio_path: str, output_path: str,
                          progress_callback: Optional[Callable[[float], None]] = None) -> bool:
        """Merge enhanced audio back into video with progress."""
        duration = self.get_video_duration(video_path)
        
        cmd = [
            'ffmpeg', '-y',
            '-i', video_path, '-i', audio_path,
            '-c:v', 'copy', '-c:a', 'aac', '-b:a', '192k',
            '-map', '0:v:0', '-map', '1:a:0',
            output_path
        ]
        
        try:
            process = subprocess.Popen(
                cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                creationflags=subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0
            )
            
            # Read stderr for progress updates
            last_progress_time = time.time()
            
            while process.poll() is None:
                self._check_cancelled()
                
                # Simulate progress based on time
                if duration > 0 and progress_callback:
                    elapsed = time.time() - last_progress_time
                    # Estimate merge takes about 0.05x realtime (just copying video)
                    estimated_progress = min(0.95, elapsed / (duration * 0.05))
                    progress_callback(estimated_progress)
                
                time.sleep(0.5)
            
            process.wait()
            
            if progress_callback:
                progress_callback(1.0)
            
            return process.returncode == 0
        except FileNotFoundError:
            raise FFmpegNotFound("FFmpeg not found.")
    
    def trim_video(self, input_path: str, output_path: str, 
                   start_time: float, end_time: float) -> bool:
        """Trim video to specified time range."""
        duration = end_time - start_time
        cmd = [
            'ffmpeg', '-y', '-ss', str(start_time),
            '-i', input_path, '-t', str(duration),
            '-c', 'copy', output_path
        ]
        
        try:
            result = subprocess.run(
                cmd, capture_output=True, text=True,
                creationflags=subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0
            )
            return result.returncode == 0
        except:
            return False
    
    # =========================================================================
    # Audio Processing - Optimized for Long Videos
    # =========================================================================
    
    def _process_in_chunks(self, audio: np.ndarray, sample_rate: int,
                           process_func: Callable, chunk_seconds: float = 30.0,
                           progress_callback: Optional[Callable[[float], None]] = None,
                           overlap_seconds: float = 0.5) -> np.ndarray:
        """Process audio in chunks with progress updates for long files."""
        chunk_size = int(chunk_seconds * sample_rate)
        overlap_size = int(overlap_seconds * sample_rate)
        total_samples = len(audio)
        
        if total_samples <= chunk_size:
            # Short audio, process directly
            result = process_func(audio, sample_rate)
            if progress_callback:
                progress_callback(1.0)
            return result
        
        # Process in chunks
        output = np.zeros_like(audio)
        position = 0
        chunk_idx = 0
        total_chunks = (total_samples + chunk_size - overlap_size - 1) // (chunk_size - overlap_size)
        
        while position < total_samples:
            self._check_cancelled()
            
            end_pos = min(position + chunk_size, total_samples)
            chunk = audio[position:end_pos]
            
            # Process chunk
            processed_chunk = process_func(chunk, sample_rate)
            
            # Handle overlap with crossfade
            if position == 0:
                output[position:end_pos] = processed_chunk
            else:
                # Crossfade in overlap region
                fade_len = min(overlap_size, len(processed_chunk), end_pos - position)
                fade_in = np.linspace(0, 1, fade_len)
                fade_out = 1 - fade_in
                
                output[position:position + fade_len] = (
                    output[position:position + fade_len] * fade_out +
                    processed_chunk[:fade_len] * fade_in
                )
                output[position + fade_len:end_pos] = processed_chunk[fade_len:]
            
            position += chunk_size - overlap_size
            chunk_idx += 1
            
            if progress_callback:
                progress_callback(min(1.0, chunk_idx / total_chunks))
        
        return output
    
    def reduce_noise(self, audio: np.ndarray, sample_rate: int,
                     progress_callback: Optional[Callable[[float], None]] = None) -> np.ndarray:
        """Noise reduction with chunked processing for long audio."""
        self._check_cancelled()
        
        def process_chunk(chunk, sr):
            return nr.reduce_noise(
                y=chunk, sr=sr,
                prop_decrease=self.settings.noise_reduction_strength,
                stationary=True,
                n_fft=2048, hop_length=512,
                n_std_thresh_stationary=1.2,
                time_mask_smooth_ms=100,
                freq_mask_smooth_hz=200
            )
        
        return self._process_in_chunks(audio, sample_rate, process_chunk, 
                                        chunk_seconds=30.0, 
                                        progress_callback=progress_callback)
    
    def reduce_echo(self, audio: np.ndarray, sample_rate: int,
                    progress_callback: Optional[Callable[[float], None]] = None) -> np.ndarray:
        """Echo reduction with chunked processing."""
        self._check_cancelled()
        
        if not self.settings.echo_reduction_enabled:
            if progress_callback:
                progress_callback(1.0)
            return audio
        
        strength = self.settings.echo_reduction_strength
        
        def process_chunk(chunk, sr):
            n_fft = 2048
            hop_length = 512
            
            f, t, Zxx = signal.stft(chunk, sr, nperseg=n_fft, noverlap=n_fft-hop_length)
            magnitude = np.abs(Zxx)
            phase = np.angle(Zxx)
            
            dry_estimate = median_filter(magnitude, size=(1, 15))
            reverb_mask = magnitude > dry_estimate
            reduction = np.ones_like(magnitude)
            reduction[reverb_mask] = (dry_estimate[reverb_mask] / (magnitude[reverb_mask] + 1e-10)) ** strength
            reduction = np.clip(reduction, 0.3, 1.0)
            
            magnitude_reduced = magnitude * reduction
            Zxx_reduced = magnitude_reduced * np.exp(1j * phase)
            _, audio_reduced = signal.istft(Zxx_reduced, sr, nperseg=n_fft, noverlap=n_fft-hop_length)
            
            # Match length
            if len(audio_reduced) > len(chunk):
                audio_reduced = audio_reduced[:len(chunk)]
            elif len(audio_reduced) < len(chunk):
                audio_reduced = np.pad(audio_reduced, (0, len(chunk) - len(audio_reduced)))
            
            return audio_reduced
        
        return self._process_in_chunks(audio, sample_rate, process_chunk,
                                        chunk_seconds=20.0,
                                        progress_callback=progress_callback)
    
    def enhance_voice_eq(self, audio: np.ndarray, sample_rate: int) -> np.ndarray:
        """Gentle voice enhancement EQ."""
        self._check_cancelled()
        
        nyquist = sample_rate / 2
        
        # High-pass filter (remove rumble)
        hp_freq = self.settings.bass_cut_freq / nyquist
        if hp_freq < 0.99:
            b_hp, a_hp = signal.butter(3, hp_freq, btype='high')
            audio = signal.filtfilt(b_hp, a_hp, audio)
        
        # Gentle presence boost
        if self.settings.voice_boost_db > 0:
            presence_freq = self.settings.presence_freq / nyquist
            if presence_freq < 0.99:
                Q = 0.8
                gain = 10 ** (self.settings.voice_boost_db / 40)
                
                w0 = 2 * np.pi * presence_freq
                A = np.sqrt(gain)
                alpha = np.sin(w0) / (2 * Q)
                
                b0 = 1 + alpha * A
                b1 = -2 * np.cos(w0)
                b2 = 1 - alpha * A
                a0 = 1 + alpha / A
                a1 = -2 * np.cos(w0)
                a2 = 1 - alpha / A
                
                b = np.array([b0/a0, b1/a0, b2/a0])
                a = np.array([1, a1/a0, a2/a0])
                
                audio = signal.filtfilt(b, a, audio)
        
        return audio
    
    def apply_deharshing(self, audio: np.ndarray, sample_rate: int) -> np.ndarray:
        """Reduce harsh high frequencies."""
        self._check_cancelled()
        
        if not self.settings.deharshing_enabled:
            return audio
        
        nyquist = sample_rate / 2
        harsh_freq = self.settings.harsh_freq_start / nyquist
        
        if harsh_freq >= 0.99:
            return audio
        
        b_hp, a_hp = signal.butter(2, harsh_freq, btype='high')
        harsh_content = signal.filtfilt(b_hp, a_hp, audio)
        
        reduction = self.settings.deharshing_amount
        audio = audio - harsh_content * reduction
        
        return audio
    
    def apply_deessing(self, audio: np.ndarray, sample_rate: int) -> np.ndarray:
        """Gentle de-essing."""
        self._check_cancelled()
        
        if not self.settings.deess_enabled:
            return audio
        
        nyquist = sample_rate / 2
        deess_freq = self.settings.deess_frequency / nyquist
        
        if deess_freq >= 0.99:
            return audio
        
        low = max(deess_freq * 0.75, 0.01)
        high = min(deess_freq * 1.25, 0.99)
        b_bp, a_bp = signal.butter(3, [low, high], btype='band')
        sibilants = signal.filtfilt(b_bp, a_bp, audio)
        
        envelope = np.abs(sibilants)
        envelope = uniform_filter1d(envelope, size=int(sample_rate * 0.015))
        
        threshold = 10 ** (self.settings.deess_threshold_db / 20)
        
        gain_reduction = np.ones_like(audio)
        above_threshold = envelope > threshold
        gain_reduction[above_threshold] = (threshold / (envelope[above_threshold] + 1e-10)) ** 0.5
        gain_reduction = np.clip(gain_reduction, 0.5, 1.0)
        
        audio = audio - sibilants + sibilants * gain_reduction
        
        return audio
    
    def apply_compression(self, audio: np.ndarray, sample_rate: int,
                          progress_callback: Optional[Callable[[float], None]] = None) -> np.ndarray:
        """Gentle compression with progress for long files."""
        self._check_cancelled()
        
        if not self.settings.compression_enabled:
            if progress_callback:
                progress_callback(1.0)
            return audio
        
        threshold = 10 ** (self.settings.compression_threshold_db / 20)
        ratio = self.settings.compression_ratio
        
        attack_time = 0.015
        release_time = 0.15
        
        attack_coef = np.exp(-1 / (attack_time * sample_rate))
        release_coef = np.exp(-1 / (release_time * sample_rate))
        
        window_size = int(sample_rate * 0.02)
        squared = audio ** 2
        envelope = np.sqrt(uniform_filter1d(squared, size=window_size))
        
        # Smooth envelope with progress updates
        smoothed = np.zeros_like(envelope)
        smoothed[0] = envelope[0]
        
        total = len(envelope)
        update_interval = total // 20  # 20 updates
        
        for i in range(1, total):
            if envelope[i] > smoothed[i-1]:
                coef = attack_coef
            else:
                coef = release_coef
            smoothed[i] = coef * smoothed[i-1] + (1 - coef) * envelope[i]
            
            if progress_callback and i % update_interval == 0:
                progress_callback(i / total * 0.5)  # First half
        
        # Apply compression
        knee_db = 6.0
        knee = 10 ** (knee_db / 20)
        gain = np.ones_like(audio)
        
        for i in range(len(audio)):
            level = smoothed[i]
            
            if level < threshold / knee:
                gain[i] = 1.0
            elif level > threshold * knee:
                gain[i] = (threshold + (level - threshold) / ratio) / (level + 1e-10)
            else:
                t = (level - threshold / knee) / (threshold * (knee - 1/knee))
                compression = 1 + (1/ratio - 1) * t * t
                gain[i] = threshold * compression / (level + 1e-10)
                gain[i] = min(gain[i], 1.0)
            
            if progress_callback and i % update_interval == 0:
                progress_callback(0.5 + i / total * 0.5)  # Second half
        
        compressed = audio * gain
        makeup_gain = 1.0 + (1.0 - 1.0/ratio) * 0.5
        compressed = compressed * makeup_gain
        
        if progress_callback:
            progress_callback(1.0)
        
        return compressed
    
    def apply_smoothing(self, audio: np.ndarray, sample_rate: int) -> np.ndarray:
        """Final smoothing pass."""
        self._check_cancelled()
        
        if not self.settings.smoothing_enabled:
            return audio
        
        strength = self.settings.smoothing_strength
        
        nyquist = sample_rate / 2
        cutoff = 15000 / nyquist
        
        if cutoff < 0.99:
            b, a = signal.butter(1, cutoff, btype='low')
            smoothed = signal.filtfilt(b, a, audio)
            audio = audio * (1 - strength) + smoothed * strength
        
        audio = audio - np.mean(audio)
        
        return audio
    
    def apply_volume_boost(self, audio: np.ndarray) -> np.ndarray:
        """Gentle volume boost with soft saturation."""
        self._check_cancelled()
        
        gain_db = self.settings.volume_gain_db
        gain = 10 ** (gain_db / 20)
        
        boosted = audio * gain
        
        ceiling = 0.9
        boosted = np.tanh(boosted / ceiling * 0.8) * ceiling / 0.8
        
        return boosted
    
    def normalize_loudness(self, audio: np.ndarray) -> np.ndarray:
        """Normalize to target loudness."""
        self._check_cancelled()
        
        non_silent = np.abs(audio) > 0.001
        if not np.any(non_silent):
            return audio
        
        rms = np.sqrt(np.mean(audio[non_silent] ** 2))
        current_db = 20 * np.log10(rms + 1e-10)
        
        gain_db = self.settings.target_loudness_db - current_db
        gain = 10 ** (gain_db / 20)
        
        normalized = audio * gain
        
        peak = np.max(np.abs(normalized))
        ceiling = 0.95
        
        if peak > ceiling:
            normalized = normalized * (ceiling / peak)
        
        return normalized
    
    # =========================================================================
    # Main Processing Pipeline
    # =========================================================================
    
    def process_video(self, input_path: str, output_path: Optional[str] = None,
                      progress_callback: Optional[Callable[[ProgressInfo], None]] = None,
                      start_time: Optional[float] = None,
                      end_time: Optional[float] = None,
                      tag: str = "acoustix",
                      waveform_callback: Optional[Callable[[np.ndarray], None]] = None) -> str:
        """
        Process video with detailed progress tracking.
        
        Args:
            input_path: Path to input video
            output_path: Optional output path (auto-generated if not provided)
            progress_callback: Callback for progress updates
            start_time: Optional trim start time
            end_time: Optional trim end time
            tag: Output filename tag
            waveform_callback: Callback for waveform updates during processing
        
        Returns:
            Output file path
        """
        self.reset()
        self._start_time = time.time()
        
        if output_path is None:
            output_path = self.generate_output_filename(input_path, tag=tag)
        
        tracker = self._create_progress_tracker(progress_callback)
        
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_audio_in = os.path.join(temp_dir, "audio_in.wav")
            temp_audio_out = os.path.join(temp_dir, "audio_out.wav")
            temp_video = os.path.join(temp_dir, "video_trimmed.mp4")
            
            video_to_process = input_path
            
            # Trimming
            if start_time is not None and end_time is not None:
                tracker.start_stage("extract")
                if not self.trim_video(input_path, temp_video, start_time, end_time):
                    raise ProcessingError("Failed to trim video")
                video_to_process = temp_video
            
            # Extract audio
            tracker.start_stage("extract")
            
            def extract_progress(p):
                tracker.update_progress(p)
            
            if not self.extract_audio(video_to_process, temp_audio_in, extract_progress):
                raise ProcessingError("Failed to extract audio")
            tracker.complete_stage("extract")
            
            self._check_cancelled()
            
            # Load audio
            audio, sample_rate = sf.read(temp_audio_in)
            
            if len(audio.shape) > 1:
                audio = np.mean(audio, axis=1)
            
            if audio.dtype == np.int16:
                audio = audio.astype(np.float32) / 32768.0
            elif audio.dtype == np.int32:
                audio = audio.astype(np.float32) / 2147483648.0
            
            # Update initial waveform
            if waveform_callback:
                waveform_callback(audio)
            
            # Noise reduction
            tracker.start_stage("noise")
            audio = self.reduce_noise(audio, sample_rate, tracker.update_progress)
            tracker.complete_stage("noise")
            self._update_current_audio(audio)
            if waveform_callback:
                waveform_callback(audio)
            
            # Echo reduction
            tracker.start_stage("echo")
            audio = self.reduce_echo(audio, sample_rate, tracker.update_progress)
            tracker.complete_stage("echo")
            self._update_current_audio(audio)
            if waveform_callback:
                waveform_callback(audio)
            
            # EQ
            tracker.start_stage("eq")
            audio = self.enhance_voice_eq(audio, sample_rate)
            tracker.complete_stage("eq")
            
            # De-harsh
            tracker.start_stage("deharsh")
            audio = self.apply_deharshing(audio, sample_rate)
            tracker.complete_stage("deharsh")
            if waveform_callback:
                waveform_callback(audio)
            
            # De-ess
            tracker.start_stage("deess")
            audio = self.apply_deessing(audio, sample_rate)
            tracker.complete_stage("deess")
            
            # Compression
            tracker.start_stage("compress")
            audio = self.apply_compression(audio, sample_rate, tracker.update_progress)
            tracker.complete_stage("compress")
            self._update_current_audio(audio)
            if waveform_callback:
                waveform_callback(audio)
            
            # Smoothing
            tracker.start_stage("smooth")
            audio = self.apply_smoothing(audio, sample_rate)
            tracker.complete_stage("smooth")
            
            # Normalize
            tracker.start_stage("normalize")
            audio = self.apply_volume_boost(audio)
            audio = self.normalize_loudness(audio)
            tracker.complete_stage("normalize")
            self._update_current_audio(audio)
            if waveform_callback:
                waveform_callback(audio)
            
            self._check_cancelled()
            
            # Save
            sf.write(temp_audio_out, audio, sample_rate)
            
            self._check_cancelled()
            
            # Merge
            tracker.start_stage("merge")
            
            def merge_progress(p):
                tracker.update_progress(p)
            
            if not self.merge_audio_video(video_to_process, temp_audio_out, output_path, merge_progress):
                raise ProcessingError("Failed to merge audio with video")
            tracker.complete_stage("merge")
        
        return output_path


# =========================================================================
# Exceptions
# =========================================================================

class ProcessingError(Exception):
    """General processing error."""
    pass


class ProcessingCancelled(Exception):
    """Processing was cancelled by user."""
    pass


class FFmpegNotFound(Exception):
    """FFmpeg is not installed or not in PATH."""
    pass


# =========================================================================
# Utility Functions
# =========================================================================

def check_ffmpeg() -> bool:
    """Check if FFmpeg is available."""
    try:
        result = subprocess.run(
            ['ffmpeg', '-version'],
            capture_output=True,
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0
        )
        return result.returncode == 0
    except FileNotFoundError:
        return False


def get_media_info(file_path: str) -> dict:
    """Get media file information."""
    cmd = [
        'ffprobe', '-v', 'quiet',
        '-print_format', 'json',
        '-show_format', '-show_streams',
        file_path
    ]
    
    try:
        result = subprocess.run(
            cmd, capture_output=True, text=True,
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0
        )
        if result.returncode == 0:
            import json
            return json.loads(result.stdout)
    except:
        pass
    
    return {}
