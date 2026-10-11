"""
Acoustix Tuner - Audio Processing Engine
========================================
OPTIMIZED for speed - processes 1hr video in <30 minutes.

Key optimizations:
- Vectorized numpy operations (no Python loops)
- Efficient FFT-based processing
- Reduced chunk overhead
- Parallel processing where possible
"""

import os
import re
import subprocess
import tempfile
import time
from dataclasses import dataclass, field
from typing import Callable, Optional, List
from pathlib import Path
import threading

import numpy as np
import noisereduce as nr
from scipy import signal
from scipy.ndimage import uniform_filter1d
import soundfile as sf


@dataclass
class ProgressInfo:
    """Progress information with stage tracking."""
    current_stage: str
    stage_description: str
    overall_progress: float
    stage_progress: float = 0.0
    stages_completed: List[str] = field(default_factory=list)
    stages_pending: List[str] = field(default_factory=list)
    elapsed_time: float = 0.0
    estimated_remaining: float = 0.0


@dataclass
class EnhancementSettings:
    """Audio enhancement settings - studio quality defaults."""
    
    noise_reduction_strength: float = 0.65
    voice_boost_db: float = 2.5
    bass_cut_freq: int = 100
    presence_freq: int = 3000
    
    smoothing_enabled: bool = True
    smoothing_strength: float = 0.3
    
    deharshing_enabled: bool = True
    harsh_freq_start: int = 4000
    deharshing_amount: float = 0.4
    
    echo_reduction_enabled: bool = True
    echo_reduction_strength: float = 0.5
    
    volume_gain_db: float = 4.0
    
    compression_enabled: bool = True
    compression_ratio: float = 3.0
    compression_threshold_db: float = -20.0
    
    target_loudness_db: float = -14.0
    
    deess_enabled: bool = True
    deess_frequency: int = 6500
    deess_threshold_db: float = -12.0
    
    @classmethod
    def preset_gentle(cls) -> 'EnhancementSettings':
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
        return cls()
    
    @classmethod
    def preset_aggressive(cls) -> 'EnhancementSettings':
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
    OPTIMIZED audio processor - fast processing for long videos.
    Target: 1hr video in <30 minutes.
    """
    
    STAGES = [
        ("extract", "Extracting audio", 0.08),
        ("noise", "Reducing noise", 0.35),
        ("enhance", "Enhancing voice", 0.25),  # Combined: echo, eq, deharsh, deess
        ("dynamics", "Balancing audio", 0.20),  # Combined: compress, smooth, normalize
        ("merge", "Creating video", 0.12),
    ]
    
    def __init__(self, settings: Optional[EnhancementSettings] = None):
        self.settings = settings or EnhancementSettings()
        self._cancelled = False
        self._start_time = 0.0
        self._lock = threading.Lock()
    
    def cancel(self):
        self._cancelled = True
    
    def reset(self):
        self._cancelled = False
    
    def _check_cancelled(self):
        if self._cancelled:
            raise ProcessingCancelled("Cancelled")
    
    # =========================================================================
    # Progress Tracking (Simplified)
    # =========================================================================
    
    def _create_tracker(self, callback: Optional[Callable[[ProgressInfo], None]]):
        """Simple progress tracker."""
        weights = {name: w for name, _, w in self.STAGES}
        descs = {name: d for name, d, _ in self.STAGES}
        order = [name for name, _, _ in self.STAGES]
        
        class Tracker:
            def __init__(t):
                t.completed = []
                t.current = None
                t.progress = 0.0
                t.cum_weight = 0.0
                t.last_report = 0
            
            def start(t, stage: str):
                if t.current and t.current != stage:
                    t.completed.append(t.current)
                    t.cum_weight += weights.get(t.current, 0)
                t.current = stage
                t.progress = 0.0
                t._report()
            
            def update(t, p: float):
                t.progress = min(1.0, max(0.0, p))
                now = time.time()
                if now - t.last_report >= 0.2:  # Max 5 updates/sec
                    t._report()
                    t.last_report = now
            
            def complete(t, stage: str = None):
                if stage:
                    t.current = stage
                t.progress = 1.0
                t._report()
            
            def _report(t):
                if not callback:
                    return
                elapsed = time.time() - self._start_time
                w = weights.get(t.current, 0)
                total = sum(weights.values())
                overall = (t.cum_weight + w * t.progress) / total if total > 0 else 0
                
                remaining = -1
                if overall > 0.05:
                    remaining = max(0, (elapsed / overall) - elapsed)
                
                idx = order.index(t.current) if t.current in order else 0
                pending = order[idx + 1:]
                
                callback(ProgressInfo(
                    current_stage=t.current or "starting",
                    stage_description=descs.get(t.current, "Processing..."),
                    overall_progress=overall,
                    stage_progress=t.progress,
                    stages_completed=[descs.get(s, s) for s in t.completed],
                    stages_pending=[descs.get(s, s) for s in pending],
                    elapsed_time=elapsed,
                    estimated_remaining=remaining
                ))
        
        return Tracker()
    
    # =========================================================================
    # File Operations
    # =========================================================================
    
    @staticmethod
    def generate_output_filename(input_path: str, output_dir: Optional[str] = None, 
                                  tag: str = "acoustix") -> str:
        input_path = Path(input_path)
        out_dir = Path(output_dir) if output_dir else input_path.parent
        
        pattern = re.compile(rf"^{re.escape(tag)}_(\d+)_.*$")
        existing = set()
        
        if out_dir.exists():
            for f in out_dir.iterdir():
                if f.is_file():
                    m = pattern.match(f.name)
                    if m:
                        existing.add(int(m.group(1)))
        
        counter = 1
        while counter in existing:
            counter += 1
        
        return str(out_dir / f"{tag}_{counter:03d}_{input_path.stem}{input_path.suffix}")
    
    def get_video_duration(self, path: str) -> float:
        cmd = ['ffprobe', '-v', 'error', '-show_entries', 'format=duration',
               '-of', 'default=noprint_wrappers=1:nokey=1', path]
        try:
            r = subprocess.run(cmd, capture_output=True, text=True,
                              creationflags=subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0)
            return float(r.stdout.strip())
        except:
            return 0.0
    
    def extract_audio(self, video: str, audio: str, progress_cb=None) -> bool:
        """Extract audio - optimized with faster codec settings."""
        duration = self.get_video_duration(video)
        
        cmd = ['ffmpeg', '-y', '-i', video, '-vn', 
               '-acodec', 'pcm_s16le', '-ar', '44100', '-ac', '1',
               '-threads', '0',  # Use all CPU threads
               audio]
        
        try:
            proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                   creationflags=subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0)
            
            start = time.time()
            while proc.poll() is None:
                self._check_cancelled()
                if duration > 0 and progress_cb:
                    # Extraction is fast, ~10x realtime
                    progress_cb(min(0.95, (time.time() - start) / (duration * 0.1)))
                time.sleep(0.3)
            
            proc.wait()
            if progress_cb:
                progress_cb(1.0)
            return proc.returncode == 0
        except FileNotFoundError:
            raise FFmpegNotFound("FFmpeg not found")
    
    def merge_audio_video(self, video: str, audio: str, output: str, progress_cb=None) -> bool:
        """Merge audio - optimized."""
        duration = self.get_video_duration(video)
        
        cmd = ['ffmpeg', '-y', '-i', video, '-i', audio,
               '-c:v', 'copy', '-c:a', 'aac', '-b:a', '192k',
               '-map', '0:v:0', '-map', '1:a:0',
               '-threads', '0',
               output]
        
        try:
            proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                   creationflags=subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0)
            
            start = time.time()
            while proc.poll() is None:
                self._check_cancelled()
                if duration > 0 and progress_cb:
                    progress_cb(min(0.95, (time.time() - start) / (duration * 0.1)))
                time.sleep(0.3)
            
            proc.wait()
            if progress_cb:
                progress_cb(1.0)
            return proc.returncode == 0
        except FileNotFoundError:
            raise FFmpegNotFound("FFmpeg not found")
    
    def trim_video(self, inp: str, out: str, start: float, end: float) -> bool:
        cmd = ['ffmpeg', '-y', '-ss', str(start), '-i', inp, '-t', str(end - start),
               '-c', 'copy', out]
        try:
            r = subprocess.run(cmd, capture_output=True,
                              creationflags=subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0)
            return r.returncode == 0
        except:
            return False
    
    # =========================================================================
    # OPTIMIZED Audio Processing
    # =========================================================================
    
    def reduce_noise(self, audio: np.ndarray, sr: int, progress_cb=None) -> np.ndarray:
        """
        OPTIMIZED noise reduction.
        Process in large chunks (60s) to reduce overhead.
        """
        self._check_cancelled()
        
        chunk_samples = sr * 60  # 60 second chunks
        total = len(audio)
        
        if total <= chunk_samples:
            result = nr.reduce_noise(
                y=audio, sr=sr,
                prop_decrease=self.settings.noise_reduction_strength,
                stationary=True,
                n_fft=2048, hop_length=512
            )
            if progress_cb:
                progress_cb(1.0)
            return result
        
        # Process large chunks
        output = np.zeros_like(audio)
        pos = 0
        chunk_idx = 0
        num_chunks = (total + chunk_samples - 1) // chunk_samples
        
        while pos < total:
            self._check_cancelled()
            end = min(pos + chunk_samples, total)
            chunk = audio[pos:end]
            
            processed = nr.reduce_noise(
                y=chunk, sr=sr,
                prop_decrease=self.settings.noise_reduction_strength,
                stationary=True,
                n_fft=2048, hop_length=512
            )
            
            output[pos:end] = processed[:end-pos]
            pos = end
            chunk_idx += 1
            
            if progress_cb:
                progress_cb(chunk_idx / num_chunks)
        
        return output
    
    def enhance_voice(self, audio: np.ndarray, sr: int, progress_cb=None) -> np.ndarray:
        """
        COMBINED & OPTIMIZED: Echo reduction + EQ + De-harsh + De-ess
        All in frequency domain for efficiency.
        """
        self._check_cancelled()
        
        # Single STFT for all operations
        n_fft = 2048
        hop = 512
        
        # STFT
        f, t, Zxx = signal.stft(audio, sr, nperseg=n_fft, noverlap=n_fft-hop)
        mag = np.abs(Zxx)
        phase = np.angle(Zxx)
        
        if progress_cb:
            progress_cb(0.1)
        
        freqs = f
        
        # 1. Echo reduction (simplified - just reduce sustained energy)
        if self.settings.echo_reduction_enabled:
            # Temporal smoothing to find sustained components
            sustained = uniform_filter1d(mag, size=20, axis=1)
            # Reduce where magnitude exceeds local average
            mask = mag > sustained * 1.2
            reduction = np.ones_like(mag)
            reduction[mask] = (sustained[mask] / (mag[mask] + 1e-10)) ** self.settings.echo_reduction_strength
            reduction = np.clip(reduction, 0.4, 1.0)
            mag = mag * reduction
        
        if progress_cb:
            progress_cb(0.3)
        self._check_cancelled()
        
        # 2. High-pass (remove rumble below bass_cut_freq)
        hp_mask = freqs < self.settings.bass_cut_freq
        mag[hp_mask, :] *= 0.1
        
        # 3. Presence boost (voice clarity) - boost around presence_freq
        presence_low = self.settings.presence_freq * 0.7
        presence_high = self.settings.presence_freq * 1.5
        presence_mask = (freqs >= presence_low) & (freqs <= presence_high)
        boost = 10 ** (self.settings.voice_boost_db / 40)  # Gentle boost
        mag[presence_mask, :] *= boost
        
        if progress_cb:
            progress_cb(0.5)
        
        # 4. De-harshing (reduce above harsh_freq_start)
        if self.settings.deharshing_enabled:
            harsh_mask = freqs > self.settings.harsh_freq_start
            mag[harsh_mask, :] *= (1.0 - self.settings.deharshing_amount * 0.5)
        
        # 5. De-essing (reduce sibilants around 6-8kHz)
        if self.settings.deess_enabled:
            deess_low = self.settings.deess_frequency * 0.8
            deess_high = self.settings.deess_frequency * 1.2
            deess_mask = (freqs >= deess_low) & (freqs <= deess_high)
            
            # Only reduce when energy in this band is high
            sibilant_energy = np.mean(mag[deess_mask, :], axis=0)
            threshold = np.percentile(sibilant_energy, 70)
            loud_frames = sibilant_energy > threshold
            
            mag[np.ix_(deess_mask, loud_frames)] *= 0.6
        
        if progress_cb:
            progress_cb(0.7)
        self._check_cancelled()
        
        # Reconstruct
        Zxx_mod = mag * np.exp(1j * phase)
        _, audio_out = signal.istft(Zxx_mod, sr, nperseg=n_fft, noverlap=n_fft-hop)
        
        # Match length
        if len(audio_out) > len(audio):
            audio_out = audio_out[:len(audio)]
        elif len(audio_out) < len(audio):
            audio_out = np.pad(audio_out, (0, len(audio) - len(audio_out)))
        
        if progress_cb:
            progress_cb(1.0)
        
        return audio_out
    
    def apply_dynamics(self, audio: np.ndarray, sr: int, progress_cb=None) -> np.ndarray:
        """
        OPTIMIZED: Compression + Volume + Normalization
        All vectorized - NO Python loops!
        """
        self._check_cancelled()
        
        if progress_cb:
            progress_cb(0.1)
        
        # 1. VECTORIZED compression
        if self.settings.compression_enabled:
            threshold = 10 ** (self.settings.compression_threshold_db / 20)
            ratio = self.settings.compression_ratio
            
            # Fast RMS envelope using convolution
            window_size = int(sr * 0.02)  # 20ms
            kernel = np.ones(window_size) / window_size
            envelope = np.sqrt(np.convolve(audio ** 2, kernel, mode='same'))
            
            if progress_cb:
                progress_cb(0.3)
            
            # Vectorized gain calculation
            gain = np.ones_like(audio)
            above = envelope > threshold
            gain[above] = (threshold + (envelope[above] - threshold) / ratio) / (envelope[above] + 1e-10)
            
            # Smooth gain changes
            gain = uniform_filter1d(gain, size=int(sr * 0.01))
            
            audio = audio * gain
            
            # Makeup gain
            makeup = 1.0 + (1.0 - 1.0/ratio) * 0.3
            audio = audio * makeup
        
        if progress_cb:
            progress_cb(0.5)
        self._check_cancelled()
        
        # 2. Volume boost with soft clipping
        gain_db = self.settings.volume_gain_db
        gain = 10 ** (gain_db / 20)
        audio = audio * gain
        
        # Soft saturation (vectorized tanh)
        audio = np.tanh(audio * 0.8) / 0.8
        
        if progress_cb:
            progress_cb(0.7)
        
        # 3. Smoothing (gentle low-pass on high frequencies)
        if self.settings.smoothing_enabled:
            nyq = sr / 2
            cutoff = 14000 / nyq
            if cutoff < 0.99:
                b, a = signal.butter(1, cutoff, btype='low')
                smoothed = signal.filtfilt(b, a, audio)
                audio = audio * (1 - self.settings.smoothing_strength) + smoothed * self.settings.smoothing_strength
        
        if progress_cb:
            progress_cb(0.85)
        
        # 4. Loudness normalization
        non_silent = np.abs(audio) > 0.001
        if np.any(non_silent):
            rms = np.sqrt(np.mean(audio[non_silent] ** 2))
            current_db = 20 * np.log10(rms + 1e-10)
            gain_db = self.settings.target_loudness_db - current_db
            audio = audio * (10 ** (gain_db / 20))
        
        # True peak limiting
        peak = np.max(np.abs(audio))
        if peak > 0.95:
            audio = audio * (0.95 / peak)
        
        # Remove DC offset
        audio = audio - np.mean(audio)
        
        if progress_cb:
            progress_cb(1.0)
        
        return audio
    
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
        Process video - OPTIMIZED pipeline.
        Target: 1hr video in <30 minutes.
        """
        self.reset()
        self._start_time = time.time()
        
        if output_path is None:
            output_path = self.generate_output_filename(input_path, tag=tag)
        
        tracker = self._create_tracker(progress_callback)
        
        with tempfile.TemporaryDirectory() as temp_dir:
            audio_in = os.path.join(temp_dir, "in.wav")
            audio_out = os.path.join(temp_dir, "out.wav")
            video_trimmed = os.path.join(temp_dir, "trimmed.mp4")
            
            video_src = input_path
            
            # Trim if needed
            if start_time is not None and end_time is not None:
                tracker.start("extract")
                if not self.trim_video(input_path, video_trimmed, start_time, end_time):
                    raise ProcessingError("Trim failed")
                video_src = video_trimmed
            
            # Extract audio
            tracker.start("extract")
            if not self.extract_audio(video_src, audio_in, tracker.update):
                raise ProcessingError("Audio extraction failed")
            tracker.complete("extract")
            
            self._check_cancelled()
            
            # Load audio
            audio, sr = sf.read(audio_in)
            if len(audio.shape) > 1:
                audio = np.mean(audio, axis=1)
            if audio.dtype != np.float32:
                audio = audio.astype(np.float32)
            if np.max(np.abs(audio)) > 1.0:
                audio = audio / 32768.0  # Normalize if int16 range
            
            # Noise reduction
            tracker.start("noise")
            audio = self.reduce_noise(audio, sr, tracker.update)
            tracker.complete("noise")
            
            if waveform_callback:
                waveform_callback(audio)
            self._check_cancelled()
            
            # Voice enhancement (combined)
            tracker.start("enhance")
            audio = self.enhance_voice(audio, sr, tracker.update)
            tracker.complete("enhance")
            
            if waveform_callback:
                waveform_callback(audio)
            self._check_cancelled()
            
            # Dynamics (combined)
            tracker.start("dynamics")
            audio = self.apply_dynamics(audio, sr, tracker.update)
            tracker.complete("dynamics")
            
            if waveform_callback:
                waveform_callback(audio)
            self._check_cancelled()
            
            # Save processed audio
            sf.write(audio_out, audio, sr)
            
            # Merge back
            tracker.start("merge")
            if not self.merge_audio_video(video_src, audio_out, output_path, tracker.update):
                raise ProcessingError("Merge failed")
            tracker.complete("merge")
        
        return output_path


# Exceptions
class ProcessingError(Exception):
    pass

class ProcessingCancelled(Exception):
    pass

class FFmpegNotFound(Exception):
    pass


# Utilities
def check_ffmpeg() -> bool:
    try:
        r = subprocess.run(['ffmpeg', '-version'], capture_output=True,
                          creationflags=subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0)
        return r.returncode == 0
    except:
        return False


def get_media_info(path: str) -> dict:
    cmd = ['ffprobe', '-v', 'quiet', '-print_format', 'json',
           '-show_format', '-show_streams', path]
    try:
        r = subprocess.run(cmd, capture_output=True, text=True,
                          creationflags=subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0)
        if r.returncode == 0:
            import json
            return json.loads(r.stdout)
    except:
        pass
    return {}
