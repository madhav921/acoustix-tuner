"""
Acoustix Tuner - Audio Processing Engine
========================================
Studio-quality audio enhancement with DEBUG LOGGING.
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
import sys

import numpy as np
import noisereduce as nr
from scipy import signal
from scipy.ndimage import uniform_filter1d, median_filter
import soundfile as sf


# =========================================================================
# DEBUG LOGGING - prints every 5 seconds to track progress
# =========================================================================
_process_start = 0

def log(msg: str):
    """Print debug message with timestamp."""
    elapsed = time.time() - _process_start if _process_start > 0 else 0
    print(f"[DEBUG {elapsed:7.1f}s] {msg}", flush=True)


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
    """Configuration for audio enhancement - tuned for studio quality."""
    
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
            noise_reduction_strength=0.4, voice_boost_db=1.5, volume_gain_db=2.0,
            compression_ratio=2.0, compression_threshold_db=-18.0, target_loudness_db=-16.0,
            smoothing_strength=0.2, deharshing_amount=0.3, echo_reduction_strength=0.3,
            deess_enabled=False
        )
    
    @classmethod
    def preset_standard(cls) -> 'EnhancementSettings':
        return cls()
    
    @classmethod
    def preset_aggressive(cls) -> 'EnhancementSettings':
        return cls(
            noise_reduction_strength=0.8, voice_boost_db=3.5, volume_gain_db=6.0,
            compression_ratio=4.0, compression_threshold_db=-24.0, target_loudness_db=-12.0,
            smoothing_strength=0.4, deharshing_amount=0.5, echo_reduction_strength=0.7,
            deess_enabled=True
        )


class AudioProcessor:
    """Studio-quality audio processor with debug logging."""
    
    STAGES = [
        ("extract", "Extracting audio", 0.05),
        ("noise", "Reducing noise", 0.30),
        ("echo", "Removing echo", 0.10),
        ("eq", "Enhancing voice", 0.08),
        ("deharsh", "Smoothing harshness", 0.05),
        ("deess", "Reducing sibilance", 0.05),
        ("compress", "Balancing dynamics", 0.12),
        ("smooth", "Final polish", 0.05),
        ("normalize", "Normalizing volume", 0.05),
        ("merge", "Creating video", 0.15),
    ]
    
    def __init__(self, settings: Optional[EnhancementSettings] = None):
        self.settings = settings or EnhancementSettings()
        self._cancelled = False
        self._start_time = 0.0
    
    def cancel(self):
        self._cancelled = True
        log("CANCEL requested")
    
    def reset(self):
        self._cancelled = False
    
    def _check_cancelled(self):
        if self._cancelled:
            log("Processing CANCELLED")
            raise ProcessingCancelled("Cancelled")
    
    # =========================================================================
    # Progress Tracking
    # =========================================================================
    
    def _create_tracker(self, callback: Optional[Callable[[ProgressInfo], None]]):
        weights = {n: w for n, _, w in self.STAGES}
        descs = {n: d for n, d, _ in self.STAGES}
        order = [n for n, _, _ in self.STAGES]
        processor = self
        
        class Tracker:
            def __init__(t):
                t.completed = []
                t.current = None
                t.progress = 0.0
                t.cum_weight = 0.0
            
            def start(t, stage: str):
                if t.current and t.current != stage:
                    t.completed.append(t.current)
                    t.cum_weight += weights.get(t.current, 0)
                t.current = stage
                t.progress = 0.0
                log(f"STAGE START: {stage} - {descs.get(stage, stage)}")
                t._report()
            
            def update(t, p: float):
                t.progress = min(1.0, max(0.0, p))
                t._report()
            
            def complete(t, stage: str = None):
                if stage:
                    t.current = stage
                t.progress = 1.0
                log(f"STAGE COMPLETE: {t.current}")
                t._report()
            
            def _report(t):
                if not callback:
                    return
                elapsed = time.time() - processor._start_time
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
        log(f"Getting duration of: {path}")
        cmd = ['ffprobe', '-v', 'error', '-show_entries', 'format=duration',
               '-of', 'default=noprint_wrappers=1:nokey=1', path]
        try:
            r = subprocess.run(cmd, capture_output=True, text=True,
                              creationflags=subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0)
            duration = float(r.stdout.strip())
            log(f"Duration: {duration:.1f}s ({duration/60:.1f} min)")
            return duration
        except Exception as e:
            log(f"Error getting duration: {e}")
            return 0.0
    
    def extract_audio(self, video: str, audio: str, progress_cb=None) -> bool:
        """Extract audio using FFmpeg with detailed logging."""
        log(f"EXTRACT: Input video = {video}")
        duration = self.get_video_duration(video)
        
        cmd = ['ffmpeg', '-y', '-i', video, '-vn', 
               '-acodec', 'pcm_s16le', '-ar', '44100', '-ac', '1', audio]
        
        log(f"EXTRACT: Running FFmpeg...")
        log(f"EXTRACT: Command = {' '.join(cmd)}")
        
        try:
            proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                   creationflags=subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0)
            
            start = time.time()
            last_log = start
            
            while proc.poll() is None:
                self._check_cancelled()
                
                now = time.time()
                elapsed = now - start
                
                # Log every 5 seconds
                if now - last_log >= 5:
                    if duration > 0:
                        est_progress = min(95, (elapsed / (duration * 0.1)) * 100)
                        log(f"EXTRACT: Running... {elapsed:.0f}s elapsed, ~{est_progress:.0f}% done")
                    else:
                        log(f"EXTRACT: Running... {elapsed:.0f}s elapsed")
                    last_log = now
                
                if duration > 0 and progress_cb:
                    progress_cb(min(0.95, elapsed / (duration * 0.1)))
                
                time.sleep(0.5)
            
            proc.wait()
            exit_code = proc.returncode
            
            log(f"EXTRACT: FFmpeg exited with code {exit_code}")
            
            if exit_code != 0:
                stderr = proc.stderr.read().decode('utf-8', errors='ignore')
                log(f"EXTRACT: FFmpeg STDERR:\n{stderr[:1000]}")
                return False
            
            if progress_cb:
                progress_cb(1.0)
            
            if os.path.exists(audio):
                size_mb = os.path.getsize(audio) / 1024 / 1024
                log(f"EXTRACT: Output file created: {size_mb:.1f} MB")
                return True
            else:
                log("EXTRACT: ERROR - Output file was not created!")
                return False
                
        except FileNotFoundError:
            log("EXTRACT: ERROR - FFmpeg not found!")
            raise FFmpegNotFound("FFmpeg not found")
        except Exception as e:
            log(f"EXTRACT: ERROR - {type(e).__name__}: {e}")
            raise
    
    def merge_audio_video(self, video: str, audio: str, output: str, progress_cb=None) -> bool:
        """Merge audio back into video with logging."""
        log(f"MERGE: Video = {video}")
        log(f"MERGE: Audio = {audio}")
        log(f"MERGE: Output = {output}")
        
        duration = self.get_video_duration(video)
        
        cmd = ['ffmpeg', '-y', '-i', video, '-i', audio,
               '-c:v', 'copy', '-c:a', 'aac', '-b:a', '192k',
               '-map', '0:v:0', '-map', '1:a:0', output]
        
        log(f"MERGE: Running FFmpeg...")
        
        try:
            proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                   creationflags=subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0)
            
            start = time.time()
            last_log = start
            
            while proc.poll() is None:
                self._check_cancelled()
                
                now = time.time()
                elapsed = now - start
                
                if now - last_log >= 5:
                    log(f"MERGE: Running... {elapsed:.0f}s elapsed")
                    last_log = now
                
                if duration > 0 and progress_cb:
                    progress_cb(min(0.95, elapsed / (duration * 0.1)))
                
                time.sleep(0.5)
            
            proc.wait()
            exit_code = proc.returncode
            
            log(f"MERGE: FFmpeg exited with code {exit_code}")
            
            if exit_code != 0:
                stderr = proc.stderr.read().decode('utf-8', errors='ignore')
                log(f"MERGE: FFmpeg STDERR:\n{stderr[:1000]}")
                return False
            
            if progress_cb:
                progress_cb(1.0)
            
            if os.path.exists(output):
                size_mb = os.path.getsize(output) / 1024 / 1024
                log(f"MERGE: Output file created: {size_mb:.1f} MB")
                return True
            else:
                log("MERGE: ERROR - Output file was not created!")
                return False
                
        except FileNotFoundError:
            log("MERGE: ERROR - FFmpeg not found!")
            raise FFmpegNotFound("FFmpeg not found")
        except Exception as e:
            log(f"MERGE: ERROR - {type(e).__name__}: {e}")
            raise
    
    def trim_video(self, inp: str, out: str, start: float, end: float) -> bool:
        log(f"TRIM: {start:.1f}s to {end:.1f}s")
        cmd = ['ffmpeg', '-y', '-ss', str(start), '-i', inp, '-t', str(end - start),
               '-c', 'copy', out]
        try:
            r = subprocess.run(cmd, capture_output=True,
                              creationflags=subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0)
            log(f"TRIM: Exit code {r.returncode}")
            return r.returncode == 0
        except Exception as e:
            log(f"TRIM: ERROR - {e}")
            return False
    
    # =========================================================================
    # Audio Processing with logging every 5 seconds
    # =========================================================================
    
    def reduce_noise(self, audio: np.ndarray, sr: int, progress_cb=None) -> np.ndarray:
        """Noise reduction with detailed progress logging."""
        self._check_cancelled()
        
        duration_sec = len(audio) / sr
        log(f"NOISE: Starting, audio duration = {duration_sec:.1f}s ({duration_sec/60:.1f} min)")
        
        chunk_duration = 30  # seconds per chunk
        chunk_samples = sr * chunk_duration
        total = len(audio)
        
        if total <= chunk_samples:
            log("NOISE: Short audio, processing in one pass...")
            start = time.time()
            result = nr.reduce_noise(
                y=audio, sr=sr,
                prop_decrease=self.settings.noise_reduction_strength,
                stationary=True, n_fft=2048, hop_length=1024,
            )
            log(f"NOISE: Done in {time.time()-start:.1f}s")
            if progress_cb:
                progress_cb(1.0)
            return result
        
        output = np.zeros_like(audio)
        num_chunks = (total + chunk_samples - 1) // chunk_samples
        log(f"NOISE: Processing in {num_chunks} chunks of {chunk_duration}s each...")
        
        process_start = time.time()
        last_log = process_start
        
        for chunk_idx in range(num_chunks):
            self._check_cancelled()
            
            chunk_start_time = time.time()
            start_sample = chunk_idx * chunk_samples
            end_sample = min(start_sample + chunk_samples, total)
            chunk = audio[start_sample:end_sample]
            
            # Process chunk
            processed = nr.reduce_noise(
                y=chunk, sr=sr,
                prop_decrease=self.settings.noise_reduction_strength,
                stationary=True, n_fft=2048, hop_length=1024,
            )
            
            output[start_sample:end_sample] = processed[:end_sample-start_sample]
            
            chunk_time = time.time() - chunk_start_time
            total_elapsed = time.time() - process_start
            
            # Log every 5 seconds or after each chunk
            if time.time() - last_log >= 5 or chunk_idx == num_chunks - 1:
                progress = (chunk_idx + 1) / num_chunks * 100
                log(f"NOISE: Chunk {chunk_idx+1}/{num_chunks} done ({chunk_time:.1f}s), overall {progress:.0f}%, elapsed {total_elapsed:.0f}s")
                last_log = time.time()
            
            if progress_cb:
                progress_cb((chunk_idx + 1) / num_chunks)
        
        log(f"NOISE: Complete, total time {time.time()-process_start:.1f}s")
        return output
    
    def reduce_echo(self, audio: np.ndarray, sr: int, progress_cb=None) -> np.ndarray:
        """Echo reduction with logging."""
        self._check_cancelled()
        
        if not self.settings.echo_reduction_enabled:
            log("ECHO: Disabled, skipping")
            if progress_cb:
                progress_cb(1.0)
            return audio
        
        log(f"ECHO: Starting, audio length = {len(audio)/sr:.1f}s")
        start = time.time()
        
        n_fft = 2048
        hop = 512
        
        log("ECHO: Computing STFT...")
        f, t, Zxx = signal.stft(audio, sr, nperseg=n_fft, noverlap=n_fft-hop)
        log(f"ECHO: STFT shape = {Zxx.shape}, took {time.time()-start:.1f}s")
        
        if progress_cb:
            progress_cb(0.2)
        
        magnitude = np.abs(Zxx)
        phase = np.angle(Zxx)
        
        log("ECHO: Applying median filter...")
        filter_start = time.time()
        dry_estimate = median_filter(magnitude, size=(1, 15))
        log(f"ECHO: Median filter took {time.time()-filter_start:.1f}s")
        
        if progress_cb:
            progress_cb(0.5)
        self._check_cancelled()
        
        log("ECHO: Computing reduction mask...")
        strength = self.settings.echo_reduction_strength
        reverb_mask = magnitude > dry_estimate
        reduction = np.ones_like(magnitude)
        reduction[reverb_mask] = (dry_estimate[reverb_mask] / (magnitude[reverb_mask] + 1e-10)) ** strength
        reduction = np.clip(reduction, 0.3, 1.0)
        magnitude_reduced = magnitude * reduction
        
        if progress_cb:
            progress_cb(0.7)
        
        log("ECHO: Computing ISTFT...")
        istft_start = time.time()
        Zxx_reduced = magnitude_reduced * np.exp(1j * phase)
        _, audio_out = signal.istft(Zxx_reduced, sr, nperseg=n_fft, noverlap=n_fft-hop)
        log(f"ECHO: ISTFT took {time.time()-istft_start:.1f}s")
        
        # Match length
        if len(audio_out) > len(audio):
            audio_out = audio_out[:len(audio)]
        elif len(audio_out) < len(audio):
            audio_out = np.pad(audio_out, (0, len(audio) - len(audio_out)))
        
        if progress_cb:
            progress_cb(1.0)
        
        log(f"ECHO: Complete, total time {time.time()-start:.1f}s")
        return audio_out
    
    def enhance_voice_eq(self, audio: np.ndarray, sr: int) -> np.ndarray:
        """Voice enhancement EQ."""
        self._check_cancelled()
        log("EQ: Starting voice enhancement...")
        start = time.time()
        
        nyquist = sr / 2
        
        # High-pass filter
        hp_freq = self.settings.bass_cut_freq / nyquist
        if hp_freq < 0.99:
            b_hp, a_hp = signal.butter(3, hp_freq, btype='high')
            audio = signal.filtfilt(b_hp, a_hp, audio)
        
        # Presence boost
        if self.settings.voice_boost_db > 0:
            presence_freq = self.settings.presence_freq / nyquist
            if presence_freq < 0.99:
                Q = 0.8
                gain = 10 ** (self.settings.voice_boost_db / 40)
                w0 = 2 * np.pi * presence_freq
                A = np.sqrt(gain)
                alpha = np.sin(w0) / (2 * Q)
                b0, b1, b2 = 1 + alpha * A, -2 * np.cos(w0), 1 - alpha * A
                a0, a1, a2 = 1 + alpha / A, -2 * np.cos(w0), 1 - alpha / A
                b = np.array([b0/a0, b1/a0, b2/a0])
                a = np.array([1, a1/a0, a2/a0])
                audio = signal.filtfilt(b, a, audio)
        
        log(f"EQ: Done in {time.time()-start:.1f}s")
        return audio
    
    def apply_deharshing(self, audio: np.ndarray, sr: int) -> np.ndarray:
        """Reduce harsh frequencies."""
        self._check_cancelled()
        
        if not self.settings.deharshing_enabled:
            log("DEHARSH: Disabled, skipping")
            return audio
        
        log("DEHARSH: Starting...")
        start = time.time()
        
        nyquist = sr / 2
        harsh_freq = self.settings.harsh_freq_start / nyquist
        
        if harsh_freq < 0.99:
            b_hp, a_hp = signal.butter(2, harsh_freq, btype='high')
            harsh_content = signal.filtfilt(b_hp, a_hp, audio)
            audio = audio - harsh_content * self.settings.deharshing_amount
        
        log(f"DEHARSH: Done in {time.time()-start:.1f}s")
        return audio
    
    def apply_deessing(self, audio: np.ndarray, sr: int) -> np.ndarray:
        """De-essing."""
        self._check_cancelled()
        
        if not self.settings.deess_enabled:
            log("DEESS: Disabled, skipping")
            return audio
        
        log("DEESS: Starting...")
        start = time.time()
        
        nyquist = sr / 2
        deess_freq = self.settings.deess_frequency / nyquist
        
        if deess_freq < 0.99:
            low = max(deess_freq * 0.75, 0.01)
            high = min(deess_freq * 1.25, 0.99)
            b_bp, a_bp = signal.butter(3, [low, high], btype='band')
            sibilants = signal.filtfilt(b_bp, a_bp, audio)
            
            envelope = np.abs(sibilants)
            envelope = uniform_filter1d(envelope, size=int(sr * 0.015))
            
            threshold = 10 ** (self.settings.deess_threshold_db / 20)
            gain_reduction = np.ones_like(audio)
            above_threshold = envelope > threshold
            gain_reduction[above_threshold] = (threshold / (envelope[above_threshold] + 1e-10)) ** 0.5
            gain_reduction = np.clip(gain_reduction, 0.5, 1.0)
            
            audio = audio - sibilants + sibilants * gain_reduction
        
        log(f"DEESS: Done in {time.time()-start:.1f}s")
        return audio
    
    def apply_compression(self, audio: np.ndarray, sr: int, progress_cb=None) -> np.ndarray:
        """Compression - VECTORIZED."""
        self._check_cancelled()
        
        if not self.settings.compression_enabled:
            log("COMPRESS: Disabled, skipping")
            if progress_cb:
                progress_cb(1.0)
            return audio
        
        log("COMPRESS: Starting...")
        start = time.time()
        
        threshold = 10 ** (self.settings.compression_threshold_db / 20)
        ratio = self.settings.compression_ratio
        
        # Fast RMS envelope
        log("COMPRESS: Computing envelope...")
        window_size = int(sr * 0.02)
        kernel = np.ones(window_size) / window_size
        envelope = np.sqrt(np.convolve(audio ** 2, kernel, mode='same'))
        
        if progress_cb:
            progress_cb(0.3)
        
        log("COMPRESS: Smoothing envelope...")
        avg_smooth = int(sr * 0.08)
        envelope = uniform_filter1d(envelope, size=avg_smooth)
        
        if progress_cb:
            progress_cb(0.5)
        self._check_cancelled()
        
        log("COMPRESS: Computing gain (vectorized)...")
        knee_db = 6.0
        knee = 10 ** (knee_db / 20)
        
        gain = np.ones_like(audio)
        below_knee = envelope < (threshold / knee)
        above_knee = envelope > (threshold * knee)
        
        gain[above_knee] = (threshold + (envelope[above_knee] - threshold) / ratio) / (envelope[above_knee] + 1e-10)
        
        in_knee = ~below_knee & ~above_knee
        if np.any(in_knee):
            t_vals = (envelope[in_knee] - threshold / knee) / (threshold * (knee - 1/knee))
            compression = 1 + (1/ratio - 1) * t_vals * t_vals
            gain[in_knee] = np.minimum(threshold * compression / (envelope[in_knee] + 1e-10), 1.0)
        
        if progress_cb:
            progress_cb(0.8)
        
        log("COMPRESS: Applying gain...")
        gain = uniform_filter1d(gain, size=int(sr * 0.005))
        compressed = audio * gain
        makeup_gain = 1.0 + (1.0 - 1.0/ratio) * 0.5
        
        if progress_cb:
            progress_cb(1.0)
        
        log(f"COMPRESS: Done in {time.time()-start:.1f}s")
        return compressed * makeup_gain
    
    def apply_smoothing(self, audio: np.ndarray, sr: int) -> np.ndarray:
        """Final smoothing."""
        self._check_cancelled()
        
        if not self.settings.smoothing_enabled:
            log("SMOOTH: Disabled, skipping")
            return audio
        
        log("SMOOTH: Starting...")
        start = time.time()
        
        strength = self.settings.smoothing_strength
        nyquist = sr / 2
        cutoff = 15000 / nyquist
        
        if cutoff < 0.99:
            b, a = signal.butter(1, cutoff, btype='low')
            smoothed = signal.filtfilt(b, a, audio)
            audio = audio * (1 - strength) + smoothed * strength
        
        log(f"SMOOTH: Done in {time.time()-start:.1f}s")
        return audio - np.mean(audio)
    
    def apply_volume_boost(self, audio: np.ndarray) -> np.ndarray:
        """Volume boost."""
        self._check_cancelled()
        log("VOLUME: Applying boost...")
        gain = 10 ** (self.settings.volume_gain_db / 20)
        boosted = audio * gain
        return np.tanh(boosted / 0.9 * 0.8) * 0.9 / 0.8
    
    def normalize_loudness(self, audio: np.ndarray) -> np.ndarray:
        """Loudness normalization."""
        self._check_cancelled()
        log("NORMALIZE: Starting...")
        
        non_silent = np.abs(audio) > 0.001
        if not np.any(non_silent):
            return audio
        
        rms = np.sqrt(np.mean(audio[non_silent] ** 2))
        current_db = 20 * np.log10(rms + 1e-10)
        gain_db = self.settings.target_loudness_db - current_db
        normalized = audio * (10 ** (gain_db / 20))
        
        peak = np.max(np.abs(normalized))
        if peak > 0.95:
            normalized = normalized * (0.95 / peak)
        
        log("NORMALIZE: Done")
        return normalized
    
    # =========================================================================
    # Main Processing Pipeline
    # =========================================================================
    
    def process_video(self, input_path: str, output_path: Optional[str] = None,
                      progress_callback: Optional[Callable[[ProgressInfo], None]] = None,
                      start_time: Optional[float] = None, end_time: Optional[float] = None,
                      tag: str = "acoustix",
                      waveform_callback: Optional[Callable[[np.ndarray], None]] = None) -> str:
        """Process video with detailed logging."""
        global _process_start
        
        self.reset()
        self._start_time = time.time()
        _process_start = self._start_time
        
        log("=" * 70)
        log("PROCESS VIDEO STARTED")
        log(f"Input: {input_path}")
        
        if output_path is None:
            output_path = self.generate_output_filename(input_path, tag=tag)
        log(f"Output: {output_path}")
        
        tracker = self._create_tracker(progress_callback)
        
        with tempfile.TemporaryDirectory() as temp_dir:
            audio_in = os.path.join(temp_dir, "in.wav")
            audio_out = os.path.join(temp_dir, "out.wav")
            video_trimmed = os.path.join(temp_dir, "trimmed.mp4")
            
            log(f"Temp directory: {temp_dir}")
            
            video_src = input_path
            
            # Trim if needed
            if start_time is not None and end_time is not None:
                log(f"Trimming: {start_time:.1f}s to {end_time:.1f}s")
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
            log("Loading audio file...")
            load_start = time.time()
            audio, sr = sf.read(audio_in)
            log(f"Audio loaded in {time.time()-load_start:.1f}s: shape={audio.shape}, sr={sr}")
            
            if len(audio.shape) > 1:
                audio = np.mean(audio, axis=1)
                log("Converted to mono")
            
            audio = audio.astype(np.float32)
            if np.max(np.abs(audio)) > 1.0:
                audio = audio / 32768.0
                log("Normalized from int16")
            
            # Processing stages
            tracker.start("noise")
            audio = self.reduce_noise(audio, sr, tracker.update)
            tracker.complete("noise")
            if waveform_callback:
                waveform_callback(audio)
            
            tracker.start("echo")
            audio = self.reduce_echo(audio, sr, tracker.update)
            tracker.complete("echo")
            self._check_cancelled()
            
            tracker.start("eq")
            audio = self.enhance_voice_eq(audio, sr)
            tracker.complete("eq")
            
            tracker.start("deharsh")
            audio = self.apply_deharshing(audio, sr)
            tracker.complete("deharsh")
            if waveform_callback:
                waveform_callback(audio)
            
            tracker.start("deess")
            audio = self.apply_deessing(audio, sr)
            tracker.complete("deess")
            self._check_cancelled()
            
            tracker.start("compress")
            audio = self.apply_compression(audio, sr, tracker.update)
            tracker.complete("compress")
            if waveform_callback:
                waveform_callback(audio)
            
            tracker.start("smooth")
            audio = self.apply_smoothing(audio, sr)
            tracker.complete("smooth")
            
            tracker.start("normalize")
            audio = self.apply_volume_boost(audio)
            audio = self.normalize_loudness(audio)
            tracker.complete("normalize")
            if waveform_callback:
                waveform_callback(audio)
            
            self._check_cancelled()
            
            # Save processed audio
            log("Saving processed audio...")
            save_start = time.time()
            sf.write(audio_out, audio, sr)
            log(f"Audio saved in {time.time()-save_start:.1f}s, size={os.path.getsize(audio_out)/1024/1024:.1f}MB")
            
            # Merge
            tracker.start("merge")
            if not self.merge_audio_video(video_src, audio_out, output_path, tracker.update):
                raise ProcessingError("Merge failed")
            tracker.complete("merge")
        
        total_time = time.time() - self._start_time
        log("=" * 70)
        log(f"PROCESS VIDEO COMPLETE in {total_time:.1f}s ({total_time/60:.1f} min)")
        log(f"Output: {output_path}")
        log("=" * 70)
        
        return output_path


# Exceptions
class ProcessingError(Exception):
    pass

class ProcessingCancelled(Exception):
    pass

class FFmpegNotFound(Exception):
    pass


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
