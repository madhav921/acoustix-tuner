"""
Acoustix Tuner - Audio Processing Engine
========================================
Studio-quality audio enhancement for lecture recordings.

Features:
- Noise reduction (smooth, no artifacts)
- Echo/reverb removal  
- Voice enhancement with gentle EQ
- De-harshing for pleasant sound
- Dynamic compression
- Volume normalization
- Auto file naming with counter
"""

import collections
import logging
import os
import re
import subprocess
import tempfile
import time
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Callable, Optional, Tuple, List
from pathlib import Path

import numpy as np
import noisereduce as nr
from scipy import signal
from scipy.ndimage import uniform_filter1d, median_filter
import soundfile as sf

from .errors import FFmpegNotFound, ProcessingCancelled, ProcessingError
from .media.tools import ffmpeg, ffprobe

logger = logging.getLogger(__name__)

# Set ACOUSTIX_DEBUG=1 to also print debug messages to the console
DEBUG_LOG_ENABLED = bool(os.environ.get("ACOUSTIX_DEBUG"))


def debug_log(message: str):
    """Log a debug message, and print it with a timestamp when enabled."""
    logger.debug(message)
    if DEBUG_LOG_ENABLED:
        timestamp = time.strftime("%H:%M:%S")
        print(f"[DEBUG {timestamp}] {message}")


@dataclass
class EnhancementSettings:
    """Configuration for audio enhancement - studio quality defaults."""
    
    # Noise reduction - moderate to preserve quality
    noise_reduction_strength: float = 0.65
    
    # Voice enhancement - gentle for smoothness
    voice_boost_db: float = 2.5
    bass_cut_freq: int = 100
    presence_freq: int = 3000
    
    # Smoothing - reduces crackling/sharpness
    smoothing_enabled: bool = True
    smoothing_strength: float = 0.3
    
    # De-harsh - reduces harsh frequencies
    deharshing_enabled: bool = True
    harsh_freq_start: int = 4000
    deharshing_amount: float = 0.4
    
    # Echo reduction
    echo_reduction_enabled: bool = True
    echo_reduction_strength: float = 0.5
    
    # Volume boost - with soft saturation
    volume_gain_db: float = 4.0
    
    # Compression - gentle
    compression_enabled: bool = True
    compression_ratio: float = 3.0
    compression_threshold_db: float = -20.0
    
    # Output
    target_loudness_db: float = -14.0
    
    # De-essing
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
    """Studio-quality audio enhancement processor."""
    
    def __init__(self, settings: Optional[EnhancementSettings] = None):
        self.settings = settings or EnhancementSettings()
        self._cancelled = False
    
    def cancel(self):
        self._cancelled = True
    
    def reset(self):
        self._cancelled = False
    
    def _check_cancelled(self):
        if self._cancelled:
            raise ProcessingCancelled("Processing was cancelled")
    
    # =========================================================================
    # File Naming
    # =========================================================================
    
    @staticmethod
    def generate_output_filename(input_path: str, output_dir: Optional[str] = None, 
                                  tag: str = "acoustix") -> str:
        """
        Generate output filename with tag and smart counter.
        
        Format: acoustix-XXX-originalfilename.ext
        
        The counter (XXX) is the smallest positive integer that doesn't exist
        for the same original filename in the output directory.
        """
        input_path = Path(input_path)
        out_dir = Path(output_dir) if output_dir else input_path.parent
        original_stem = input_path.stem
        ext = input_path.suffix
        
        # Pattern to match: acoustix-XXX-{original_stem}.ext
        # We need to find counters used for THIS specific filename
        pattern = re.compile(rf"^{re.escape(tag)}-(\d+)-{re.escape(original_stem)}{re.escape(ext)}$")
        existing_counters = set()
        
        if out_dir.exists():
            for f in out_dir.iterdir():
                if f.is_file():
                    m = pattern.match(f.name)
                    if m:
                        existing_counters.add(int(m.group(1)))
        
        # Find the smallest positive integer not in existing_counters
        counter = 1
        while counter in existing_counters:
            counter += 1
        
        return str(out_dir / f"{tag}-{counter:03d}-{original_stem}{ext}")
    
    # =========================================================================
    # FFmpeg Operations - Simple blocking calls (fast and reliable)
    # =========================================================================
    
    def get_video_duration(self, video_path: str) -> float:
        cmd = [ffprobe(), '-v', 'error', '-show_entries', 'format=duration',
               '-of', 'default=noprint_wrappers=1:nokey=1', video_path]
        try:
            result = subprocess.run(cmd, capture_output=True, text=True,
                                   encoding='utf-8', errors='replace',
                                   creationflags=subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0)
            return float(result.stdout.strip())
        except:
            return 0.0
    
    def extract_audio(self, video_path: str, audio_path: str) -> bool:
        """Extract audio from video - simple blocking call."""
        debug_log(f"[extract_audio] Extracting from: {video_path}")
        debug_log(f"[extract_audio] Output to: {audio_path}")
        cmd = [ffmpeg(), '-y', '-i', video_path, '-vn',
               '-acodec', 'pcm_s16le', '-ar', '44100', '-ac', '1', audio_path]
        try:
            debug_log("[extract_audio] Running FFmpeg...")
            result = subprocess.run(cmd, capture_output=True, text=True,
                                   encoding='utf-8', errors='replace',
                                   creationflags=subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0)
            debug_log(f"[extract_audio] FFmpeg returned: {result.returncode}")
            if result.returncode != 0:
                debug_log(f"[extract_audio] FFmpeg stderr: {result.stderr[:500] if result.stderr else 'none'}")
            return result.returncode == 0
        except FileNotFoundError:
            debug_log("[extract_audio] FFmpeg not found!")
            raise FFmpegNotFound("FFmpeg not found")
    
    def merge_audio_video(self, video_path: str, audio_path: str, output_path: str) -> bool:
        """Merge audio back into video - simple blocking call."""
        debug_log(f"[merge_audio_video] Video: {video_path}")
        debug_log(f"[merge_audio_video] Audio: {audio_path}")
        debug_log(f"[merge_audio_video] Output: {output_path}")
        cmd = [ffmpeg(), '-y', '-i', video_path, '-i', audio_path,
               '-c:v', 'copy', '-c:a', 'aac', '-b:a', '192k',
               '-map', '0:v:0', '-map', '1:a:0', output_path]
        try:
            debug_log("[merge_audio_video] Running FFmpeg...")
            result = subprocess.run(cmd, capture_output=True, text=True,
                                   encoding='utf-8', errors='replace',
                                   creationflags=subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0)
            debug_log(f"[merge_audio_video] FFmpeg returned: {result.returncode}")
            if result.returncode != 0:
                debug_log(f"[merge_audio_video] FFmpeg stderr: {result.stderr[:500] if result.stderr else 'none'}")
            return result.returncode == 0
        except FileNotFoundError:
            debug_log("[merge_audio_video] FFmpeg not found!")
            raise FFmpegNotFound("FFmpeg not found")
    
    def trim_video(self, input_path: str, output_path: str, start_time: float, end_time: float) -> bool:
        duration = end_time - start_time
        cmd = [ffmpeg(), '-y', '-ss', str(start_time), '-i', input_path,
               '-t', str(duration), '-c', 'copy', output_path]
        try:
            result = subprocess.run(cmd, capture_output=True, text=True,
                                   encoding='utf-8', errors='replace',
                                   creationflags=subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0)
            return result.returncode == 0
        except:
            return False
    
    # =========================================================================
    # Audio Processing - Studio Quality
    # =========================================================================
    
    def reduce_noise(self, audio: np.ndarray, sr: int,
                     noise_profile: Optional[np.ndarray] = None) -> np.ndarray:
        """
        Noise reduction - processes in chunks for long audio.
        
        noise_profile: a short piece of background noise without speech. Without
        it the noise is estimated from the audio itself, speech included, which
        also turns down quiet speech.
        """
        self._check_cancelled()
        debug_log(f"[reduce_noise] Starting - audio length: {len(audio)} samples ({len(audio)/sr:.1f}s)")
        
        chunk_size = sr * 60  # 60 second chunks
        
        if len(audio) <= chunk_size:
            debug_log("[reduce_noise] Single chunk processing...")
            result = nr.reduce_noise(
                y=audio, sr=sr, y_noise=noise_profile,
                prop_decrease=self.settings.noise_reduction_strength,
                stationary=True, n_fft=2048, hop_length=512
            )
            debug_log("[reduce_noise] Complete")
            return result
        
        # Process long audio in chunks
        debug_log(f"[reduce_noise] Processing in chunks of {chunk_size/sr:.0f}s...")
        output = np.zeros_like(audio)
        total_chunks = (len(audio) + chunk_size - 1) // chunk_size
        for i, start in enumerate(range(0, len(audio), chunk_size)):
            self._check_cancelled()
            end = min(start + chunk_size, len(audio))
            chunk = audio[start:end]
            debug_log(f"[reduce_noise] Processing chunk {i+1}/{total_chunks}...")
            processed = nr.reduce_noise(
                y=chunk, sr=sr, y_noise=noise_profile,
                prop_decrease=self.settings.noise_reduction_strength,
                stationary=True, n_fft=2048, hop_length=512
            )
            output[start:end] = processed[:end-start]
            debug_log(f"[reduce_noise] Chunk {i+1}/{total_chunks} done")
        
        debug_log("[reduce_noise] Complete")
        return output
    
    def reduce_echo(self, audio: np.ndarray, sr: int) -> np.ndarray:
        """Echo/reverb reduction using spectral subtraction - CHUNKED for long audio."""
        self._check_cancelled()
        debug_log(f"[reduce_echo] Starting - audio length: {len(audio)} samples ({len(audio)/sr:.1f}s)")
        
        if not self.settings.echo_reduction_enabled:
            debug_log("[reduce_echo] Skipped (disabled)")
            return audio
        
        n_fft = 2048
        hop = 512
        chunk_duration = 30  # Process 30 seconds at a time
        chunk_size = sr * chunk_duration
        overlap = sr * 2  # 2 second overlap for smooth transitions
        
        # If audio is short enough, process in one go
        if len(audio) <= chunk_size:
            debug_log("[reduce_echo] Single chunk processing...")
            return self._reduce_echo_chunk(audio, sr, n_fft, hop)
        
        # Process in chunks for long audio
        debug_log(f"[reduce_echo] Processing in {chunk_duration}s chunks with {overlap/sr:.0f}s overlap...")
        output = np.zeros_like(audio)
        weight = np.zeros_like(audio)
        
        total_chunks = (len(audio) + chunk_size - overlap - 1) // (chunk_size - overlap)
        chunk_idx = 0
        
        for start in range(0, len(audio), chunk_size - overlap):
            self._check_cancelled()
            end = min(start + chunk_size, len(audio))
            chunk = audio[start:end]
            
            chunk_idx += 1
            debug_log(f"[reduce_echo] Processing chunk {chunk_idx}/{total_chunks} ({start/sr:.0f}s - {end/sr:.0f}s)...")
            
            processed = self._reduce_echo_chunk(chunk, sr, n_fft, hop)
            
            # Create crossfade window
            window = np.ones(len(processed))
            fade_len = min(overlap, len(processed) // 4)
            if start > 0 and fade_len > 0:
                window[:fade_len] = np.linspace(0, 1, fade_len)
            if end < len(audio) and fade_len > 0:
                window[-fade_len:] = np.linspace(1, 0, fade_len)
            
            output[start:start+len(processed)] += processed * window
            weight[start:start+len(processed)] += window
            
            debug_log(f"[reduce_echo] Chunk {chunk_idx} done")
        
        # Normalize by weight
        weight = np.maximum(weight, 1e-10)
        output = output / weight
        
        debug_log("[reduce_echo] Complete")
        return output
    
    def _reduce_echo_chunk(self, audio: np.ndarray, sr: int, n_fft: int, hop: int) -> np.ndarray:
        """Process a single chunk for echo reduction."""
        f, t, Zxx = signal.stft(audio, sr, nperseg=n_fft, noverlap=n_fft-hop)
        magnitude = np.abs(Zxx)
        phase = np.angle(Zxx)
        
        # Estimate dry signal using median filter
        dry_estimate = median_filter(magnitude, size=(1, 15))
        
        # Reduce reverb
        strength = self.settings.echo_reduction_strength
        reverb_mask = magnitude > dry_estimate
        reduction = np.ones_like(magnitude)
        reduction[reverb_mask] = (dry_estimate[reverb_mask] / (magnitude[reverb_mask] + 1e-10)) ** strength
        reduction = np.clip(reduction, 0.3, 1.0)
        
        magnitude_reduced = magnitude * reduction
        Zxx_reduced = magnitude_reduced * np.exp(1j * phase)
        _, audio_out = signal.istft(Zxx_reduced, sr, nperseg=n_fft, noverlap=n_fft-hop)
        
        # Match length
        if len(audio_out) != len(audio):
            if len(audio_out) > len(audio):
                audio_out = audio_out[:len(audio)]
            else:
                audio_out = np.pad(audio_out, (0, len(audio) - len(audio_out)))
        
        return audio_out
    
    def enhance_voice_eq(self, audio: np.ndarray, sr: int) -> np.ndarray:
        """Voice enhancement EQ - gentle and smooth."""
        self._check_cancelled()
        debug_log(f"[enhance_voice_eq] Starting - audio length: {len(audio)} samples")
        
        nyquist = sr / 2
        
        # High-pass filter (remove rumble)
        hp_freq = self.settings.bass_cut_freq / nyquist
        if hp_freq < 0.99:
            debug_log(f"[enhance_voice_eq] Applying high-pass filter at {self.settings.bass_cut_freq}Hz...")
            b_hp, a_hp = signal.butter(3, hp_freq, btype='high')
            audio = signal.filtfilt(b_hp, a_hp, audio)
            debug_log("[enhance_voice_eq] High-pass done")
        
        # Presence boost
        if self.settings.voice_boost_db > 0:
            presence_freq = self.settings.presence_freq / nyquist
            if presence_freq < 0.99:
                debug_log(f"[enhance_voice_eq] Applying presence boost at {self.settings.presence_freq}Hz...")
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
                debug_log("[enhance_voice_eq] Presence boost done")
        
        debug_log("[enhance_voice_eq] Complete")
        return audio
    
    def apply_deharshing(self, audio: np.ndarray, sr: int) -> np.ndarray:
        """Reduce harsh high frequencies."""
        self._check_cancelled()
        debug_log(f"[apply_deharshing] Starting - audio length: {len(audio)} samples")
        
        if not self.settings.deharshing_enabled:
            debug_log("[apply_deharshing] Skipped (disabled)")
            return audio
        
        nyquist = sr / 2
        harsh_freq = self.settings.harsh_freq_start / nyquist
        
        if harsh_freq < 0.99:
            debug_log(f"[apply_deharshing] Filtering harsh frequencies above {self.settings.harsh_freq_start}Hz...")
            b_hp, a_hp = signal.butter(2, harsh_freq, btype='high')
            harsh_content = signal.filtfilt(b_hp, a_hp, audio)
            audio = audio - harsh_content * self.settings.deharshing_amount
            debug_log("[apply_deharshing] Done")
        
        debug_log("[apply_deharshing] Complete")
        return audio
    
    def apply_deessing(self, audio: np.ndarray, sr: int) -> np.ndarray:
        """De-essing - reduce sibilance."""
        self._check_cancelled()
        debug_log(f"[apply_deessing] Starting - audio length: {len(audio)} samples")
        
        if not self.settings.deess_enabled:
            debug_log("[apply_deessing] Skipped (disabled)")
            return audio
        
        nyquist = sr / 2
        deess_freq = self.settings.deess_frequency / nyquist
        
        if deess_freq >= 0.99:
            debug_log("[apply_deessing] Skipped (freq too high)")
            return audio
        
        debug_log(f"[apply_deessing] Detecting sibilants at {self.settings.deess_frequency}Hz...")
        low = max(deess_freq * 0.75, 0.01)
        high = min(deess_freq * 1.25, 0.99)
        b_bp, a_bp = signal.butter(3, [low, high], btype='band')
        sibilants = signal.filtfilt(b_bp, a_bp, audio)
        
        debug_log("[apply_deessing] Computing envelope...")
        envelope = np.abs(sibilants)
        envelope = uniform_filter1d(envelope, size=int(sr * 0.015))
        
        debug_log("[apply_deessing] Applying gain reduction...")
        threshold = 10 ** (self.settings.deess_threshold_db / 20)
        gain_reduction = np.ones_like(audio)
        above = envelope > threshold
        gain_reduction[above] = (threshold / (envelope[above] + 1e-10)) ** 0.5
        gain_reduction = np.clip(gain_reduction, 0.5, 1.0)
        
        debug_log("[apply_deessing] Complete")
        return audio - sibilants + sibilants * gain_reduction
    
    def apply_compression(self, audio: np.ndarray, sr: int) -> np.ndarray:
        """Compression - VECTORIZED (fast)."""
        self._check_cancelled()
        debug_log(f"[apply_compression] Starting - audio length: {len(audio)} samples")
        
        if not self.settings.compression_enabled:
            debug_log("[apply_compression] Skipped (disabled)")
            return audio
        
        threshold = 10 ** (self.settings.compression_threshold_db / 20)
        ratio = self.settings.compression_ratio
        
        debug_log("[apply_compression] Computing RMS envelope...")
        window_size = int(sr * 0.02)
        kernel = np.ones(window_size) / window_size
        envelope = np.sqrt(np.convolve(audio ** 2, kernel, mode='same'))
        envelope = uniform_filter1d(envelope, size=int(sr * 0.08))
        
        debug_log("[apply_compression] Computing gain reduction...")
        gain = np.ones_like(audio)
        above = envelope > threshold
        gain[above] = (threshold + (envelope[above] - threshold) / ratio) / (envelope[above] + 1e-10)
        gain = np.clip(gain, 0.1, 1.0)
        gain = uniform_filter1d(gain, size=int(sr * 0.005))
        
        debug_log("[apply_compression] Applying compression...")
        compressed = audio * gain
        makeup = 1.0 + (1.0 - 1.0/ratio) * 0.5
        
        debug_log("[apply_compression] Complete")
        return compressed * makeup
    
    def apply_smoothing(self, audio: np.ndarray, sr: int) -> np.ndarray:
        """Final smoothing pass."""
        self._check_cancelled()
        debug_log(f"[apply_smoothing] Starting - audio length: {len(audio)} samples")
        
        if not self.settings.smoothing_enabled:
            debug_log("[apply_smoothing] Skipped (disabled)")
            return audio
        
        nyquist = sr / 2
        cutoff = 15000 / nyquist
        
        if cutoff < 0.99:
            debug_log("[apply_smoothing] Applying low-pass filter at 15kHz...")
            b, a = signal.butter(1, cutoff, btype='low')
            smoothed = signal.filtfilt(b, a, audio)
            audio = audio * (1 - self.settings.smoothing_strength) + smoothed * self.settings.smoothing_strength
            debug_log("[apply_smoothing] Low-pass done")
        
        debug_log("[apply_smoothing] Removing DC offset...")
        result = audio - np.mean(audio)
        debug_log("[apply_smoothing] Complete")
        return result
    
    def apply_volume_boost(self, audio: np.ndarray) -> np.ndarray:
        """Volume boost with soft saturation."""
        self._check_cancelled()
        debug_log(f"[apply_volume_boost] Starting - gain: {self.settings.volume_gain_db}dB")
        
        gain = 10 ** (self.settings.volume_gain_db / 20)
        boosted = audio * gain
        result = np.tanh(boosted / 0.9 * 0.8) * 0.9 / 0.8
        
        debug_log("[apply_volume_boost] Complete")
        return result
    
    def loudness_gain(self, rms: float, peak: float) -> float:
        """Gain that reaches the target loudness without letting the peak clip."""
        current_db = 20 * np.log10(rms + 1e-10)
        gain = 10 ** ((self.settings.target_loudness_db - current_db) / 20)
        debug_log(f"[loudness_gain] Current RMS: {current_db:.1f}dB, peak: {peak * gain:.3f}")
        if peak * gain > 0.95:
            gain = 0.95 / peak
            debug_log("[loudness_gain] Applied peak limiting")
        return float(gain)
    
    def normalize_loudness(self, audio: np.ndarray) -> np.ndarray:
        """Loudness normalization."""
        self._check_cancelled()
        debug_log(f"[normalize_loudness] Starting - target: {self.settings.target_loudness_db}dB")
        
        non_silent = np.abs(audio) > 0.001
        if not np.any(non_silent):
            debug_log("[normalize_loudness] All silent, skipping")
            return audio
        
        rms = np.sqrt(np.mean(audio[non_silent] ** 2))
        normalized = audio * self.loudness_gain(rms, np.max(np.abs(audio)))
        
        debug_log("[normalize_loudness] Complete")
        return normalized
    
    # =========================================================================
    # Processing Chain
    # =========================================================================
    
    def enhance_chunk(self, audio: np.ndarray, sr: int,
                      noise_profile: Optional[np.ndarray] = None,
                      report: Optional[Callable[[float, str], None]] = None) -> np.ndarray:
        """Run every enhancement stage except the final loudness normalization."""
        stages = [
            (15, "Reducing noise...", lambda a: self.reduce_noise(a, sr, noise_profile)),
            (35, "Removing echo...", lambda a: self.reduce_echo(a, sr)),
            (45, "Enhancing voice...", lambda a: self.enhance_voice_eq(a, sr)),
            (50, "Smoothing harshness...", lambda a: self.apply_deharshing(a, sr)),
            (55, "Reducing sibilance...", lambda a: self.apply_deessing(a, sr)),
            (60, "Balancing dynamics...", lambda a: self.apply_compression(a, sr)),
            (70, "Final polish...", lambda a: self.apply_smoothing(a, sr)),
            (75, "Normalizing volume...", self.apply_volume_boost),
        ]
        for progress, name, stage in stages:
            if report:
                report(progress, name)
            start_t = time.time()
            audio = stage(audio)
            debug_log(f"{name} took {time.time() - start_t:.1f}s")
        return audio
    
    def process_audio_data(self, audio: np.ndarray, sr: int) -> np.ndarray:
        """Enhance a mono array held in memory and return an array of the same length."""
        return self.normalize_loudness(self.enhance_chunk(audio, sr))
    
    def enhance_stream(self, read: Callable[[int], np.ndarray],
                       write: Callable[[np.ndarray], None], sr: int,
                       noise_profile: Optional[np.ndarray] = None,
                       chunk_seconds: float = 30.0, overlap_seconds: float = 1.0,
                       on_samples: Optional[Callable[[int], None]] = None,
                       workers: Optional[int] = None) -> float:
        """
        Enhance a recording of any length using a fixed amount of memory.
        
        Chunks overlap and are crossfaded, so there are no clicks at the joins, and
        exactly as many samples are written as were read. Several chunks are
        processed at once on computers with more than one core; they are still
        written in order.
        
        Args:
            read: read(n) returns up to n frames shaped (frames, channels); fewer
                than n only at the end of the recording.
            write: receives enhanced frames, same shape, before loudness gain.
            noise_profile: optional mono background noise at the same sample rate.
            on_samples: called with the total number of frames written so far.
            workers: chunks processed at the same time (default: by CPU count).
        
        Returns:
            The gain that brings the whole recording to the target loudness. It
            depends on every sample, so the caller applies it when encoding.
        """
        size, overlap = int(chunk_seconds * sr), int(overlap_seconds * sr)
        fade = np.linspace(0.0, 1.0, overlap, dtype=np.float32)[:, None]
        if workers is None:
            workers = max(1, min(3, (os.cpu_count() or 2) - 1))
        
        def enhance(window: np.ndarray) -> np.ndarray:
            # Very short leftovers are too small for the filters: pad, then cut.
            padded = np.pad(window, ((0, max(0, 4096 - len(window))), (0, 0)))
            out = np.stack([self.enhance_chunk(padded[:, c], sr, noise_profile)
                            for c in range(padded.shape[1])], axis=1)
            return out[:len(window)].astype(np.float32)
        
        def windows():
            window = read(size)
            while len(window):
                last = len(window) < size
                yield window, last
                if last:
                    return
                window = np.concatenate((window[-overlap:], read(size - overlap)))
        
        tail = None
        written, loud_sum, loud_count, peak = 0, 0.0, 0, 0.0
        pending: "collections.deque" = collections.deque()
        source = windows()
        with ThreadPoolExecutor(max_workers=workers) as pool:
            try:
                while True:
                    while len(pending) <= workers:
                        item = next(source, None)
                        if item is None:
                            break
                        self._check_cancelled()
                        pending.append((pool.submit(enhance, item[0]), item[1]))
                    if not pending:
                        break
                    future, last = pending.popleft()
                    out = future.result()
                    if tail is not None:
                        n = min(overlap, len(out))
                        out[:n] = tail[:n] * (1 - fade[:n]) + out[:n] * fade[:n]
                    if not last:
                        tail = out[-overlap:].copy()
                        out = out[:-overlap]
                    
                    loud = out[np.abs(out) > 0.001]
                    loud_sum += float(np.sum(loud.astype(np.float64) ** 2))
                    loud_count += loud.size
                    if out.size:
                        peak = max(peak, float(np.max(np.abs(out))))
                    write(out)
                    written += len(out)
                    if on_samples:
                        on_samples(written)
            except BaseException:
                self.cancel()       # stop the other chunks quickly
                pool.shutdown(wait=True, cancel_futures=True)
                raise
        
        if loud_count == 0:
            return 1.0
        return self.loudness_gain(np.sqrt(loud_sum / loud_count), peak)
    
    # =========================================================================
    # Main Processing
    # =========================================================================
    
    def process_video(self, input_path: str, output_path: Optional[str] = None,
                      progress_callback: Optional[Callable[[float, str], None]] = None,
                      start_time: Optional[float] = None,
                      end_time: Optional[float] = None,
                      tag: str = "acoustix") -> str:
        """
        Process video with studio-quality audio enhancement.
        
        Args:
            input_path: Input video path
            output_path: Output path (auto-generated if None)
            progress_callback: Callback(progress: 0-100, stage: str)
            start_time, end_time: Optional trim range
            tag: Output filename tag
        
        Returns:
            Output file path
        """
        self.reset()
        debug_log(f"Starting processing: {input_path}")
        
        if output_path is None:
            output_path = self.generate_output_filename(input_path, tag=tag)
        debug_log(f"Output will be: {output_path}")
        
        def report(progress: float, stage: str):
            debug_log(f"Progress: {progress:.0f}% - {stage}")
            if progress_callback:
                progress_callback(progress, stage)
        
        with tempfile.TemporaryDirectory() as temp_dir:
            audio_in = os.path.join(temp_dir, "in.wav")
            audio_out = os.path.join(temp_dir, "out.wav")
            video_trimmed = os.path.join(temp_dir, "trimmed.mp4")
            
            video_src = input_path
            
            # Trim if needed
            if start_time is not None and end_time is not None:
                report(0, "Trimming video...")
                debug_log(f"Trimming from {start_time}s to {end_time}s")
                if not self.trim_video(input_path, video_trimmed, start_time, end_time):
                    raise ProcessingError("Trim failed")
                video_src = video_trimmed
                debug_log("Trim complete")
            
            # Extract audio
            report(5, "Extracting audio...")
            debug_log("Extracting audio from video...")
            if not self.extract_audio(video_src, audio_in):
                raise ProcessingError("Audio extraction failed")
            debug_log("Audio extraction complete")
            
            self._check_cancelled()
            
            # Load audio
            report(10, "Loading audio...")
            debug_log("Loading audio file into memory...")
            audio, sr = sf.read(audio_in)
            debug_log(f"Audio loaded: {len(audio)} samples, {sr}Hz, shape={audio.shape}")
            if len(audio.shape) > 1:
                audio = np.mean(audio, axis=1)
                debug_log("Converted stereo to mono")
            audio = audio.astype(np.float32)
            if np.max(np.abs(audio)) > 1.0:
                audio = audio / 32768.0
                debug_log("Normalized audio range")
            
            # Processing stages
            audio = self.enhance_chunk(audio, sr, report=report)
            report(75, "Normalizing volume...")
            audio = self.normalize_loudness(audio)
            
            self._check_cancelled()
            
            # Save processed audio
            report(80, "Saving audio...")
            debug_log("Writing processed audio to file...")
            sf.write(audio_out, audio, sr)
            debug_log("Audio file saved")
            
            # Merge back
            report(85, "Creating video...")
            debug_log("Merging audio back to video...")
            start_t = time.time()
            if not self.merge_audio_video(video_src, audio_out, output_path):
                raise ProcessingError("Merge failed")
            debug_log(f"Merge took {time.time()-start_t:.1f}s")
            
            report(100, "Complete!")
            debug_log(f"Processing complete! Output: {output_path}")
        
        return output_path


# Utilities
def check_ffmpeg() -> bool:
    try:
        ffprobe()
        result = subprocess.run([ffmpeg(), '-version'], capture_output=True,
                               creationflags=subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0)
        return result.returncode == 0
    except:
        return False


def get_media_info(file_path: str) -> dict:
    cmd = [ffprobe(), '-v', 'quiet', '-print_format', 'json',
           '-show_format', '-show_streams', file_path]
    try:
        result = subprocess.run(cmd, capture_output=True, text=True,
                                   encoding='utf-8', errors='replace',
                               creationflags=subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0)
        if result.returncode == 0:
            import json
            return json.loads(result.stdout)
    except:
        pass
    return {}
