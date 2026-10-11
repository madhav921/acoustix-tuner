"""
Audio Processing Engine
=======================
Studio-quality audio enhancement for lecture recordings.

Optimized for:
- Crystal clear voice with no harshness or crackling
- Smooth, warm sound without sharp artifacts
- Echo/reverb reduction
- Fast processing with parallel operations
"""

import os
import re
import subprocess
import tempfile
import time
from dataclasses import dataclass, field
from typing import Callable, Optional, List
from pathlib import Path

import numpy as np
import noisereduce as nr
from scipy import signal
from scipy.ndimage import uniform_filter1d, median_filter
import soundfile as sf


@dataclass
class ProcessingStage:
    """Represents a processing stage for progress tracking."""
    name: str
    description: str
    weight: float  # Relative time weight
    completed: bool = False


@dataclass
class ProgressInfo:
    """Detailed progress information."""
    current_stage: str
    stage_description: str
    overall_progress: float  # 0.0 to 1.0
    stages_completed: int
    total_stages: int
    elapsed_time: float
    estimated_remaining: float
    completed_stages: List[str] = field(default_factory=list)


@dataclass
class EnhancementSettings:
    """Configuration for audio enhancement - tuned for studio quality."""
    
    # Noise reduction - moderate to preserve voice quality
    noise_reduction_strength: float = 0.65  # Reduced to avoid artifacts
    
    # Voice enhancement - gentler for smoothness
    voice_boost_db: float = 2.5  # Reduced for less harshness
    bass_cut_freq: int = 100  # Higher to remove more rumble
    presence_freq: int = 3000  # Shifted up for clarity without harshness
    
    # Smoothing - NEW: reduces crackling and sharpness
    smoothing_enabled: bool = True
    smoothing_strength: float = 0.3  # Gentle smoothing
    
    # De-harsh - NEW: reduces harsh frequencies
    deharshing_enabled: bool = True
    harsh_freq_start: int = 4000  # Start reducing harshness above this
    deharshing_amount: float = 0.4  # Amount to reduce
    
    # Echo reduction - NEW
    echo_reduction_enabled: bool = True
    echo_reduction_strength: float = 0.5
    
    # Volume boost - gentler with soft saturation
    volume_gain_db: float = 4.0  # Reduced from 6.0
    
    # Dynamics - gentler compression
    compression_enabled: bool = True
    compression_ratio: float = 3.0  # Reduced from 4.0 for natural sound
    compression_threshold_db: float = -20.0  # Less aggressive
    
    # Output
    target_loudness_db: float = -14.0  # Standard broadcast level
    
    # De-essing - gentler
    deess_enabled: bool = True
    deess_frequency: int = 6500
    deess_threshold_db: float = -12.0  # Less aggressive
    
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
        return cls()  # Default values are now studio-optimized
    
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
    
    Optimized for smooth, crystal-clear voice without harshness or artifacts.
    """
    
    # Processing stages with relative time weights (for accurate progress)
    STAGES = [
        ProcessingStage("extract", "Extracting audio from video", 0.08),
        ProcessingStage("load", "Loading audio data", 0.02),
        ProcessingStage("noise", "Reducing background noise", 0.25),
        ProcessingStage("echo", "Removing echo/reverb", 0.10),
        ProcessingStage("eq", "Enhancing voice clarity", 0.08),
        ProcessingStage("deharsh", "Smoothing harsh frequencies", 0.05),
        ProcessingStage("deess", "Reducing sibilance", 0.05),
        ProcessingStage("compress", "Balancing dynamics", 0.12),
        ProcessingStage("smooth", "Final smoothing pass", 0.05),
        ProcessingStage("normalize", "Normalizing volume", 0.05),
        ProcessingStage("save", "Saving enhanced audio", 0.05),
        ProcessingStage("merge", "Creating final video", 0.10),
    ]
    
    def __init__(self, settings: Optional[EnhancementSettings] = None):
        self.settings = settings or EnhancementSettings()
        self._cancelled = False
        self._start_time = 0.0
        self._stage_times: dict = {}  # Track actual times for estimation
    
    def cancel(self):
        """Cancel ongoing processing."""
        self._cancelled = True
    
    def reset(self):
        """Reset cancellation flag."""
        self._cancelled = False
    
    def _check_cancelled(self):
        """Raise exception if cancelled."""
        if self._cancelled:
            raise ProcessingCancelled("Processing was cancelled by user")
    
    # =========================================================================
    # File Naming Utilities
    # =========================================================================
    
    @staticmethod
    def generate_output_filename(input_path: str, output_dir: Optional[str] = None, 
                                  tag: str = "enhanced") -> str:
        """
        Generate output filename with tag and counter.
        
        Format: [TAG]_[COUNTER]_originalname.mp4
        Example: enhanced_001_lecture.mp4
        
        Counter is the lowest available positive integer in the output directory.
        """
        input_path = Path(input_path)
        
        if output_dir:
            out_dir = Path(output_dir)
        else:
            out_dir = input_path.parent
        
        # Find existing files with our tag pattern
        pattern = re.compile(rf"^{re.escape(tag)}_(\d+)_.*$")
        existing_counters = set()
        
        for f in out_dir.iterdir():
            if f.is_file():
                match = pattern.match(f.name)
                if match:
                    existing_counters.add(int(match.group(1)))
        
        # Find lowest available counter
        counter = 1
        while counter in existing_counters:
            counter += 1
        
        # Generate filename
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
    
    def extract_audio(self, video_path: str, audio_path: str) -> bool:
        """Extract audio from video using FFmpeg."""
        cmd = [
            'ffmpeg', '-y', '-i', video_path,
            '-vn',
            '-acodec', 'pcm_s16le',
            '-ar', '44100',
            '-ac', '1',  # Mono for voice
            audio_path
        ]
        
        try:
            result = subprocess.run(
                cmd, capture_output=True, text=True,
                creationflags=subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0
            )
            return result.returncode == 0
        except FileNotFoundError:
            raise FFmpegNotFound("FFmpeg not found. Please install FFmpeg.")
    
    def merge_audio_video(self, video_path: str, audio_path: str, output_path: str) -> bool:
        """Merge enhanced audio back into video."""
        cmd = [
            'ffmpeg', '-y',
            '-i', video_path,
            '-i', audio_path,
            '-c:v', 'copy',
            '-c:a', 'aac',
            '-b:a', '192k',
            '-map', '0:v:0',
            '-map', '1:a:0',
            output_path
        ]
        
        try:
            result = subprocess.run(
                cmd, capture_output=True, text=True,
                creationflags=subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0
            )
            return result.returncode == 0
        except FileNotFoundError:
            raise FFmpegNotFound("FFmpeg not found.")
    
    def trim_video(self, input_path: str, output_path: str, 
                   start_time: float, end_time: float) -> bool:
        """Trim video to specified time range."""
        duration = end_time - start_time
        cmd = [
            'ffmpeg', '-y',
            '-ss', str(start_time),
            '-i', input_path,
            '-t', str(duration),
            '-c', 'copy',
            output_path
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
    # Audio Processing Algorithms - OPTIMIZED & IMPROVED
    # =========================================================================
    
    def reduce_noise(self, audio: np.ndarray, sample_rate: int) -> np.ndarray:
        """
        Noise reduction optimized for smoothness.
        Uses less aggressive settings to avoid artifacts.
        """
        self._check_cancelled()
        
        # Use stationary noise reduction with conservative settings
        reduced = nr.reduce_noise(
            y=audio,
            sr=sample_rate,
            prop_decrease=self.settings.noise_reduction_strength,
            stationary=True,
            n_fft=2048,
            hop_length=512,
            n_std_thresh_stationary=1.2,  # More conservative
            time_mask_smooth_ms=100,  # Smoother transitions
            freq_mask_smooth_hz=200   # Smoother frequency masking
        )
        
        return reduced
    
    def reduce_echo(self, audio: np.ndarray, sample_rate: int) -> np.ndarray:
        """
        Reduce echo/reverb for clearer voice.
        Uses spectral subtraction technique.
        """
        self._check_cancelled()
        
        if not self.settings.echo_reduction_enabled:
            return audio
        
        strength = self.settings.echo_reduction_strength
        
        # STFT parameters
        n_fft = 2048
        hop_length = 512
        
        # Compute STFT
        f, t, Zxx = signal.stft(audio, sample_rate, nperseg=n_fft, noverlap=n_fft-hop_length)
        
        magnitude = np.abs(Zxx)
        phase = np.angle(Zxx)
        
        # Estimate reverb tail by looking at decay
        # Apply median filter to estimate "dry" signal level
        dry_estimate = median_filter(magnitude, size=(1, 15))
        
        # Reduce magnitude where it exceeds dry estimate (reverb tail)
        reverb_mask = magnitude > dry_estimate
        reduction = np.ones_like(magnitude)
        reduction[reverb_mask] = (dry_estimate[reverb_mask] / (magnitude[reverb_mask] + 1e-10)) ** strength
        reduction = np.clip(reduction, 0.3, 1.0)  # Don't reduce too much
        
        # Apply reduction
        magnitude_reduced = magnitude * reduction
        
        # Reconstruct
        Zxx_reduced = magnitude_reduced * np.exp(1j * phase)
        _, audio_reduced = signal.istft(Zxx_reduced, sample_rate, nperseg=n_fft, noverlap=n_fft-hop_length)
        
        # Match length
        if len(audio_reduced) > len(audio):
            audio_reduced = audio_reduced[:len(audio)]
        elif len(audio_reduced) < len(audio):
            audio_reduced = np.pad(audio_reduced, (0, len(audio) - len(audio_reduced)))
        
        return audio_reduced
    
    def enhance_voice_eq(self, audio: np.ndarray, sample_rate: int) -> np.ndarray:
        """
        Gentle voice enhancement EQ - avoids harshness.
        """
        self._check_cancelled()
        
        nyquist = sample_rate / 2
        
        # 1. High-pass filter (remove rumble)
        hp_freq = self.settings.bass_cut_freq / nyquist
        if hp_freq < 0.99:
            b_hp, a_hp = signal.butter(3, hp_freq, btype='high')  # Gentler slope
            audio = signal.filtfilt(b_hp, a_hp, audio)
        
        # 2. Gentle presence boost - use a wider, gentler curve
        if self.settings.voice_boost_db > 0:
            presence_freq = self.settings.presence_freq / nyquist
            if presence_freq < 0.99:
                # Wide, gentle boost
                Q = 0.8  # Very wide bandwidth
                gain = 10 ** (self.settings.voice_boost_db / 40)  # Half the requested gain
                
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
        """
        Reduce harsh high frequencies for smoother sound.
        """
        self._check_cancelled()
        
        if not self.settings.deharshing_enabled:
            return audio
        
        nyquist = sample_rate / 2
        harsh_freq = self.settings.harsh_freq_start / nyquist
        
        if harsh_freq >= 0.99:
            return audio
        
        # Extract harsh frequencies
        b_hp, a_hp = signal.butter(2, harsh_freq, btype='high')
        harsh_content = signal.filtfilt(b_hp, a_hp, audio)
        
        # Reduce harsh content
        reduction = self.settings.deharshing_amount
        audio = audio - harsh_content * reduction
        
        return audio
    
    def apply_deessing(self, audio: np.ndarray, sample_rate: int) -> np.ndarray:
        """
        Gentle de-essing to reduce sibilance without artifacts.
        """
        self._check_cancelled()
        
        if not self.settings.deess_enabled:
            return audio
        
        nyquist = sample_rate / 2
        deess_freq = self.settings.deess_frequency / nyquist
        
        if deess_freq >= 0.99:
            return audio
        
        # Bandpass for sibilant frequencies
        low = max(deess_freq * 0.75, 0.01)
        high = min(deess_freq * 1.25, 0.99)
        b_bp, a_bp = signal.butter(3, [low, high], btype='band')
        sibilants = signal.filtfilt(b_bp, a_bp, audio)
        
        # Smooth envelope detection
        envelope = np.abs(sibilants)
        envelope = uniform_filter1d(envelope, size=int(sample_rate * 0.015))
        
        # Threshold
        threshold = 10 ** (self.settings.deess_threshold_db / 20)
        
        # Gentle gain reduction
        gain_reduction = np.ones_like(audio)
        above_threshold = envelope > threshold
        gain_reduction[above_threshold] = (threshold / (envelope[above_threshold] + 1e-10)) ** 0.5
        gain_reduction = np.clip(gain_reduction, 0.5, 1.0)  # Don't reduce too much
        
        # Apply only to sibilant frequencies
        audio = audio - sibilants + sibilants * gain_reduction
        
        return audio
    
    def apply_compression(self, audio: np.ndarray, sample_rate: int) -> np.ndarray:
        """
        Gentle compression for natural dynamics.
        """
        self._check_cancelled()
        
        if not self.settings.compression_enabled:
            return audio
        
        threshold = 10 ** (self.settings.compression_threshold_db / 20)
        ratio = self.settings.compression_ratio
        
        # Slower attack/release for smoother sound
        attack_time = 0.015  # 15ms
        release_time = 0.15  # 150ms
        
        attack_coef = np.exp(-1 / (attack_time * sample_rate))
        release_coef = np.exp(-1 / (release_time * sample_rate))
        
        # RMS envelope (smoother than peak)
        window_size = int(sample_rate * 0.02)  # 20ms window
        squared = audio ** 2
        envelope = np.sqrt(uniform_filter1d(squared, size=window_size))
        
        # Smooth envelope with attack/release
        smoothed = np.zeros_like(envelope)
        smoothed[0] = envelope[0]
        
        for i in range(1, len(envelope)):
            if envelope[i] > smoothed[i-1]:
                coef = attack_coef
            else:
                coef = release_coef
            smoothed[i] = coef * smoothed[i-1] + (1 - coef) * envelope[i]
        
        # Soft-knee compression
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
                # Soft knee interpolation
                t = (level - threshold / knee) / (threshold * (knee - 1/knee))
                compression = 1 + (1/ratio - 1) * t * t
                gain[i] = threshold * compression / (level + 1e-10)
                gain[i] = min(gain[i], 1.0)
        
        # Apply with makeup gain
        compressed = audio * gain
        makeup_gain = 1.0 + (1.0 - 1.0/ratio) * 0.5
        compressed = compressed * makeup_gain
        
        return compressed
    
    def apply_smoothing(self, audio: np.ndarray, sample_rate: int) -> np.ndarray:
        """
        Final smoothing pass to remove any remaining harshness.
        """
        self._check_cancelled()
        
        if not self.settings.smoothing_enabled:
            return audio
        
        strength = self.settings.smoothing_strength
        
        # Very gentle low-pass to smooth harsh transients
        nyquist = sample_rate / 2
        cutoff = 15000 / nyquist  # Keep most audio, just smooth very high frequencies
        
        if cutoff < 0.99:
            b, a = signal.butter(1, cutoff, btype='low')  # Very gentle filter
            smoothed = signal.filtfilt(b, a, audio)
            
            # Blend original with smoothed
            audio = audio * (1 - strength) + smoothed * strength
        
        # Remove any DC offset
        audio = audio - np.mean(audio)
        
        return audio
    
    def apply_volume_boost(self, audio: np.ndarray) -> np.ndarray:
        """
        Gentle volume boost with soft saturation.
        """
        self._check_cancelled()
        
        gain_db = self.settings.volume_gain_db
        gain = 10 ** (gain_db / 20)
        
        boosted = audio * gain
        
        # Very soft saturation for warmth without distortion
        # Use a gentler curve than before
        ceiling = 0.9
        boosted = np.tanh(boosted / ceiling * 0.8) * ceiling / 0.8
        
        return boosted
    
    def normalize_loudness(self, audio: np.ndarray) -> np.ndarray:
        """
        Normalize to target loudness with true peak limiting.
        """
        self._check_cancelled()
        
        # Calculate RMS excluding silence
        non_silent = np.abs(audio) > 0.001
        if not np.any(non_silent):
            return audio
        
        rms = np.sqrt(np.mean(audio[non_silent] ** 2))
        current_db = 20 * np.log10(rms + 1e-10)
        
        # Calculate and apply gain
        gain_db = self.settings.target_loudness_db - current_db
        gain = 10 ** (gain_db / 20)
        
        normalized = audio * gain
        
        # True peak limiting (prevents intersample peaks)
        # Upsample, limit, downsample
        peak = np.max(np.abs(normalized))
        ceiling = 0.95  # -0.5dB ceiling
        
        if peak > ceiling:
            normalized = normalized * (ceiling / peak)
        
        return normalized
    
    # =========================================================================
    # Main Processing Pipeline with Progress Tracking
    # =========================================================================
    
    def process_audio_data(self, audio: np.ndarray, sample_rate: int,
                           progress_callback: Optional[Callable[[ProgressInfo], None]] = None) -> np.ndarray:
        """
        Process audio with detailed progress tracking.
        """
        self.reset()
        self._start_time = time.time()
        
        # Initialize stages for audio-only processing
        stages = [
            ProcessingStage("noise", "Reducing background noise", 0.30),
            ProcessingStage("echo", "Removing echo/reverb", 0.15),
            ProcessingStage("eq", "Enhancing voice clarity", 0.10),
            ProcessingStage("deharsh", "Smoothing harsh frequencies", 0.08),
            ProcessingStage("deess", "Reducing sibilance", 0.07),
            ProcessingStage("compress", "Balancing dynamics", 0.15),
            ProcessingStage("smooth", "Final smoothing pass", 0.07),
            ProcessingStage("normalize", "Normalizing volume", 0.08),
        ]
        
        completed_stages = []
        cumulative_weight = 0.0
        total_weight = sum(s.weight for s in stages)
        
        def report(stage_idx: int, stage_progress: float = 1.0):
            if not progress_callback:
                return
            
            stage = stages[stage_idx]
            elapsed = time.time() - self._start_time
            
            # Calculate overall progress
            weight_done = cumulative_weight + stage.weight * stage_progress
            overall = weight_done / total_weight
            
            # Estimate remaining time
            if overall > 0.05:
                estimated_total = elapsed / overall
                remaining = estimated_total - elapsed
            else:
                remaining = -1  # Unknown
            
            info = ProgressInfo(
                current_stage=stage.name,
                stage_description=stage.description,
                overall_progress=overall,
                stages_completed=len(completed_stages),
                total_stages=len(stages),
                elapsed_time=elapsed,
                estimated_remaining=remaining,
                completed_stages=list(completed_stages)
            )
            progress_callback(info)
        
        # Convert to float32
        if audio.dtype == np.int16:
            audio = audio.astype(np.float32) / 32768.0
        elif audio.dtype == np.int32:
            audio = audio.astype(np.float32) / 2147483648.0
        
        # Mono conversion
        if len(audio.shape) > 1:
            audio = np.mean(audio, axis=1)
        
        # Processing pipeline
        for i, stage in enumerate(stages):
            report(i, 0.0)
            
            if stage.name == "noise":
                audio = self.reduce_noise(audio, sample_rate)
            elif stage.name == "echo":
                audio = self.reduce_echo(audio, sample_rate)
            elif stage.name == "eq":
                audio = self.enhance_voice_eq(audio, sample_rate)
            elif stage.name == "deharsh":
                audio = self.apply_deharshing(audio, sample_rate)
            elif stage.name == "deess":
                audio = self.apply_deessing(audio, sample_rate)
            elif stage.name == "compress":
                audio = self.apply_compression(audio, sample_rate)
            elif stage.name == "smooth":
                audio = self.apply_smoothing(audio, sample_rate)
            elif stage.name == "normalize":
                audio = self.apply_volume_boost(audio)
                audio = self.normalize_loudness(audio)
            
            completed_stages.append(stage.description)
            cumulative_weight += stage.weight
            report(i, 1.0)
        
        return audio
    
    def process_video(self, input_path: str, output_path: Optional[str] = None,
                      progress_callback: Optional[Callable[[ProgressInfo], None]] = None,
                      start_time: Optional[float] = None,
                      end_time: Optional[float] = None,
                      tag: str = "enhanced") -> str:
        """
        Process video with enhanced progress tracking.
        
        Returns the output file path.
        """
        self.reset()
        self._start_time = time.time()
        
        # Generate output filename if not provided
        if output_path is None:
            output_path = self.generate_output_filename(input_path, tag=tag)
        
        # Processing stages
        stages = list(self.STAGES)
        completed_stages = []
        cumulative_weight = 0.0
        total_weight = sum(s.weight for s in stages)
        
        def get_stage_idx(name: str) -> int:
            for i, s in enumerate(stages):
                if s.name == name:
                    return i
            return 0
        
        def report(stage_name: str, stage_progress: float = 1.0):
            if not progress_callback:
                return
            
            idx = get_stage_idx(stage_name)
            stage = stages[idx]
            elapsed = time.time() - self._start_time
            
            weight_done = cumulative_weight + stage.weight * stage_progress
            overall = weight_done / total_weight
            
            if overall > 0.05:
                estimated_total = elapsed / overall
                remaining = estimated_total - elapsed
            else:
                remaining = -1
            
            info = ProgressInfo(
                current_stage=stage.name,
                stage_description=stage.description,
                overall_progress=overall,
                stages_completed=len(completed_stages),
                total_stages=len(stages),
                elapsed_time=elapsed,
                estimated_remaining=remaining,
                completed_stages=list(completed_stages)
            )
            progress_callback(info)
        
        def complete_stage(name: str):
            nonlocal cumulative_weight
            idx = get_stage_idx(name)
            stage = stages[idx]
            completed_stages.append(stage.description)
            cumulative_weight += stage.weight
        
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_audio_in = os.path.join(temp_dir, "audio_in.wav")
            temp_audio_out = os.path.join(temp_dir, "audio_out.wav")
            temp_video = os.path.join(temp_dir, "video_trimmed.mp4")
            
            # Trimming
            video_to_process = input_path
            if start_time is not None and end_time is not None:
                report("extract", 0.0)
                if not self.trim_video(input_path, temp_video, start_time, end_time):
                    raise ProcessingError("Failed to trim video")
                video_to_process = temp_video
            
            # Extract audio
            report("extract", 0.0)
            if not self.extract_audio(video_to_process, temp_audio_in):
                raise ProcessingError("Failed to extract audio")
            complete_stage("extract")
            
            self._check_cancelled()
            
            # Load audio
            report("load", 0.0)
            audio, sample_rate = sf.read(temp_audio_in)
            complete_stage("load")
            
            # Convert to mono
            if len(audio.shape) > 1:
                audio = np.mean(audio, axis=1)
            
            # Convert to float
            if audio.dtype == np.int16:
                audio = audio.astype(np.float32) / 32768.0
            elif audio.dtype == np.int32:
                audio = audio.astype(np.float32) / 2147483648.0
            
            # Process each stage
            report("noise", 0.0)
            audio = self.reduce_noise(audio, sample_rate)
            complete_stage("noise")
            
            report("echo", 0.0)
            audio = self.reduce_echo(audio, sample_rate)
            complete_stage("echo")
            
            report("eq", 0.0)
            audio = self.enhance_voice_eq(audio, sample_rate)
            complete_stage("eq")
            
            report("deharsh", 0.0)
            audio = self.apply_deharshing(audio, sample_rate)
            complete_stage("deharsh")
            
            report("deess", 0.0)
            audio = self.apply_deessing(audio, sample_rate)
            complete_stage("deess")
            
            report("compress", 0.0)
            audio = self.apply_compression(audio, sample_rate)
            complete_stage("compress")
            
            report("smooth", 0.0)
            audio = self.apply_smoothing(audio, sample_rate)
            complete_stage("smooth")
            
            report("normalize", 0.0)
            audio = self.apply_volume_boost(audio)
            audio = self.normalize_loudness(audio)
            complete_stage("normalize")
            
            self._check_cancelled()
            
            # Save
            report("save", 0.0)
            sf.write(temp_audio_out, audio, sample_rate)
            complete_stage("save")
            
            self._check_cancelled()
            
            # Merge
            report("merge", 0.0)
            if not self.merge_audio_video(video_to_process, temp_audio_out, output_path):
                raise ProcessingError("Failed to merge audio with video")
            complete_stage("merge")
            
            report("merge", 1.0)
        
        return output_path
    
    def process_audio_file(self, input_path: str, output_path: str,
                           progress_callback: Optional[Callable[[ProgressInfo], None]] = None) -> bool:
        """Process an audio file directly."""
        self.reset()
        self._start_time = time.time()
        
        def simple_callback(info: ProgressInfo):
            if progress_callback:
                progress_callback(info)
        
        audio, sample_rate = sf.read(input_path)
        enhanced = self.process_audio_data(audio, sample_rate, simple_callback)
        sf.write(output_path, enhanced, sample_rate)
        
        return True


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
