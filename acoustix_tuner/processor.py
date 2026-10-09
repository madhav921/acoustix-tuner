"""
Audio Processing Engine
=======================
Core audio enhancement algorithms for lecture recordings.

This module provides professional-grade audio processing:
- Multi-band noise reduction
- Voice enhancement with parametric EQ
- Dynamic range compression with look-ahead
- Loudness normalization (EBU R128 style)
- De-essing for harsh sibilants
- Audio extraction and merging with video
"""

import os
import subprocess
import tempfile
from dataclasses import dataclass
from typing import Callable, Optional, Tuple
from pathlib import Path

import numpy as np
import noisereduce as nr
from scipy import signal
from scipy.ndimage import uniform_filter1d
import soundfile as sf


@dataclass
class EnhancementSettings:
    """Configuration for audio enhancement."""
    
    # Noise reduction
    noise_reduction_strength: float = 0.75  # 0.0 to 1.0
    
    # Voice enhancement
    voice_boost_db: float = 4.0  # dB boost for clarity frequencies (increased from 3.0)
    bass_cut_freq: int = 80  # Hz - cut rumble below this
    presence_freq: int = 2500  # Hz - center frequency for presence boost
    
    # Volume boost
    volume_gain_db: float = 6.0  # Additional volume boost in dB (NEW)
    
    # Dynamics
    compression_enabled: bool = True
    compression_ratio: float = 4.0  # 2:1 to 8:1 typical
    compression_threshold_db: float = -24.0  # Lower threshold for more compression
    
    # Output
    target_loudness_db: float = -12.0  # Louder output (-16 was too quiet)
    
    # De-essing
    deess_enabled: bool = True
    deess_frequency: int = 6000  # Hz
    deess_threshold_db: float = -15.0
    
    @classmethod
    def preset_gentle(cls) -> 'EnhancementSettings':
        """Gentle enhancement - minimal processing."""
        return cls(
            noise_reduction_strength=0.5,
            voice_boost_db=2.0,
            volume_gain_db=3.0,
            compression_ratio=2.5,
            compression_threshold_db=-20.0,
            target_loudness_db=-16.0,
            deess_enabled=False
        )
    
    @classmethod
    def preset_standard(cls) -> 'EnhancementSettings':
        """Standard enhancement - balanced processing."""
        return cls()  # Default values (louder defaults now)
    
    @classmethod
    def preset_aggressive(cls) -> 'EnhancementSettings':
        """Aggressive enhancement - maximum clarity and volume."""
        return cls(
            noise_reduction_strength=0.9,
            voice_boost_db=6.0,
            volume_gain_db=9.0,
            compression_ratio=6.0,
            compression_threshold_db=-28.0,
            target_loudness_db=-10.0,
            deess_enabled=True
        )


class AudioProcessor:
    """
    Professional audio enhancement processor for lecture recordings.
    
    Usage:
        processor = AudioProcessor(settings)
        processor.process_video("input.mp4", "output.mp4", progress_callback)
    """
    
    def __init__(self, settings: Optional[EnhancementSettings] = None):
        self.settings = settings or EnhancementSettings()
        self._cancelled = False
    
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
    # FFmpeg Operations
    # =========================================================================
    
    def get_video_duration(self, video_path: str) -> float:
        """Get video duration in seconds using FFprobe."""
        cmd = [
            'ffprobe', '-v', 'error',
            '-show_entries', 'format=duration',
            '-of', 'default=noprint_wrappers=1:nokey=1',
            video_path
        ]
        try:
            result = subprocess.run(cmd, capture_output=True, text=True)
            return float(result.stdout.strip())
        except:
            return 0.0
    
    def extract_audio(self, video_path: str, audio_path: str) -> bool:
        """Extract audio from video file using FFmpeg."""
        cmd = [
            'ffmpeg', '-y', '-i', video_path,
            '-vn',  # No video
            '-acodec', 'pcm_s16le',  # 16-bit PCM
            '-ar', '44100',  # 44.1kHz sample rate
            '-ac', '1',  # Mono (better for voice processing)
            audio_path
        ]
        
        try:
            result = subprocess.run(
                cmd, 
                capture_output=True, 
                text=True,
                creationflags=subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0
            )
            return result.returncode == 0
        except FileNotFoundError:
            raise FFmpegNotFound("FFmpeg not found. Please install FFmpeg and add to PATH.")
    
    def merge_audio_video(self, video_path: str, audio_path: str, output_path: str) -> bool:
        """Merge enhanced audio back into video."""
        cmd = [
            'ffmpeg', '-y',
            '-i', video_path,
            '-i', audio_path,
            '-c:v', 'copy',  # Copy video stream (no re-encoding)
            '-c:a', 'aac',   # AAC audio codec
            '-b:a', '192k',  # Good quality audio bitrate
            '-map', '0:v:0', # Take video from first input
            '-map', '1:a:0', # Take audio from second input
            output_path
        ]
        
        try:
            result = subprocess.run(
                cmd, 
                capture_output=True, 
                text=True,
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
            '-c', 'copy',  # Stream copy for speed
            output_path
        ]
        
        try:
            result = subprocess.run(
                cmd, 
                capture_output=True, 
                text=True,
                creationflags=subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0
            )
            return result.returncode == 0
        except:
            return False
    
    # =========================================================================
    # Audio Processing Algorithms
    # =========================================================================
    
    def reduce_noise(self, audio: np.ndarray, sample_rate: int) -> np.ndarray:
        """
        Apply noise reduction using spectral gating.
        
        Uses stationary noise reduction optimized for constant background noise
        like AC, fans, electrical hum, and room tone.
        """
        self._check_cancelled()
        
        reduced = nr.reduce_noise(
            y=audio,
            sr=sample_rate,
            prop_decrease=self.settings.noise_reduction_strength,
            stationary=True,
            n_fft=2048,
            hop_length=512,
            n_std_thresh_stationary=1.5
        )
        
        return reduced
    
    def enhance_voice_eq(self, audio: np.ndarray, sample_rate: int) -> np.ndarray:
        """
        Apply parametric EQ for voice enhancement.
        
        - High-pass filter to remove rumble
        - Presence boost for clarity
        - Gentle high shelf cut to reduce harshness
        """
        self._check_cancelled()
        
        nyquist = sample_rate / 2
        
        # 1. High-pass filter at configured frequency (remove rumble)
        hp_freq = self.settings.bass_cut_freq / nyquist
        if hp_freq < 1.0:
            b_hp, a_hp = signal.butter(4, hp_freq, btype='high')
            audio = signal.filtfilt(b_hp, a_hp, audio)
        
        # 2. Presence boost (speech clarity)
        presence_freq = self.settings.presence_freq / nyquist
        if presence_freq < 1.0:
            # Create a peaking filter
            Q = 1.5  # Bandwidth
            gain_linear = 10 ** (self.settings.voice_boost_db / 20)
            
            # Biquad peaking filter coefficients
            w0 = 2 * np.pi * presence_freq
            A = np.sqrt(gain_linear)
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
        
        # 3. High shelf cut above 8kHz (reduce harshness)
        hs_freq = 8000 / nyquist
        if hs_freq < 1.0:
            b_hs, a_hs = signal.butter(2, hs_freq, btype='low')
            high_content = audio - signal.filtfilt(b_hs, a_hs, audio)
            audio = audio - high_content * 0.25  # Reduce highs by 25%
        
        return audio
    
    def apply_deessing(self, audio: np.ndarray, sample_rate: int) -> np.ndarray:
        """
        Apply de-essing to reduce harsh sibilant sounds (s, sh, ch).
        
        Uses a frequency-selective compressor targeting sibilant frequencies.
        """
        self._check_cancelled()
        
        if not self.settings.deess_enabled:
            return audio
        
        nyquist = sample_rate / 2
        deess_freq = self.settings.deess_frequency / nyquist
        
        if deess_freq >= 1.0:
            return audio
        
        # Extract sibilant frequency band
        b_bp, a_bp = signal.butter(4, [deess_freq * 0.7, min(deess_freq * 1.3, 0.99)], btype='band')
        sibilants = signal.filtfilt(b_bp, a_bp, audio)
        
        # Compute envelope of sibilants
        envelope = np.abs(sibilants)
        envelope = uniform_filter1d(envelope, size=int(sample_rate * 0.01))
        
        # Threshold
        threshold = 10 ** (self.settings.deess_threshold_db / 20)
        
        # Compute gain reduction
        gain_reduction = np.ones_like(audio)
        above_threshold = envelope > threshold
        gain_reduction[above_threshold] = threshold / (envelope[above_threshold] + 1e-10)
        
        # Apply gain reduction only to sibilant frequencies
        audio = audio - sibilants + sibilants * gain_reduction
        
        return audio
    
    def apply_compression(self, audio: np.ndarray, sample_rate: int) -> np.ndarray:
        """
        Apply dynamic range compression with look-ahead.
        
        Makes quiet parts louder and loud parts softer for consistent volume.
        Uses soft-knee compression for natural sound.
        """
        self._check_cancelled()
        
        if not self.settings.compression_enabled:
            return audio
        
        threshold = 10 ** (self.settings.compression_threshold_db / 20)
        ratio = self.settings.compression_ratio
        
        # Timing parameters
        attack_time = 0.005  # 5ms
        release_time = 0.05  # 50ms
        lookahead_time = 0.005  # 5ms look-ahead
        
        attack_coef = np.exp(-1 / (attack_time * sample_rate))
        release_coef = np.exp(-1 / (release_time * sample_rate))
        lookahead_samples = int(lookahead_time * sample_rate)
        
        # Compute envelope with look-ahead
        abs_audio = np.abs(audio)
        
        # Pad for look-ahead
        padded = np.concatenate([abs_audio, np.zeros(lookahead_samples)])
        
        # Take maximum in look-ahead window
        envelope = np.zeros(len(audio))
        for i in range(len(audio)):
            envelope[i] = np.max(padded[i:i + lookahead_samples + 1])
        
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
        knee_width = 0.1  # Soft knee width
        
        gain = np.ones_like(audio)
        
        for i in range(len(audio)):
            level = smoothed[i]
            
            if level <= threshold - knee_width / 2:
                # Below knee - no compression
                gain[i] = 1.0
            elif level >= threshold + knee_width / 2:
                # Above knee - full compression
                gain[i] = (threshold + (level - threshold) / ratio) / (level + 1e-10)
            else:
                # In knee - gradual compression
                knee_factor = (level - (threshold - knee_width / 2)) / knee_width
                compressed_level = threshold + (level - threshold) / (1 + (ratio - 1) * knee_factor)
                gain[i] = compressed_level / (level + 1e-10)
        
        # Apply compression
        compressed = audio * gain
        
        # Make-up gain (compensate for volume reduction)
        makeup_gain = 1.0 / (1.0 / ratio) ** 0.5
        compressed = compressed * makeup_gain
        
        return compressed
    
    def normalize_loudness(self, audio: np.ndarray) -> np.ndarray:
        """
        Normalize to target loudness using RMS measurement.
        
        Applies a soft limiter to prevent clipping.
        """
        self._check_cancelled()
        
        # Calculate current RMS (excluding silence)
        non_silent = np.abs(audio) > 0.001
        if not np.any(non_silent):
            return audio
            
        rms = np.sqrt(np.mean(audio[non_silent] ** 2))
        current_db = 20 * np.log10(rms + 1e-10)
        
        # Calculate required gain
        gain_db = self.settings.target_loudness_db - current_db
        gain = 10 ** (gain_db / 20)
        
        # Apply gain
        normalized = audio * gain
        
        # Soft limiter (tanh-based)
        ceiling = 0.95  # -0.5dB ceiling
        normalized = np.tanh(normalized / ceiling) * ceiling
        
        return normalized
    
    def apply_volume_boost(self, audio: np.ndarray) -> np.ndarray:
        """
        Apply additional volume gain to make the audio more audible.
        
        Uses soft clipping to prevent harsh distortion while allowing
        the audio to be pushed louder.
        """
        self._check_cancelled()
        
        # Apply the configured gain boost
        gain_db = self.settings.volume_gain_db
        gain = 10 ** (gain_db / 20)
        
        boosted = audio * gain
        
        # Soft saturation using tanh - allows pushing volume without harsh clipping
        # This gives a warm, natural sound even when pushed hard
        drive = 1.2  # Saturation amount
        boosted = np.tanh(boosted * drive) / np.tanh(drive)
        
        return boosted
    
    # =========================================================================
    # Main Processing Pipeline
    # =========================================================================
    
    def process_audio_data(self, audio: np.ndarray, sample_rate: int,
                           progress_callback: Optional[Callable[[str, float], None]] = None) -> np.ndarray:
        """
        Process audio data through the full enhancement pipeline.
        
        Args:
            audio: Audio samples as numpy array
            sample_rate: Sample rate in Hz
            progress_callback: Optional callback(stage_name, progress_0_to_1)
            
        Returns:
            Enhanced audio as numpy array
        """
        self.reset()
        
        def report(stage: str, progress: float):
            if progress_callback:
                progress_callback(stage, progress)
        
        # Convert to float32 if needed
        if audio.dtype == np.int16:
            audio = audio.astype(np.float32) / 32768.0
        elif audio.dtype == np.int32:
            audio = audio.astype(np.float32) / 2147483648.0
        
        # Handle stereo by converting to mono
        if len(audio.shape) > 1:
            audio = np.mean(audio, axis=1)
        
        # Processing pipeline
        report("Reducing noise...", 0.08)
        audio = self.reduce_noise(audio, sample_rate)
        
        report("Enhancing voice...", 0.25)
        audio = self.enhance_voice_eq(audio, sample_rate)
        
        report("De-essing...", 0.40)
        audio = self.apply_deessing(audio, sample_rate)
        
        report("Applying compression...", 0.55)
        audio = self.apply_compression(audio, sample_rate)
        
        report("Boosting volume...", 0.70)
        audio = self.apply_volume_boost(audio)
        
        report("Normalizing loudness...", 0.85)
        audio = self.normalize_loudness(audio)
        
        report("Complete", 1.0)
        
        return audio
    
    def process_video(self, input_path: str, output_path: str,
                      progress_callback: Optional[Callable[[str, float], None]] = None,
                      start_time: Optional[float] = None,
                      end_time: Optional[float] = None) -> bool:
        """
        Process a video file: extract audio, enhance it, merge back.
        
        Args:
            input_path: Path to input video file
            output_path: Path for output video file
            progress_callback: Optional callback(stage_name, progress_0_to_1)
            start_time: Optional start time in seconds for trimming
            end_time: Optional end time in seconds for trimming
            
        Returns:
            True if successful
        """
        self.reset()
        
        def report(stage: str, progress: float):
            if progress_callback:
                progress_callback(stage, progress)
        
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_audio_in = os.path.join(temp_dir, "audio_in.wav")
            temp_audio_out = os.path.join(temp_dir, "audio_out.wav")
            temp_video = os.path.join(temp_dir, "video_trimmed.mp4")
            
            # Handle trimming if requested
            video_to_process = input_path
            if start_time is not None and end_time is not None:
                report("Trimming video...", 0.02)
                if not self.trim_video(input_path, temp_video, start_time, end_time):
                    raise ProcessingError("Failed to trim video")
                video_to_process = temp_video
            
            # Extract audio
            report("Extracting audio...", 0.05)
            if not self.extract_audio(video_to_process, temp_audio_in):
                raise ProcessingError("Failed to extract audio from video")
            
            self._check_cancelled()
            
            # Load audio
            report("Loading audio...", 0.1)
            audio, sample_rate = sf.read(temp_audio_in)
            
            # Process audio (this calls the callback internally)
            def audio_progress(stage: str, prog: float):
                # Map 0-1 to 0.1-0.85
                overall = 0.1 + prog * 0.75
                report(stage, overall)
            
            enhanced = self.process_audio_data(audio, sample_rate, audio_progress)
            
            # Save enhanced audio
            report("Saving audio...", 0.88)
            sf.write(temp_audio_out, enhanced, sample_rate)
            
            self._check_cancelled()
            
            # Merge back with video
            report("Merging audio with video...", 0.92)
            if not self.merge_audio_video(video_to_process, temp_audio_out, output_path):
                raise ProcessingError("Failed to merge audio with video")
            
            report("Complete!", 1.0)
        
        return True
    
    def process_audio_file(self, input_path: str, output_path: str,
                           progress_callback: Optional[Callable[[str, float], None]] = None) -> bool:
        """
        Process an audio file directly (WAV, MP3, etc.).
        
        Args:
            input_path: Path to input audio file
            output_path: Path for output audio file
            progress_callback: Optional callback(stage_name, progress_0_to_1)
            
        Returns:
            True if successful
        """
        self.reset()
        
        def report(stage: str, progress: float):
            if progress_callback:
                progress_callback(stage, progress)
        
        report("Loading audio...", 0.05)
        audio, sample_rate = sf.read(input_path)
        
        # Process
        def audio_progress(stage: str, prog: float):
            overall = 0.05 + prog * 0.85
            report(stage, overall)
        
        enhanced = self.process_audio_data(audio, sample_rate, audio_progress)
        
        report("Saving audio...", 0.95)
        sf.write(output_path, enhanced, sample_rate)
        
        report("Complete!", 1.0)
        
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
    """Get media file information using FFprobe."""
    cmd = [
        'ffprobe', '-v', 'quiet',
        '-print_format', 'json',
        '-show_format', '-show_streams',
        file_path
    ]
    
    try:
        result = subprocess.run(
            cmd, 
            capture_output=True, 
            text=True,
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0
        )
        if result.returncode == 0:
            import json
            return json.loads(result.stdout)
    except:
        pass
    
    return {}
