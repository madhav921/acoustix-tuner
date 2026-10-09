"""Tests for the audio processor module."""

import numpy as np
import pytest

from acoustix_tuner import AudioProcessor, EnhancementSettings


class TestEnhancementSettings:
    """Tests for EnhancementSettings dataclass."""
    
    def test_default_settings(self):
        """Test default settings values."""
        settings = EnhancementSettings()
        
        assert settings.noise_reduction_strength == 0.75
        assert settings.voice_boost_db == 4.0
        assert settings.volume_gain_db == 6.0
        assert settings.compression_ratio == 4.0
        assert settings.target_loudness_db == -12.0
        assert settings.deess_enabled is True
        assert settings.compression_enabled is True
    
    def test_preset_gentle(self):
        """Test gentle preset."""
        settings = EnhancementSettings.preset_gentle()
        
        assert settings.noise_reduction_strength == 0.5
        assert settings.voice_boost_db == 2.0
        assert settings.volume_gain_db == 3.0
    
    def test_preset_standard(self):
        """Test standard preset."""
        settings = EnhancementSettings.preset_standard()
        
        assert settings.noise_reduction_strength == 0.75
        assert settings.voice_boost_db == 4.0
    
    def test_preset_aggressive(self):
        """Test aggressive preset."""
        settings = EnhancementSettings.preset_aggressive()
        
        assert settings.noise_reduction_strength == 0.9
        assert settings.voice_boost_db == 6.0
        assert settings.volume_gain_db == 9.0


class TestAudioProcessor:
    """Tests for AudioProcessor class."""
    
    def test_init_default(self):
        """Test processor initialization with defaults."""
        processor = AudioProcessor()
        
        assert processor.settings is not None
        assert processor.settings.noise_reduction_strength == 0.75
    
    def test_init_with_settings(self):
        """Test processor initialization with custom settings."""
        settings = EnhancementSettings(noise_reduction_strength=0.5)
        processor = AudioProcessor(settings)
        
        assert processor.settings.noise_reduction_strength == 0.5
    
    def test_cancel_and_reset(self):
        """Test cancel and reset functionality."""
        processor = AudioProcessor()
        
        assert processor._cancelled is False
        
        processor.cancel()
        assert processor._cancelled is True
        
        processor.reset()
        assert processor._cancelled is False
    
    def test_normalize_loudness(self):
        """Test loudness normalization."""
        processor = AudioProcessor()
        
        # Create a simple test signal
        sample_rate = 44100
        duration = 1.0
        t = np.linspace(0, duration, int(sample_rate * duration))
        audio = 0.1 * np.sin(2 * np.pi * 440 * t)  # Quiet 440Hz sine
        
        normalized = processor.normalize_loudness(audio)
        
        # Should be louder
        assert np.max(np.abs(normalized)) > np.max(np.abs(audio))
    
    def test_volume_boost(self):
        """Test volume boost."""
        processor = AudioProcessor()
        
        # Create a test signal
        audio = np.array([0.1, 0.2, 0.3, 0.2, 0.1])
        
        boosted = processor.apply_volume_boost(audio)
        
        # Should be louder (soft saturation keeps it bounded)
        assert np.max(np.abs(boosted)) >= np.max(np.abs(audio))


class TestProcessingPipeline:
    """Integration tests for the full processing pipeline."""
    
    def test_process_audio_data(self):
        """Test full audio processing pipeline."""
        settings = EnhancementSettings(
            noise_reduction_strength=0.3,  # Light processing for speed
            compression_enabled=False,
            deess_enabled=False
        )
        processor = AudioProcessor(settings)
        
        # Create test audio (1 second of 440Hz sine with noise)
        sample_rate = 44100
        duration = 0.5
        t = np.linspace(0, duration, int(sample_rate * duration))
        clean = 0.3 * np.sin(2 * np.pi * 440 * t)
        noise = 0.05 * np.random.randn(len(t))
        audio = clean + noise
        
        # Process
        processed = processor.process_audio_data(audio, sample_rate)
        
        # Basic checks
        assert processed is not None
        assert len(processed) == len(audio)
        assert not np.any(np.isnan(processed))
        assert not np.any(np.isinf(processed))


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
