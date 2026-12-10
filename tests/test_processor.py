"""Tests for the audio processor module."""

import sys

import numpy as np
import pytest

from acoustix_tuner import AudioProcessor, EnhancementSettings, ProcessingCancelled


class TestEnhancementSettings:
    """Tests for EnhancementSettings dataclass."""
    
    def test_default_settings(self):
        """Test default settings values."""
        settings = EnhancementSettings()
        
        assert settings.noise_reduction_strength == 0.65
        assert settings.voice_boost_db == 2.5
        assert settings.volume_gain_db == 4.0
        assert settings.compression_ratio == 3.0
        assert settings.target_loudness_db == -14.0
        assert settings.deess_enabled is True
        assert settings.compression_enabled is True
    
    def test_preset_gentle(self):
        """Test gentle preset."""
        settings = EnhancementSettings.preset_gentle()
        
        assert settings.noise_reduction_strength == 0.4
        assert settings.voice_boost_db == 1.5
        assert settings.volume_gain_db == 2.0
    
    def test_preset_standard(self):
        """Test standard preset."""
        settings = EnhancementSettings.preset_standard()
        
        assert settings.noise_reduction_strength == 0.65
        assert settings.voice_boost_db == 2.5
    
    def test_preset_aggressive(self):
        """Test aggressive preset."""
        settings = EnhancementSettings.preset_aggressive()
        
        assert settings.noise_reduction_strength == 0.8
        assert settings.voice_boost_db == 3.5
        assert settings.volume_gain_db == 6.0


class TestAudioProcessor:
    """Tests for AudioProcessor class."""
    
    def test_init_default(self):
        """Test processor initialization with defaults."""
        processor = AudioProcessor()
        
        assert processor.settings is not None
        assert processor.settings.noise_reduction_strength == 0.65
    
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


class TestEnhanceStream:
    """Chunked enhancement must match whole-file enhancement and lose nothing."""
    
    SR = 16000
    
    def run(self, audio, **kwargs):
        position, out, reads = [0], [], []
        
        def read(n):
            block = audio[position[0]:position[0] + n]
            position[0] += len(block)
            reads.append(len(block))
            return block
        
        processor = AudioProcessor(EnhancementSettings.preset_gentle())
        gain = processor.enhance_stream(read, out.append, self.SR, **kwargs)
        return processor, np.concatenate(out), gain, reads
    
    @pytest.mark.parametrize("samples", [1, 500, 16000 * 5, 16000 * 5 + 1, 16000 * 9 - 1, 16000 * 23 + 77])
    @pytest.mark.parametrize("channels", [1, 2])
    def test_no_sample_is_lost(self, samples, channels):
        audio = np.random.default_rng(0).normal(0, 0.1, (samples, channels)).astype(np.float32)
        _, out, _, _ = self.run(audio, chunk_seconds=5)
        assert out.shape == audio.shape
        assert np.all(np.isfinite(out))
    
    def test_matches_whole_file_without_clicks(self):
        noise = np.random.default_rng(1).normal(0, 0.003, self.SR * 40)
        t = np.arange(self.SR * 40) / self.SR
        tone = 0.2 * np.sin(2 * np.pi * 440 * t) * (np.sin(2 * np.pi * 0.7 * t) > 0)
        audio = (tone + noise).astype(np.float32)
        profile = noise[:self.SR].astype(np.float32)
        processor, out, gain, _ = self.run(audio[:, None], chunk_seconds=10, noise_profile=profile)
        whole = processor.enhance_chunk(audio, self.SR, profile)
        rms = lambda x: np.sqrt(np.mean(x ** 2))
        # Gate decisions depend on frame alignment, so tiny differences are expected...
        assert rms(out[:, 0] - whole) < 0.05 * rms(whole)
        # ...but nothing may jump at the joins (every 9 s).
        steps = np.abs(np.diff(out[:, 0]))
        for join in (9, 10, 18, 19, 27, 28):
            at = join * self.SR
            assert steps[at - 50:at + 50].max() <= 1.05 * np.abs(np.diff(whole)).max()
        assert np.max(np.abs(out * gain)) <= 0.951
    
    def test_cancel(self):
        processor = AudioProcessor()
        processor.cancel()
        with pytest.raises(ProcessingCancelled):
            processor.enhance_stream(lambda n: np.zeros((n, 1), np.float32), lambda b: None, self.SR)


def test_cli_imports_and_shows_help(capsys):
    from acoustix_tuner import cli
    with pytest.raises(SystemExit) as stop:
        sys.argv = ["acoustix-tune", "--help"]
        cli.main()
    assert stop.value.code == 0
    assert "--preset" in capsys.readouterr().out


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
