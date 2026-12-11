# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [1.3.0] - 2026-12-11

### Added
- **Class Video Maker**: combines a class video with a separate microphone recording
  into one synchronized, verified MP4 in three clicks. Opens by default.
- Synchronization engine (`acoustix_tuner.sync`): fingerprint search, sub-millisecond
  phase correlation, robust offset + clock-drift fit, pause detection, confidence.
- Media layer (`acoustix_tuner.media`): bundled-FFmpeg lookup, FFprobe inspection,
  cancellable FFmpeg with real progress, picture-copying muxer, output verification.
- `AudioProcessor.enhance_stream()`: enhancement of any length in bounded memory, with
  crossfaded overlapping chunks processed in parallel.
- `acoustix-class-video` command line, `--self-test`, `--enhancer`.
- Windows installer (per-user, FFmpeg bundled) built and self-tested by GitHub Actions.
- User guide, Windows guide, developer notes; unit, end-to-end, GUI and two-hour tests
  (phone-style 15 GB, 1080p MOV: exact sync, 5 minutes, 1 GB memory).
- Fixed download link: `releases/latest/download/AcoustixTuner-Setup.exe`, published by
  CI on version tags together with a portable zip.
- Plain message when the output drive cannot hold files over 4 GB (FAT32).

### Fixed
- `pip install` failed: `pyproject.toml` had an invalid empty author e-mail.
- `acoustix-tune` crashed on start: it imported a `ProgressInfo` class that did not exist.
- Six existing tests expected settings values that the code no longer had.
- Debug messages are logged instead of always printed.
- FFmpeg output with non-ASCII characters no longer breaks on Windows.

## [1.0.0] - 2024-10-08

### Added
- Initial release
- Modern GUI application with CustomTkinter
- Waveform visualization with selection support
- Three enhancement presets: Gentle, Standard, Aggressive
- Noise reduction using spectral gating
- Voice enhancement with parametric EQ
- Dynamic range compression with soft-knee
- Volume boost with soft saturation
- Loudness normalization
- De-essing for sibilant reduction
- Command-line interface (CLI)
- Python API for programmatic use
- Video trimming support
- Progress tracking and cancellation
- FFmpeg integration for video processing
- Support for MP4, MKV, AVI, MOV, WebM formats

### Technical Features
- Multi-stage audio processing pipeline
- Soft clipping to prevent distortion
- Look-ahead compression
- RMS-based loudness normalization
