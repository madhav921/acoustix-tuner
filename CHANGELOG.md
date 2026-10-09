# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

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
