# 🎧 Acoustix Tuner

[![Python](https://img.shields.io/badge/Python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Platform](https://img.shields.io/badge/Platform-Windows%20%7C%20macOS%20%7C%20Linux-lightgrey.svg)]()

**Professional audio enhancement for lectures, podcasts, and presentations.**

Acoustix Tuner automatically enhances voice clarity, removes background noise, and normalizes volume in your video recordings. Perfect for educators, content creators, and anyone who needs crystal-clear audio.

<p align="center">
  <img src="https://via.placeholder.com/800x450/1a1a2e/4a90d9?text=Acoustix+Tuner+GUI" alt="Acoustix Tuner Screenshot" width="700">
</p>

## ✨ Features

| Feature | Description |
|---------|-------------|
| 🔇 **Noise Reduction** | Remove background noise, AC hum, fans, and room tone |
| 🎤 **Voice Enhancement** | Boost speech clarity with intelligent EQ |
| 📊 **Dynamic Compression** | Balance quiet and loud parts for consistent volume |
| 🔊 **Volume Boost** | Make audio significantly louder without distortion |
| ✂️ **De-essing** | Reduce harsh sibilant sounds (s, sh, ch) |
| 🎬 **Video Support** | Process MP4, MKV, AVI, MOV, WebM files directly |
| ⏱️ **Trim Selection** | Enhance only a portion of the video |
| 🖥️ **Modern GUI** | Beautiful dark-themed interface with waveform preview |
| ⌨️ **CLI Support** | Automate with command-line interface |
| 🐍 **Python API** | Integrate into your own applications |

## 🚀 Quick Start

### Installation

```bash
# Install from PyPI (recommended)
pip install acoustix-tuner

# Or install from source
git clone https://github.com/madhav921/acoustix-tuner.git
cd acoustix-tuner
pip install -e .
```

### System Requirement: FFmpeg

FFmpeg is required for video processing. Install it first:

**Windows:**
```powershell
winget install FFmpeg
```

**macOS:**
```bash
brew install ffmpeg
```

**Linux:**
```bash
sudo apt install ffmpeg  # Ubuntu/Debian
sudo dnf install ffmpeg  # Fedora
```

### Usage

#### 🖥️ GUI Application (Easiest)

```bash
acoustix-tuner
```

Or:
```bash
python -m acoustix_tuner
```

#### ⌨️ Command Line

```bash
# Basic usage
acoustix-tune lecture.mp4 lecture_enhanced.mp4

# Use aggressive preset for noisy recordings
acoustix-tune lecture.mp4 output.mp4 --preset aggressive

# Custom settings
acoustix-tune lecture.mp4 output.mp4 --noise 0.9 --boost 5 --volume 9 --loudness -10

# Trim video from 1:30 to 45:00
acoustix-tune lecture.mp4 output.mp4 --trim 1:30 45:00
```

#### 🐍 Python API

```python
from acoustix_tuner import AudioProcessor, EnhancementSettings

# Use a preset
settings = EnhancementSettings.preset_aggressive()

# Or customize everything
settings = EnhancementSettings(
    noise_reduction_strength=0.8,
    voice_boost_db=5.0,
    volume_gain_db=8.0,
    compression_ratio=5.0,
    target_loudness_db=-12.0,
    deess_enabled=True
)

# Process video
processor = AudioProcessor(settings)
processor.process_video(
    "input.mp4",
    "output.mp4",
    progress_callback=lambda stage, progress: print(f"{stage}: {progress:.0%}")
)
```

## ⚙️ Configuration

### Presets

| Preset | Best For | Noise | Voice Boost | Volume | Loudness |
|--------|----------|-------|-------------|--------|----------|
| 🌿 **Gentle** | High-quality recordings | 50% | +2 dB | +3 dB | -16 dB |
| ⚖️ **Standard** | Most lectures | 75% | +4 dB | +6 dB | -12 dB |
| 💪 **Aggressive** | Noisy environments | 90% | +6 dB | +9 dB | -10 dB |

### Settings Reference

| Setting | Range | Default | Description |
|---------|-------|---------|-------------|
| `noise_reduction_strength` | 0.0 - 1.0 | 0.75 | Higher = more aggressive noise removal |
| `voice_boost_db` | 0 - 10 dB | 4.0 | Boost speech clarity frequencies |
| `volume_gain_db` | 0 - 12 dB | 6.0 | Additional volume boost |
| `compression_ratio` | 1:1 - 10:1 | 4:1 | Dynamic range compression |
| `target_loudness_db` | -24 to -6 dB | -12 dB | Final output loudness |
| `deess_enabled` | true/false | true | Reduce harsh 's' sounds |

## 📁 Project Structure

```
acoustix-tuner/
├── acoustix_tuner/          # Main package
│   ├── __init__.py          # Package exports
│   ├── __main__.py          # Entry point
│   ├── processor.py         # Core audio processing
│   ├── gui.py               # GUI application
│   └── cli.py               # Command-line interface
├── tests/                   # Test suite
├── docs/                    # Documentation
├── pyproject.toml           # Package configuration
├── README.md                # This file
└── LICENSE                  # MIT License
```

## 🔧 CLI Reference

```
usage: acoustix-tune [-h] [-v] [-p {gentle,standard,aggressive}]
                     [--noise 0.0-1.0] [--boost dB] [--volume dB]
                     [--compression RATIO] [--loudness dB]
                     [--no-deess] [--no-compression]
                     [--trim START END] [-q] [-y]
                     input output

positional arguments:
  input                 Input video file
  output                Output video file

options:
  -h, --help            Show help message
  -v, --version         Show version
  -p, --preset          Enhancement preset (gentle/standard/aggressive)
  --noise               Noise reduction strength (0.0-1.0)
  --boost               Voice clarity boost in dB
  --volume              Volume gain boost in dB
  --compression         Compression ratio
  --loudness            Target loudness in dB
  --no-deess            Disable de-essing
  --no-compression      Disable compression
  --trim START END      Trim to time range (e.g., --trim 1:30 45:00)
  -q, --quiet           Minimal output
  -y, --yes             Overwrite without asking
```

## 🔨 Building Standalone Executable

```bash
# Install PyInstaller
pip install pyinstaller

# Build
python scripts/build_exe.py

# Output: dist/AcoustixTuner/
```

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

1. Fork the repository
2. Create your feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

## 📝 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- [noisereduce](https://github.com/timsainb/noisereduce) - Noise reduction algorithm
- [CustomTkinter](https://github.com/TomSchimansky/CustomTkinter) - Modern GUI framework
- [FFmpeg](https://ffmpeg.org/) - Video/audio processing

## 📧 Contact

**Madhav** - [@madhav921](https://github.com/madhav921)

Project Link: [https://github.com/madhav921/acoustix-tuner](https://github.com/madhav921/acoustix-tuner)

---

<p align="center">
  Made with ❤️ for better audio
</p>
