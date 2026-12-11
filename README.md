# 🎧 Acoustix Tuner

[![Python](https://img.shields.io/badge/Python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Platform](https://img.shields.io/badge/Platform-Windows%20%7C%20macOS%20%7C%20Linux-lightgrey.svg)]()

**Professional audio enhancement for lectures, podcasts, and presentations.**

Acoustix Tuner automatically enhances voice clarity, removes background noise, and normalizes volume in your video recordings. Perfect for educators, content creators, and anyone who needs crystal-clear audio.

<p align="center">
  <img src="docs/images/main-window.png" alt="Class Video Maker" width="560">
</p>

## 🎬 Create a Class Video with External Microphone Audio

Record the class with a phone or camera, record your voice at the same time with a
wireless or clip-on microphone, and let **Class Video Maker** put the two together:

1. **1. SELECT CLASS VIDEO**
2. **2. SELECT MICROPHONE AUDIO**
3. **CREATE MY CLASS VIDEO**

The finished video is saved next to the original as `<name>_Final.mp4`, the folder
opens by itself, and the originals are never touched.

> 👩‍🏫 **For the person making the videos:** see the plain-language
> [User Guide](docs/USER_GUIDE.md). It covers installing, the three clicks, and what
> every message means.

| | |
|---|---|
| ![Working](docs/images/working.png) | ![Finished](docs/images/done.png) |

### What happens automatically

1. Both files are checked and inspected with FFprobe (start times, durations, streams).
2. Low-rate (8 kHz) copies of the camera's sound and the microphone are decoded.
3. Speech-band fingerprints locate a dozen one-minute pieces of the video inside the
   microphone recording; the offset most of them agree on is kept.
4. Phase correlation measures the exact delay at up to 240 places across the whole
   recording (sub-millisecond).
5. A robust straight-line fit separates the **start offset** from **clock drift** and
   rejects outliers. Drift is corrected only when it is statistically clear and would
   matter (more than 5 ms over the video).
6. If the evidence is weak, the recordings don't belong together, or one of them was
   paused, it **stops and says so** instead of guessing.
7. The microphone is retimed onto the video's timeline (trim or delay, plus true
   resampling for drift) and, if it needs it, gently enhanced in bounded memory.
8. The original picture is **copied, not re-encoded**, together with the new sound
   (AAC 192 kbit/s, 48 kHz) into an MP4.
9. The result is verified (streams, durations, timestamps, decoding at beginning, middle
   and end, and that the sound is the microphone and in sync at a dozen points) before
   it gets its final name.

### Supported files

| | Formats |
|---|---|
| Video | MP4, MOV, MKV, AVI, WebM (H.264, H.265/HEVC, AV1, VP9 and MPEG-4 are copied as they are; others such as VP8 are converted after asking) |
| Microphone | WAV, MP3, M4A, AAC, FLAC, OGG/Opus, WMA, any sample rate, mono or stereo |

A stereo microphone file whose second channel is empty or identical (common with
wireless receivers) becomes mono so the voice comes from both speakers.

### Drift correction

Two devices never run at exactly the same speed. Differences of 20–100 parts per
million are normal, which is 70–360 ms by the end of a two-hour class. The engine
measures this from the sound itself, not from file durations (which differ for many
other reasons), and resamples the microphone by exactly that amount. At these rates the
change in pitch is far below anything audible.

### Audio enhancement

The existing Acoustix Tuner engine (`AudioProcessor`) is reused. The recording is
measured first: clean, loud recordings are left untouched, slightly noisy ones get
the **gentle** preset and noisy ones the **standard** preset. Echo removal is switched
off for worn microphones, because they hear almost no room echo and the filter can
dull the start of words. Noise is learned from the quietest second of the recording,
so quiet speech is not turned down. It can be switched off in **Settings**.

### When it stops instead of guessing

| Situation | What happens |
|---|---|
| Recordings don't match (wrong file) | Stops: *Could not reliably synchronize the recordings…* |
| Microphone started after / ended before the video | Says how much is missing and offers to use the camera's sound there (never silently) |
| Gap of ≤ 0.5 s at either end | Filled with silence and logged |
| A recording was paused or has a cut | Stops and explains |
| Camera recorded no sound / microphone is silent | Stops and explains |
| Microphone went dead for a while (battery) | Video is made; the time is reported |
| Video codec MP4 cannot hold | Asks before converting |

Detailed diagnostics go to a log file (Settings → *Show the technical log*):
`%LOCALAPPDATA%\AcoustixTuner\logs` on Windows, `~/.local/state/AcoustixTuner/logs`
on Linux, `~/Library/Application Support/AcoustixTuner/logs` on macOS.

### Measured accuracy and speed

All numbers below come from the automated tests in this repository.

| Test | Result |
|---|---|
| Synthetic speech, offsets −10 s to +15 s, drift −150 to +900 ppm, camera SNR down to −5 dB | worst error < 0.02 ms at beginning, middle and end |
| Real (synthesized) human speech, phone AAC on both sides, −85 ppm drift | < 25 ms required, typically < 1 ms |
| Teacher walking 1–6 m from the camera (sound delay varying by 15 ms) | stays within 25 ms |
| Two-hour 720p class, 12.3 s offset, 37 ppm drift, 90 s silence, 2.8 GB video | offset and drift found exactly, 0.0 ms error at 1 %, 25 %, 50 %, 75 %, 99 %; **6 min 7 s** in total; peak memory 1.0 GB (2-core cloud VM) |

Two-hour run, stage by stage (2 CPU cores): decode sound 98 s (16 s with the files
already in the disk cache), synchronize 9 s, enhance 178 s, write MP4 59 s, verify 21 s.
Without enhancement the whole job is roughly 3 minutes. The picture itself is never
decoded or encoded.

### Known limitations

- **The camera's own sound is required.** Synchronization works by comparing it with the
  microphone. A muted camera, or a camera far away in a very loud room (speech more than
  ~10 dB below the noise), cannot be synchronized; the program says so.
- **One continuous take each.** If either recording was paused, the parts cannot be
  joined automatically (the program detects this and stops).
- **Clock drift is assumed to be steady.** Every device tested behaves this way; a
  device whose speed wanders during a recording would be reported as unreliable.
- **Moving speaker.** Sound takes 3 ms per metre to reach the camera. The microphone is
  aligned to the *camera's* hearing, so a teacher 10 m from the camera is placed about
  30 ms late, which is below what viewers notice (lip-sync is noticed above roughly
  45 ms early or 125 ms late).
- Variable-frame-rate phone video is copied as is; its timestamps are preserved.
- **Memory** grows slowly with length (about 1 GB for two hours, mostly memory-mapped
  working files). Recordings of 4–5 hours should work on a laptop with 8 GB.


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
| 🎬 **Class Video Maker** | Joins a video with a separate microphone recording, synchronized and verified |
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

### Windows program (no Python needed)

Download **AcoustixTuner-Setup-x.y.z.exe** from the
[Actions page](https://github.com/madhav921/acoustix-tuner/actions/workflows/windows.yml)
(open the latest green run → *Artifacts*) or from Releases, and double-click it. It
installs for the current user (no administrator password), brings its own FFmpeg, adds
a **Class Video Maker** icon, and works offline. See
[Windows installation and troubleshooting](docs/WINDOWS.md).

### System Requirement: FFmpeg

When running from source, FFmpeg is required. Install it first:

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
acoustix-tuner                        # Class Video Maker
acoustix-tuner --enhancer             # original audio enhancement tool
python -m acoustix_tuner --self-test  # end-to-end check of this installation
```

#### 🎬 Class video from the command line

```bash
acoustix-class-video Class.mp4 Microphone.wav
acoustix-class-video Class.mp4 Microphone.wav --no-enhance --use-camera-sound --json
```

#### ⌨️ Command Line

```bash
# Basic usage
acoustix-tune lecture.mp4 -o lecture_enhanced.mp4

# Use aggressive preset for noisy recordings
acoustix-tune lecture.mp4 -o output.mp4 --preset aggressive

# Custom settings
acoustix-tune lecture.mp4 -o output.mp4 --noise 0.9 --boost 5 --volume 9 --loudness -10

# Trim video from 1:30 to 45:00
acoustix-tune lecture.mp4 -o output.mp4 --trim 1:30 45:00
```

#### 🐍 Python API

```python
from acoustix_tuner import ClassVideoMaker, ClassVideoOptions, UserError

maker = ClassVideoMaker(ClassVideoOptions(enhance=True))
try:
    result = maker.create("Class.mp4", "Microphone.wav",
                          progress_callback=lambda percent, stage: print(percent, stage))
    print(result.output_path, result.sync.offset, result.sync.drift_ppm)
except UserError as problem:
    print(problem.message)          # plain language; problem.remedy says what could fix it
```

Audio enhancement only:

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
    progress_callback=lambda percent, stage: print(f"{percent:.0f}% {stage}")
)
```

## ⚙️ Configuration

### Presets

| Preset | Best For | Noise | Voice Boost | Volume | Loudness |
|--------|----------|-------|-------------|--------|----------|
| 🌿 **Gentle** | High-quality recordings | 40% | +1.5 dB | +2 dB | -16 dB |
| ⚖️ **Standard** | Most lectures | 65% | +2.5 dB | +4 dB | -14 dB |
| 💪 **Aggressive** | Noisy environments | 80% | +3.5 dB | +6 dB | -12 dB |

### Settings Reference

| Setting | Range | Default | Description |
|---------|-------|---------|-------------|
| `noise_reduction_strength` | 0.0 - 1.0 | 0.65 | Higher = more aggressive noise removal |
| `voice_boost_db` | 0 - 10 dB | 2.5 | Boost speech clarity frequencies |
| `volume_gain_db` | 0 - 12 dB | 4.0 | Additional volume boost |
| `compression_ratio` | 1:1 - 10:1 | 3:1 | Dynamic range compression |
| `target_loudness_db` | -24 to -6 dB | -14 dB | Final output loudness |
| `deess_enabled` | true/false | true | Reduce harsh 's' sounds |

## 📁 Project Structure

```
acoustix-tuner/
├── acoustix_tuner/
│   ├── processor.py         # Audio enhancement engine (AudioProcessor)
│   ├── class_video.py       # Class Video Maker pipeline
│   ├── class_video_gui.py   # Class Video Maker window
│   ├── gui.py               # Audio enhancement window (--enhancer)
│   ├── cli.py               # acoustix-tune
│   ├── cli_class_video.py   # acoustix-class-video
│   ├── self_test.py         # --self-test
│   ├── sync/                # Synchronization engine (pure NumPy, no files)
│   └── media/               # FFmpeg: probe, run, retime, mux, verify
├── tests/                   # Unit, end-to-end, GUI and two-hour tests
├── scripts/build_exe.py     # Windows program + installer
├── installer/               # Inno Setup script
└── docs/                    # User guide, Windows guide, developer notes
```

Developer notes: [docs/DEVELOPMENT.md](docs/DEVELOPMENT.md).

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

## 🔨 Building the Windows Program

Every push builds it on GitHub Actions, runs the packaged program's self-test with
nothing else installed, installs it silently and runs the self-test again. To build
locally on Windows:

```powershell
pip install -e . pyinstaller
python scripts\build_exe.py          # downloads FFmpeg, builds, makes the installer
```

Details in [docs/WINDOWS.md](docs/WINDOWS.md).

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
