# 🎧 Acoustix Tuner

Clear voice for class recordings. **Class Video Maker** puts the sound from a separate
microphone into the class video, in sync, in three clicks. The original audio-enhancement
tool is still included.

<p align="center"><img src="docs/images/main-window.png" alt="Class Video Maker" width="520"></p>

## ⬇️ Install (Windows)

**[Download AcoustixTuner-Setup.exe](https://github.com/madhav921/acoustix-tuner/releases/latest/download/AcoustixTuner-Setup.exe)**
and double-click it.

- Windows 10/11, 64-bit. No admin password, no Python, no FFmpeg setup, works offline.
- Adds a **Class Video Maker** icon to the desktop.
- If Windows says *"Windows protected your PC"*: **More info → Run anyway** (once).

👩‍🏫 **How to use it:** [User Guide](docs/USER_GUIDE.md) · 🛠️ Problems: [Windows guide](docs/WINDOWS.md)

## 🎬 Create a Class Video with External Microphone Audio

1. **1. SELECT CLASS VIDEO**
2. **2. SELECT MICROPHONE AUDIO**
3. **CREATE MY CLASS VIDEO**

The result is saved next to the video as `<name>_Final.mp4` (then `_Final_2`, …), and
the folder opens by itself. Originals are never changed.

| | |
|---|---|
| **Video** | MP4, MOV, MKV, AVI, WebM. Picture is copied, never re-encoded (H.264, HEVC, AV1, VP9, MPEG-4). Other codecs are converted only after asking. |
| **Microphone** | WAV, MP3, M4A, AAC, FLAC, OGG, any sample rate, mono or stereo. |
| **Sync** | Found from the sound itself. Start offset and clock drift are measured and corrected. |
| **Voice** | Measured first: clean recordings are left alone, noisy ones get gentle cleanup. Can be switched off in Settings. |
| **Safety** | If the files don't match, a recording was paused, or the mic doesn't cover the whole video, it stops and says so instead of guessing. The finished file is checked before it's saved. |

### Tested

| Test | Result |
|---|---|
| 2-hour phone-style class (MOV, 1080p, ~15 GB), 12.3 s offset, 37 ppm drift | offset & drift exact, 0.0 ms error start→end, rotation kept, **5 min**, 1 GB RAM (2-core PC) |
| Offsets −10 to +15 s, drift −150 to +900 ppm, very noisy camera | error < 0.1 ms |
| Real speech through phone AAC on both sides | error < 25 ms (target 50 ms) |
| Wrong file, paused recording, silent camera, corrupt files, cancel | refused or cleaned up, never a bad video |

Automated: 194 tests on Windows and Linux, plus a self-test of the installed program on
every build.

### Limitations

- The camera's own sound must be **on**. It's what the microphone is matched against.
- Each recording must be **one continuous take** (no pausing).
- Needs free disk space about the size of the video (the program checks first).
- Installer isn't code-signed, hence the one-time Windows warning.

## 💻 For developers

```bash
git clone https://github.com/madhav921/acoustix-tuner.git && cd acoustix-tuner
pip install -e .            # needs FFmpeg on PATH when run from source
acoustix-tuner              # Class Video Maker  (--enhancer: audio tool)
acoustix-class-video Class.mp4 Mic.wav          # same job, command line
acoustix-tune lecture.mp4 -o out.mp4 --preset gentle   # audio enhancement only
```

```python
from acoustix_tuner import ClassVideoMaker, UserError
try:
    result = ClassVideoMaker().create("Class.mp4", "Mic.wav")
    print(result.output_path, result.sync.offset, result.sync.drift_ppm)
except UserError as problem:
    print(problem.message)
```

Tests: `pip install pytest psutil && pytest`. Build the Windows program:
`python scripts/build_exe.py` (on Windows). Architecture and algorithm:
[docs/DEVELOPMENT.md](docs/DEVELOPMENT.md). Changes: [CHANGELOG.md](CHANGELOG.md).

**Releasing:** push a tag like `v1.3.1`. GitHub Actions tests, builds, self-tests and
publishes `AcoustixTuner-Setup.exe`, which the download link above always points to.

MIT License · FFmpeg (GPL) is bundled in the Windows program.
