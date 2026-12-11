# Windows: installing, building and troubleshooting

## Installing (end users)

1. Get `AcoustixTuner-Setup-<version>.exe`:
   - from the [latest successful build](https://github.com/madhav921/acoustix-tuner/actions/workflows/windows.yml)
     → **Artifacts** → *AcoustixTuner-Windows-Installer* (a zip containing the setup file), or
   - from the Releases page, if one has been published.
2. Double-click it. It installs into `%LOCALAPPDATA%\Programs\Acoustix Tuner` for the
   current user, so no administrator password is needed, and puts **Class Video Maker**
   on the desktop and in the Start menu.
3. Nothing else is needed: Python, FFmpeg and all libraries are inside. It works
   without an internet connection.

A portable copy (no installer) is the *AcoustixTuner-Windows-Portable* artifact: unzip
it anywhere and run `AcoustixTuner.exe`.

Windows 10 or 11, 64-bit. About 250 MB of disk space for the program, plus room for
the finished videos (about the size of the original video).

## Checking that it works

From a Command Prompt:

```bat
"%LOCALAPPDATA%\Programs\Acoustix Tuner\AcoustixTuner.exe" --self-test "%USERPROFILE%\Desktop\self-test.txt"
```

It makes a short test video and microphone recording with known timing, runs the whole
job, and writes the measured accuracy and `PASSED` or `FAILED` into the text file.
The build pipeline runs exactly this on every build, with nothing else installed.

## Troubleshooting

| Problem | Cause and fix |
|---|---|
| *"Windows protected your PC"* (SmartScreen) | The program is not code-signed. Click **More info → Run anyway**. Only once. |
| Antivirus quarantines `AcoustixTuner.exe` | Programs built with PyInstaller are sometimes flagged by mistake. Restore it and add the install folder as an exception. Building it yourself from source gives an identical result. |
| *"A part of this program is missing (FFmpeg)"* | `ffmpeg\ffmpeg.exe` was removed from the install folder (often by antivirus). Reinstall. Developers can point `ACOUSTIX_FFMPEG_DIR` at a folder containing `ffmpeg.exe` and `ffprobe.exe`. |
| *"There is not enough free space"* | The message says how much more is needed. The finished video is about as large as the original. |
| The finished video was saved in *Videos* instead of next to the original | The original's folder was read-only (for example a phone or SD card connected directly). Copy recordings to the computer first. |
| Very slow | Most of the time goes into voice enhancement; turning it off in Settings roughly halves the time. Working on files on a USB stick or network drive is slower than on the internal disk. |
| Anything else | Settings → **Show the technical log**, and send the newest `acoustix-tuner.log`. It contains every FFmpeg command, the synchronization measurements and any error. |

## Building it yourself

On Windows with Python 3.10–3.13 (64-bit):

```powershell
git clone https://github.com/madhav921/acoustix-tuner.git
cd acoustix-tuner
pip install -e . pyinstaller
python scripts\build_exe.py
```

- FFmpeg is downloaded automatically (a 64-bit GPL build from
  [BtbN/FFmpeg-Builds](https://github.com/BtbN/FFmpeg-Builds)) into `build_cache\`.
  Use `--ffmpeg-dir C:\path\to\ffmpeg\bin` to bundle a copy you already have.
- If [Inno Setup 6](https://jrsoftware.org/isinfo.php) is installed, the installer is
  made as well: `dist\AcoustixTuner-Setup-<version>.exe`.
- The program folder is `dist\AcoustixTuner\`. Test it with
  `dist\AcoustixTuner\AcoustixTuner.exe --self-test report.txt`.

The program looks for FFmpeg in this order: the `ACOUSTIX_FFMPEG_DIR` environment
variable, the `ffmpeg` folder inside the program, the program folder, then `PATH`.

FFmpeg is distributed under the GPL; its licence is copied next to the bundled
`ffmpeg.exe`.
