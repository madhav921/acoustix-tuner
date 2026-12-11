# Windows: install, build, troubleshoot

## Install

[AcoustixTuner-Setup.exe](https://github.com/madhav921/acoustix-tuner/releases/latest/download/AcoustixTuner-Setup.exe)
installs to `%LOCALAPPDATA%\Programs\Acoustix Tuner` for the current user. FFmpeg and
Python are inside; nothing else to install. Windows 10/11 64-bit, ~250 MB.
No installer wanted? Use **AcoustixTuner-Portable.zip** from the same
[release](https://github.com/madhav921/acoustix-tuner/releases/latest), unzip, run `AcoustixTuner.exe`.

Check an installation (writes `PASSED`/`FAILED` and the measured sync):

```bat
"%LOCALAPPDATA%\Programs\Acoustix Tuner\AcoustixTuner.exe" --self-test "%USERPROFILE%\Desktop\self-test.txt"
```

## Troubleshooting

| Problem | Fix |
|---|---|
| "Windows protected your PC" | Not code-signed. **More info → Run anyway**. |
| Antivirus removes the program | PyInstaller false positive. Restore it, add the install folder as an exception. |
| "A part of this program is missing (FFmpeg)" | Reinstall (antivirus may have removed `ffmpeg.exe`). |
| "Too big for this drive" | The output folder is a FAT32 USB stick/SD card (4 GB limit). Copy files to the internal disk. |
| Saved in *Videos* instead of next to the video | The video's folder was read-only (e.g. phone connected directly). |
| Phone split one class into several files | Phones do this on FAT32 SD cards. Process each part with its matching microphone part, or record to internal storage. |
| Slow | Voice improvement takes most of the time; switch it off in Settings. Files on USB/network drives are slower. |
| Anything else | Settings → **Show the technical log**, send the newest `acoustix-tuner.log`. |

## Build

```powershell
pip install -e . pyinstaller
python scripts\build_exe.py     # downloads FFmpeg; makes the installer if Inno Setup 6 is installed
dist\AcoustixTuner\AcoustixTuner.exe --self-test report.txt
```

`--ffmpeg-dir C:\path\to\bin` bundles your own FFmpeg. The program looks for FFmpeg in
`ACOUSTIX_FFMPEG_DIR`, then its own `ffmpeg` folder, then `PATH`.
