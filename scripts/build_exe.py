#!/usr/bin/env python
"""
Build Script - Windows Program and Installer
============================================
Creates a standalone Windows program with FFmpeg bundled, then (if Inno Setup is
installed) a one-file installer. Nobody using it needs Python or FFmpeg.

Usage (on Windows, in the project folder):
    pip install -e . pyinstaller
    python scripts/build_exe.py                  # downloads FFmpeg automatically
    python scripts/build_exe.py --ffmpeg-dir C:\\tools\\ffmpeg\\bin

Output:
    dist/AcoustixTuner/AcoustixTuner.exe         # the program folder
    dist/AcoustixTuner-Setup-<version>.exe        # installer (needs Inno Setup 6)
"""

import argparse
import hashlib
import os
import shutil
import subprocess
import sys
import tempfile
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
# GPL build of FFmpeg 7.1 for 64-bit Windows (includes the x264 encoder used when a
# video has to be converted).
FFMPEG_URL = ("https://github.com/BtbN/FFmpeg-Builds/releases/download/latest/"
              "ffmpeg-n7.1-latest-win64-gpl-7.1.zip")


def version() -> str:
    text = (ROOT / "acoustix_tuner" / "__init__.py").read_text(encoding="utf-8")
    return text.split('__version__ = "')[1].split('"')[0]


def fetch_ffmpeg(target: Path, url: str) -> Path:
    """Download FFmpeg and keep only ffmpeg.exe, ffprobe.exe and the licence."""
    target.mkdir(parents=True, exist_ok=True)
    if (target / "ffmpeg.exe").exists() and (target / "ffprobe.exe").exists():
        return target
    print(f"Downloading FFmpeg from {url}")
    with tempfile.TemporaryDirectory() as temp:
        archive = Path(temp) / "ffmpeg.zip"
        urllib.request.urlretrieve(url, archive)
        print(f"   sha256 {hashlib.sha256(archive.read_bytes()).hexdigest()}")
        with zipfile.ZipFile(archive) as z:
            for name in z.namelist():
                base = name.rsplit("/", 1)[-1]
                if base in ("ffmpeg.exe", "ffprobe.exe", "LICENSE.txt"):
                    (target / base).write_bytes(z.read(name))
    return target


def build(ffmpeg_dir: Path) -> Path:
    for name in ("ffmpeg.exe", "ffprobe.exe"):
        if not (ffmpeg_dir / name).exists():
            sys.exit(f"{name} not found in {ffmpeg_dir}")
    for folder in ("build", "dist"):
        shutil.rmtree(ROOT / folder, ignore_errors=True)

    sep = os.pathsep
    args = [
        sys.executable, "-m", "PyInstaller", str(ROOT / "launcher.py"),
        "--name=AcoustixTuner", "--onedir", "--windowed", "--noconfirm", "--clean",
        f"--add-binary={ffmpeg_dir / 'ffmpeg.exe'}{sep}ffmpeg",
        f"--add-binary={ffmpeg_dir / 'ffprobe.exe'}{sep}ffmpeg",
        "--collect-all=customtkinter",
        "--hidden-import=PIL._tkinter_finder",
        "--hidden-import=acoustix_tuner.class_video_gui",
        "--hidden-import=acoustix_tuner.self_test",
        "--hidden-import=acoustix_tuner.cli",
        "--hidden-import=soundfile",
    ]
    if (ffmpeg_dir / "LICENSE.txt").exists():
        args.append(f"--add-data={ffmpeg_dir / 'LICENSE.txt'}{sep}ffmpeg")
    # Large libraries that are installed but never used.
    for module in ("matplotlib", "librosa", "numba", "llvmlite", "torch", "torchaudio",
                   "tensorflow", "sklearn", "IPython", "jupyter", "PyQt5", "PyQt6",
                   "PySide2", "PySide6", "pytest", "pandas"):
        args.append(f"--exclude-module={module}")
    print(" ".join(args))
    subprocess.run(args, check=True, cwd=ROOT)
    return ROOT / "dist" / "AcoustixTuner"


def make_installer(app: Path) -> None:
    compiler = shutil.which("iscc") or next(
        (str(p) for p in (Path(os.environ.get("ProgramFiles(x86)", "")) / "Inno Setup 6" / "ISCC.exe",
                          Path(os.environ.get("ProgramFiles", "")) / "Inno Setup 6" / "ISCC.exe")
         if p.exists()), None)
    if not compiler:
        print("Inno Setup 6 not found: skipping the installer. The program folder works on its own.")
        return
    subprocess.run([compiler, f"/DAppVersion={version()}", f"/DSourceDir={app}",
                    f"/DOutputDir={ROOT / 'dist'}", str(ROOT / "installer" / "AcoustixTuner.iss")],
                   check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ffmpeg-dir", type=Path, help="folder with ffmpeg.exe and ffprobe.exe")
    parser.add_argument("--ffmpeg-url", default=FFMPEG_URL)
    parser.add_argument("--no-installer", action="store_true")
    args = parser.parse_args()
    if os.name != "nt":
        print("Note: PyInstaller builds for the system it runs on; build on Windows for Windows.")

    ffmpeg_dir = args.ffmpeg_dir or fetch_ffmpeg(ROOT / "build_cache" / "ffmpeg", args.ffmpeg_url)
    app = build(ffmpeg_dir)
    print(f"\nProgram folder: {app}")
    print(f'Check it with:  "{app / "AcoustixTuner.exe"}" --self-test report.txt')
    if not args.no_installer:
        make_installer(app)


if __name__ == "__main__":
    main()
