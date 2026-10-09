#!/usr/bin/env python
"""
Build Script - Create Standalone Executable
============================================
Creates a standalone Windows executable using PyInstaller.

Usage:
    python scripts/build_exe.py

Output:
    dist/AcoustixTuner/AcoustixTuner.exe
"""

import subprocess
import sys
import os
import shutil
from pathlib import Path


def check_pyinstaller():
    """Check if PyInstaller is installed."""
    try:
        import PyInstaller
        return True
    except ImportError:
        return False


def install_pyinstaller():
    """Install PyInstaller."""
    print("📦 Installing PyInstaller...")
    subprocess.check_call([sys.executable, "-m", "pip", "install", "pyinstaller"])


def clean_build():
    """Clean previous build artifacts."""
    print("🧹 Cleaning previous builds...")
    
    for dir_name in ['build', 'dist']:
        if os.path.exists(dir_name):
            shutil.rmtree(dir_name)
            print(f"   Removed {dir_name}/")


def get_project_root():
    """Get project root directory."""
    return Path(__file__).parent.parent


def build_exe():
    """Build the executable."""
    print()
    print("=" * 60)
    print("🔨 Building Acoustix Tuner")
    print("=" * 60)
    print()
    
    root = get_project_root()
    os.chdir(root)
    
    cmd = [
        sys.executable, "-m", "PyInstaller",
        "--name=AcoustixTuner",
        "--onedir",
        "--windowed",
        "--noconfirm",
        "--hidden-import=customtkinter",
        "--hidden-import=PIL",
        "--hidden-import=PIL._tkinter_finder",
        "--hidden-import=numpy",
        "--hidden-import=scipy",
        "--hidden-import=scipy.signal",
        "--hidden-import=scipy.ndimage",
        "--hidden-import=librosa",
        "--hidden-import=soundfile",
        "--hidden-import=noisereduce",
        "--collect-all=customtkinter",
        "--add-data=acoustix_tuner;acoustix_tuner",
        "acoustix_tuner/__main__.py"
    ]
    
    result = subprocess.run(cmd)
    
    if result.returncode != 0:
        print("❌ Build failed!")
        return False
    
    return True


def build_cli_exe():
    """Build CLI executable."""
    print()
    print("=" * 60)
    print("🔨 Building CLI Tool")
    print("=" * 60)
    print()
    
    cmd = [
        sys.executable, "-m", "PyInstaller",
        "--name=acoustix-tune",
        "--onefile",
        "--console",
        "--noconfirm",
        "--hidden-import=numpy",
        "--hidden-import=scipy",
        "--hidden-import=scipy.signal",
        "--hidden-import=scipy.ndimage",
        "--hidden-import=soundfile",
        "--hidden-import=noisereduce",
        "--add-data=acoustix_tuner;acoustix_tuner",
        "acoustix_tuner/cli.py"
    ]
    
    result = subprocess.run(cmd)
    return result.returncode == 0


def post_build():
    """Post-build tasks."""
    print()
    print("=" * 60)
    print("✅ BUILD COMPLETE!")
    print("=" * 60)
    
    dist_dir = Path("dist/AcoustixTuner")
    
    if dist_dir.exists():
        # Copy CLI to main folder
        cli_exe = Path("dist/acoustix-tune.exe")
        if cli_exe.exists():
            shutil.copy(cli_exe, dist_dir / "acoustix-tune.exe")
        
        print()
        print(f"📁 Output: {dist_dir.absolute()}")
        print()
        print("Files:")
        for f in sorted(dist_dir.iterdir()):
            if f.is_file() and f.suffix == '.exe':
                size = f.stat().st_size / (1024 * 1024)
                print(f"   • {f.name} ({size:.1f} MB)")


def main():
    print()
    print("╔════════════════════════════════════════════════════════════╗")
    print("║           ACOUSTIX TUNER - BUILD SCRIPT                    ║")
    print("╚════════════════════════════════════════════════════════════╝")
    print()
    
    if not check_pyinstaller():
        install_pyinstaller()
    
    clean_build()
    
    if build_exe():
        build_cli_exe()
        post_build()
    else:
        print("❌ Build failed!")
        sys.exit(1)


if __name__ == "__main__":
    main()
