"""
Build script for creating Acoustix Tuner executable.

Run: python build_exe.py

This creates a standalone .exe in the dist/ folder.
"""

import PyInstaller.__main__
import os
import sys
import shutil

# Increase recursion limit for PyInstaller
sys.setrecursionlimit(5000)

# Clean previous builds
for folder in ['build', 'dist']:
    if os.path.exists(folder):
        shutil.rmtree(folder)

# Remove old spec file
if os.path.exists('AcoustixTuner.spec'):
    os.remove('AcoustixTuner.spec')

# Build the executable using the launcher
PyInstaller.__main__.run([
    'launcher.py',
    '--name=AcoustixTuner',
    '--onefile',
    '--windowed',
    # Add package as data
    '--add-data=acoustix_tuner;acoustix_tuner',
    # Include required packages
    '--hidden-import=noisereduce',
    '--hidden-import=scipy',
    '--hidden-import=scipy.signal',
    '--hidden-import=scipy.ndimage',
    '--hidden-import=numpy',
    '--hidden-import=soundfile',
    '--hidden-import=customtkinter',
    '--hidden-import=PIL',
    '--hidden-import=PIL._tkinter_finder',
    '--hidden-import=acoustix_tuner',
    '--hidden-import=acoustix_tuner.processor',
    '--hidden-import=acoustix_tuner.gui',
    # Collect customtkinter data files
    '--collect-all=customtkinter',
    # Exclude heavy ML packages we don't need
    '--exclude-module=PyQt5',
    '--exclude-module=PyQt6',
    '--exclude-module=PySide2',
    '--exclude-module=PySide6',
    '--exclude-module=matplotlib',
    '--exclude-module=IPython',
    '--exclude-module=jupyter',
    '--exclude-module=nbformat',
    '--exclude-module=zmq',
    '--exclude-module=torch',
    '--exclude-module=torchvision',
    '--exclude-module=torchaudio',
    '--exclude-module=transformers',
    '--exclude-module=tensorflow',
    '--exclude-module=keras',
    '--exclude-module=cv2',
    '--exclude-module=sklearn',
    '--exclude-module=librosa',
    '--exclude-module=numba',
    '--exclude-module=llvmlite',
    '--exclude-module=boto3',
    '--exclude-module=botocore',
    '--exclude-module=pyarrow',
    '--exclude-module=timm',
    '--exclude-module=huggingface_hub',
    # Don't show console
    '--noconsole',
    # Clean build
    '--clean',
])

print("\n" + "="*50)
print("BUILD COMPLETE!")
print("="*50)
print(f"\nExecutable location: dist/AcoustixTuner.exe")
print("\nTo share with others:")
print("1. Copy dist/AcoustixTuner.exe to their computer")
print("2. They also need FFmpeg installed and in PATH")
print("   (Download from: https://ffmpeg.org/download.html)")
print("\nThat's it! Double-click to run.")
