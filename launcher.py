"""
Acoustix Tuner - Launcher for PyInstaller
=========================================
This script is used as the entry point for the executable.
"""

import sys
import os

# Add the package directory to path
if getattr(sys, 'frozen', False):
    # Running as compiled executable
    app_dir = os.path.dirname(sys.executable)
else:
    # Running as script
    app_dir = os.path.dirname(os.path.abspath(__file__))

sys.path.insert(0, app_dir)

# Now import and run the GUI
from acoustix_tuner.gui import main

if __name__ == "__main__":
    main()
