"""
Acoustix Tuner - Launcher for PyInstaller
=========================================
Entry point of the Windows program. Accepts the same switches as
``python -m acoustix_tuner`` (``--enhancer``, ``--self-test``, ``--cli``).
"""

import multiprocessing
import os
import sys

# Add the package directory to path
if getattr(sys, 'frozen', False):
    # Running as compiled executable
    app_dir = os.path.dirname(sys.executable)
else:
    # Running as script
    app_dir = os.path.dirname(os.path.abspath(__file__))

sys.path.insert(0, app_dir)

from acoustix_tuner.__main__ import main  # noqa: E402

if __name__ == "__main__":
    multiprocessing.freeze_support()
    main()
