"""
Build the Windows program (kept for compatibility).

Run: python build_exe.py   - same as: python scripts/build_exe.py
"""

import runpy
from pathlib import Path

if __name__ == "__main__":
    runpy.run_path(str(Path(__file__).parent / "scripts" / "build_exe.py"), run_name="__main__")
