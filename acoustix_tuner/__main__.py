"""
Acoustix Tuner - Package Entry Point
====================================

Allows running the package directly:
    python -m acoustix_tuner        # Launch GUI
    python -m acoustix_tuner --cli  # Show CLI help
"""

import sys


def main():
    """Main entry point when running as module."""
    # Check if CLI mode requested
    if len(sys.argv) > 1 and sys.argv[1] == '--cli':
        sys.argv.pop(1)  # Remove --cli flag
        from .cli import main as cli_main
        cli_main()
    else:
        # Default to GUI
        from .gui import main as gui_main
        gui_main()


if __name__ == "__main__":
    main()
