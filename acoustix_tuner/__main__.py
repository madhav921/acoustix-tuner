"""
Acoustix Tuner - Package Entry Point
====================================

Allows running the package directly:
    python -m acoustix_tuner        # Launch GUI
    python -m acoustix_tuner --cli  # Show CLI help
    python -m acoustix_tuner --enhancer  # Audio enhancement tool
    python -m acoustix_tuner --self-test # End-to-end check (used by the Windows build)
"""

import sys


def main():
    """Main entry point when running as module."""
    # Check if CLI mode requested
    if len(sys.argv) > 1 and sys.argv[1] == '--self-test':
        from .self_test import main as self_test_main
        sys.exit(self_test_main())
    elif len(sys.argv) > 1 and sys.argv[1] == '--cli':
        sys.argv.pop(1)  # Remove --cli flag
        from .cli import main as cli_main
        cli_main()
    else:
        # Default to GUI
        from .gui import main as gui_main
        gui_main()


if __name__ == "__main__":
    main()
