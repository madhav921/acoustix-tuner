"""
Acoustix Tuner - Class Video Maker (command line)
=================================================
Same job as the Class Video Maker window, for scripts and testing.

Usage:
    acoustix-class-video Class.mp4 Microphone.wav
    acoustix-class-video Class.mp4 Microphone.wav --no-enhance --use-camera-sound
"""

from __future__ import annotations

import argparse
import json
import logging
import signal
import sys
import time

from . import __version__
from .class_video import ClassVideoMaker, ClassVideoOptions
from .errors import ProcessingCancelled, Remedy, UserError


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        prog="acoustix-class-video",
        description="Combine a class video with a separate microphone recording.")
    parser.add_argument("video", help="the class video")
    parser.add_argument("microphone", help="the microphone recording")
    parser.add_argument("-o", "--output-dir", help="folder for the result (default: next to the video)")
    parser.add_argument("--no-enhance", action="store_true", help="keep the microphone sound as it is")
    parser.add_argument("--use-camera-sound", action="store_true",
                        help="use the camera's sound where the microphone has none")
    parser.add_argument("--convert", action="store_true",
                        help="allow re-encoding a picture that MP4 cannot hold")
    parser.add_argument("--json", action="store_true", help="print the result as JSON")
    parser.add_argument("-v", "--verbose", action="store_true", help="show the technical log")
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING,
                        format="%(asctime)s %(name)s: %(message)s")
    maker = ClassVideoMaker(ClassVideoOptions(
        enhance=not args.no_enhance, fill_from_camera=args.use_camera_sound,
        convert_video=args.convert, output_dir=args.output_dir))
    signal.signal(signal.SIGINT, lambda *_: maker.cancel())

    started = time.time()

    def progress(percent: float, stage: str) -> None:
        if not args.json:
            print(f"\r{percent:5.1f}%  {stage:<34} {time.time() - started:7.0f}s", end="",
                  flush=True)

    try:
        result = maker.create(args.video, args.microphone, progress)
    except ProcessingCancelled:
        print("\nCancelled.")
        return 130
    except UserError as error:
        print(f"\n{error.message}", file=sys.stderr)
        if error.remedy is Remedy.FILL_FROM_CAMERA:
            print("Run again with --use-camera-sound to continue.", file=sys.stderr)
        elif error.remedy is Remedy.CONVERT_VIDEO:
            print("Run again with --convert to continue.", file=sys.stderr)
        return 2

    if args.json:
        sync = result.sync
        print(json.dumps({
            "output": result.output_path,
            "offset_s": sync.offset, "drift_ppm": sync.drift_ppm,
            "drift_corrected": sync.drift_detected, "confidence": sync.confidence.value,
            "matches": len(sync.matches), "residual_ms": sync.residual_rms_s * 1000,
            "verified_worst_sync_error_ms": result.verification.worst_sync_error_s * 1000,
            "enhancement": result.enhancement, "notes": result.notes,
            "stage_seconds": result.stage_seconds, "total_seconds": time.time() - started,
        }, indent=2))
    else:
        print(f"\nYour class video is ready: {result.output_path}")
        for note in result.notes:
            print(f"  {note}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
