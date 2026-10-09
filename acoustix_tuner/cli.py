"""
Acoustix Tuner - Command Line Interface
=======================================
Programmatic interface for batch processing and automation.

Usage:
    acoustix-tune input.mp4 output.mp4
    acoustix-tune input.mp4 output.mp4 --preset aggressive
    acoustix-tune input.mp4 output.mp4 --noise 0.8 --boost 5 --loudness -14
    acoustix-tune input.mp4 output.mp4 --trim 0:30 2:45
"""

import argparse
import sys
import os

from .processor import (
    AudioProcessor,
    EnhancementSettings,
    check_ffmpeg,
    ProcessingError,
    FFmpegNotFound
)
from . import __version__


def parse_time(time_str: str) -> float:
    """Parse time string to seconds."""
    parts = time_str.split(':')
    
    try:
        if len(parts) == 1:
            return float(parts[0])
        elif len(parts) == 2:
            return int(parts[0]) * 60 + float(parts[1])
        elif len(parts) == 3:
            return int(parts[0]) * 3600 + int(parts[1]) * 60 + float(parts[2])
        else:
            raise ValueError(f"Invalid time format: {time_str}")
    except ValueError:
        raise ValueError(f"Invalid time format '{time_str}'. Use seconds (90) or MM:SS (1:30) or HH:MM:SS")


def format_time(seconds: float) -> str:
    """Format seconds as MM:SS or HH:MM:SS."""
    if seconds >= 3600:
        hours = int(seconds // 3600)
        minutes = int((seconds % 3600) // 60)
        secs = int(seconds % 60)
        return f"{hours}:{minutes:02d}:{secs:02d}"
    else:
        minutes = int(seconds // 60)
        secs = int(seconds % 60)
        return f"{minutes}:{secs:02d}"


def print_banner():
    """Print application banner."""
    print()
    print("=" * 60)
    print("  🎧 ACOUSTIX TUNER")
    print("  Professional audio enhancement for recordings")
    print(f"  Version {__version__}")
    print("=" * 60)
    print()


def print_settings(settings: EnhancementSettings):
    """Print current settings."""
    print("📋 Enhancement Settings:")
    print(f"   • Noise reduction: {settings.noise_reduction_strength:.0%}")
    print(f"   • Voice boost: {settings.voice_boost_db:+.1f} dB")
    print(f"   • Volume boost: {settings.volume_gain_db:+.1f} dB")
    print(f"   • Compression: {settings.compression_ratio}:1" + 
          (" (disabled)" if not settings.compression_enabled else ""))
    print(f"   • Target loudness: {settings.target_loudness_db:.1f} dB")
    print(f"   • De-essing: {'enabled' if settings.deess_enabled else 'disabled'}")
    print()


def progress_callback(stage: str, progress: float):
    """Display progress in terminal."""
    bar_width = 40
    filled = int(bar_width * progress)
    bar = "█" * filled + "░" * (bar_width - filled)
    
    print(f"\r   [{bar}] {progress*100:5.1f}% - {stage:<30}", end='', flush=True)
    
    if progress >= 1.0:
        print()


def main():
    parser = argparse.ArgumentParser(
        prog="acoustix-tune",
        description="Enhance audio in video files: reduce noise, boost voice clarity, normalize volume.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    %(prog)s lecture.mp4 lecture_enhanced.mp4
    %(prog)s lecture.mp4 output.mp4 --preset aggressive
    %(prog)s lecture.mp4 output.mp4 --noise 0.9 --boost 5 --volume 9
    %(prog)s lecture.mp4 output.mp4 --trim 1:30 45:00

Presets:
    gentle     - Minimal processing, preserves original character
    standard   - Balanced enhancement (default)
    aggressive - Maximum clarity and volume, best for noisy recordings

Time formats:
    90       - 90 seconds
    1:30     - 1 minute 30 seconds
    1:30:00  - 1 hour 30 minutes
        """
    )
    
    parser.add_argument("input", help="Input video file (MP4, MKV, AVI, etc.)")
    parser.add_argument("output", help="Output video file")
    
    parser.add_argument(
        "-v", "--version",
        action="version",
        version=f"%(prog)s {__version__}"
    )
    
    parser.add_argument(
        "-p", "--preset",
        choices=["gentle", "standard", "aggressive"],
        default="standard",
        help="Enhancement preset (default: standard)"
    )
    
    parser.add_argument("--noise", type=float, metavar="0.0-1.0", help="Noise reduction strength (default: 0.75)")
    parser.add_argument("--boost", type=float, metavar="dB", help="Voice clarity boost in dB (default: 4.0)")
    parser.add_argument("--volume", type=float, metavar="dB", help="Volume gain boost in dB (default: 6.0)")
    parser.add_argument("--compression", type=float, metavar="RATIO", help="Compression ratio (default: 4.0)")
    parser.add_argument("--loudness", type=float, metavar="dB", help="Target loudness in dB (default: -12.0)")
    parser.add_argument("--no-deess", action="store_true", help="Disable de-essing")
    parser.add_argument("--no-compression", action="store_true", help="Disable dynamic compression")
    
    parser.add_argument("--trim", nargs=2, metavar=("START", "END"), help="Trim video to time range")
    
    parser.add_argument("-q", "--quiet", action="store_true", help="Minimal output")
    parser.add_argument("-y", "--yes", action="store_true", help="Overwrite output file without asking")
    
    args = parser.parse_args()
    
    if not args.quiet:
        print_banner()
    
    if not os.path.exists(args.input):
        print(f"❌ Error: Input file not found: {args.input}")
        sys.exit(1)
    
    if not check_ffmpeg():
        print("❌ Error: FFmpeg not found!")
        print()
        print("   FFmpeg is required for video processing.")
        print("   Please install FFmpeg and add it to your PATH:")
        print("   https://ffmpeg.org/download.html")
        sys.exit(1)
    
    if os.path.exists(args.output) and not args.yes:
        response = input(f"⚠️  Output file exists: {args.output}\n   Overwrite? [y/N]: ")
        if response.lower() != 'y':
            print("Cancelled.")
            sys.exit(0)
    
    # Build settings
    if args.preset == "gentle":
        settings = EnhancementSettings.preset_gentle()
    elif args.preset == "aggressive":
        settings = EnhancementSettings.preset_aggressive()
    else:
        settings = EnhancementSettings.preset_standard()
    
    if args.noise is not None:
        settings.noise_reduction_strength = max(0.0, min(1.0, args.noise))
    if args.boost is not None:
        settings.voice_boost_db = args.boost
    if args.volume is not None:
        settings.volume_gain_db = args.volume
    if args.compression is not None:
        settings.compression_ratio = args.compression
    if args.loudness is not None:
        settings.target_loudness_db = args.loudness
    if args.no_deess:
        settings.deess_enabled = False
    if args.no_compression:
        settings.compression_enabled = False
    
    # Parse trim times
    start_time = None
    end_time = None
    
    if args.trim:
        try:
            start_time = parse_time(args.trim[0])
            end_time = parse_time(args.trim[1])
            
            if start_time >= end_time:
                print(f"❌ Error: Start time must be before end time")
                sys.exit(1)
        except ValueError as e:
            print(f"❌ Error: {e}")
            sys.exit(1)
    
    if not args.quiet:
        print(f"📂 Input:  {args.input}")
        print(f"📂 Output: {args.output}")
        
        if start_time is not None:
            print(f"✂️  Trim:   {format_time(start_time)} → {format_time(end_time)}")
        
        print()
        print_settings(settings)
    
    processor = AudioProcessor(settings)
    
    try:
        if not args.quiet:
            print("🔄 Processing...")
            print()
        
        callback = None if args.quiet else progress_callback
        
        processor.process_video(
            args.input,
            args.output,
            progress_callback=callback,
            start_time=start_time,
            end_time=end_time
        )
        
        if not args.quiet:
            print()
            print("=" * 60)
            print(f"✅ SUCCESS! Enhanced video saved to:")
            print(f"   {args.output}")
            print("=" * 60)
            print()
        
        sys.exit(0)
        
    except FFmpegNotFound as e:
        print(f"\n❌ FFmpeg Error: {e}")
        sys.exit(1)
    except ProcessingError as e:
        print(f"\n❌ Processing Error: {e}")
        sys.exit(1)
    except KeyboardInterrupt:
        print("\n\n⚠️  Processing cancelled by user")
        sys.exit(130)
    except Exception as e:
        print(f"\n❌ Unexpected Error: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
