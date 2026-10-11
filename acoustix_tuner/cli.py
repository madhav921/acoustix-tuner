"""
Acoustix Tuner - Command Line Interface
=======================================
Optimized CLI with detailed progress tracking.

Usage:
    acoustix-tune input.mp4
    acoustix-tune input.mp4 --preset aggressive
    acoustix-tune input.mp4 -o output.mp4 --tag processed
"""

import argparse
import sys
import os
import time

from .processor import (
    AudioProcessor,
    EnhancementSettings,
    ProgressInfo,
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
            raise ValueError()
    except ValueError:
        raise ValueError(f"Invalid time format '{time_str}'. Use: 90 or 1:30 or 1:30:00")


def format_time(seconds: float) -> str:
    """Format seconds for display."""
    if seconds < 0:
        return "calculating..."
    elif seconds < 60:
        return f"{seconds:.0f}s"
    else:
        mins = int(seconds // 60)
        secs = int(seconds % 60)
        return f"{mins}m {secs}s"


def print_banner():
    print()
    print("╔════════════════════════════════════════════════════════════╗")
    print("║  🎧 ACOUSTIX TUNER - Studio Quality Audio Enhancement      ║")
    print(f"║  Version {__version__:<48} ║")
    print("╚════════════════════════════════════════════════════════════╝")
    print()


def print_settings(settings: EnhancementSettings):
    print("📋 Settings:")
    print(f"   • Noise reduction: {settings.noise_reduction_strength:.0%}")
    print(f"   • Voice clarity: +{settings.voice_boost_db:.1f} dB")
    print(f"   • Volume boost: +{settings.volume_gain_db:.1f} dB")
    print(f"   • Echo removal: {'✓' if settings.echo_reduction_enabled else '✗'}")
    print(f"   • Smoothing: {'✓' if settings.smoothing_enabled else '✗'}")
    print(f"   • Target loudness: {settings.target_loudness_db:.0f} dB")
    print()


class ProgressDisplay:
    """Terminal progress display with stages."""
    
    STAGES = [
        "extract", "noise", "echo", "eq", "deharsh", 
        "deess", "compress", "smooth", "normalize", "merge"
    ]
    
    STAGE_NAMES = {
        "extract": "Extract audio",
        "load": "Load audio",
        "noise": "Reduce noise",
        "echo": "Remove echo",
        "eq": "Voice EQ",
        "deharsh": "Smooth harshness",
        "deess": "De-essing",
        "compress": "Compression",
        "smooth": "Final polish",
        "normalize": "Normalize",
        "save": "Save audio",
        "merge": "Create video"
    }
    
    def __init__(self):
        self.completed = set()
        self.last_print_time = 0
    
    def update(self, info: ProgressInfo):
        # Rate limit prints
        now = time.time()
        if now - self.last_print_time < 0.1 and info.overall_progress < 0.99:
            return
        self.last_print_time = now
        
        # Build progress bar
        bar_width = 30
        filled = int(bar_width * info.overall_progress)
        bar = "█" * filled + "░" * (bar_width - filled)
        
        # Time estimate
        if info.estimated_remaining > 0:
            time_str = f"ETA: {format_time(info.estimated_remaining)}"
        else:
            time_str = f"Elapsed: {format_time(info.elapsed_time)}"
        
        # Current stage
        stage_name = self.STAGE_NAMES.get(info.current_stage, info.stage_description)
        
        # Print
        print(f"\r   [{bar}] {info.overall_progress*100:5.1f}% │ {stage_name:<20} │ {time_str:<15}", end='', flush=True)
    
    def complete(self):
        print()
        print()
        print("   ✓ Extract audio")
        print("   ✓ Reduce background noise")
        print("   ✓ Remove echo/reverb")
        print("   ✓ Enhance voice clarity")
        print("   ✓ Smooth harsh frequencies")
        print("   ✓ Balance dynamics")
        print("   ✓ Normalize volume")
        print("   ✓ Create final video")
        print()


def main():
    parser = argparse.ArgumentParser(
        prog="acoustix-tune",
        description="Studio-quality audio enhancement for video files.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    %(prog)s lecture.mp4                              # Auto-named output
    %(prog)s lecture.mp4 --tag processed              # Custom tag
    %(prog)s lecture.mp4 -o output.mp4                # Specific output
    %(prog)s lecture.mp4 --preset aggressive          # Max clarity
    %(prog)s lecture.mp4 --trim 1:30 45:00            # Process portion

Presets:
    gentle     - Minimal processing, very smooth
    standard   - Studio quality (default)
    aggressive - Maximum clarity for noisy recordings
        """
    )
    
    parser.add_argument("input", help="Input video file")
    parser.add_argument("-o", "--output", help="Output file path (auto-generated if not specified)")
    parser.add_argument("--tag", default="enhanced", help="Tag for auto-naming (default: enhanced)")
    
    parser.add_argument("-v", "--version", action="version", version=f"%(prog)s {__version__}")
    
    parser.add_argument("-p", "--preset", choices=["gentle", "standard", "aggressive"],
                        default="standard", help="Enhancement preset")
    
    parser.add_argument("--noise", type=float, metavar="0-1", help="Noise reduction (default: 0.65)")
    parser.add_argument("--boost", type=float, metavar="dB", help="Voice clarity boost (default: 2.5)")
    parser.add_argument("--volume", type=float, metavar="dB", help="Volume boost (default: 4.0)")
    parser.add_argument("--loudness", type=float, metavar="dB", help="Target loudness (default: -14)")
    
    parser.add_argument("--no-echo", action="store_true", help="Disable echo removal")
    parser.add_argument("--no-smooth", action="store_true", help="Disable smoothing")
    parser.add_argument("--no-deess", action="store_true", help="Disable de-essing")
    parser.add_argument("--no-compress", action="store_true", help="Disable compression")
    
    parser.add_argument("--trim", nargs=2, metavar=("START", "END"), help="Trim to time range")
    
    parser.add_argument("-q", "--quiet", action="store_true", help="Minimal output")
    parser.add_argument("-y", "--yes", action="store_true", help="Overwrite without asking")
    
    args = parser.parse_args()
    
    if not args.quiet:
        print_banner()
    
    # Validate input
    if not os.path.exists(args.input):
        print(f"❌ Error: File not found: {args.input}")
        sys.exit(1)
    
    if not check_ffmpeg():
        print("❌ Error: FFmpeg not found!")
        print("   Install: winget install FFmpeg (Windows)")
        print("            brew install ffmpeg (macOS)")
        sys.exit(1)
    
    # Build settings
    if args.preset == "gentle":
        settings = EnhancementSettings.preset_gentle()
    elif args.preset == "aggressive":
        settings = EnhancementSettings.preset_aggressive()
    else:
        settings = EnhancementSettings.preset_standard()
    
    # Override settings
    if args.noise is not None:
        settings.noise_reduction_strength = max(0.0, min(1.0, args.noise))
    if args.boost is not None:
        settings.voice_boost_db = args.boost
    if args.volume is not None:
        settings.volume_gain_db = args.volume
    if args.loudness is not None:
        settings.target_loudness_db = args.loudness
    if args.no_echo:
        settings.echo_reduction_enabled = False
    if args.no_smooth:
        settings.smoothing_enabled = False
        settings.deharshing_enabled = False
    if args.no_deess:
        settings.deess_enabled = False
    if args.no_compress:
        settings.compression_enabled = False
    
    # Parse trim
    start_time = None
    end_time = None
    if args.trim:
        try:
            start_time = parse_time(args.trim[0])
            end_time = parse_time(args.trim[1])
            if start_time >= end_time:
                print("❌ Error: Start time must be before end time")
                sys.exit(1)
        except ValueError as e:
            print(f"❌ Error: {e}")
            sys.exit(1)
    
    # Generate or validate output path
    if args.output:
        output_path = args.output
        if os.path.exists(output_path) and not args.yes:
            response = input(f"⚠️  Overwrite {output_path}? [y/N]: ")
            if response.lower() != 'y':
                print("Cancelled.")
                sys.exit(0)
    else:
        output_path = None  # Will be auto-generated
    
    if not args.quiet:
        print(f"📂 Input:  {args.input}")
        if output_path:
            print(f"📂 Output: {output_path}")
        else:
            preview = AudioProcessor.generate_output_filename(args.input, tag=args.tag)
            print(f"📂 Output: {os.path.basename(preview)} (auto-named)")
        
        if start_time is not None:
            print(f"✂️  Trim:   {format_time(start_time)} → {format_time(end_time)}")
        
        print()
        print_settings(settings)
    
    # Process
    processor = AudioProcessor(settings)
    progress = ProgressDisplay()
    
    try:
        if not args.quiet:
            print("🎵 Processing...")
            print()
        
        def callback(info: ProgressInfo):
            if not args.quiet:
                progress.update(info)
        
        result_path = processor.process_video(
            args.input,
            output_path=output_path,
            progress_callback=callback,
            start_time=start_time,
            end_time=end_time,
            tag=args.tag
        )
        
        if not args.quiet:
            progress.complete()
            print("═" * 60)
            print(f"✅ SUCCESS!")
            print(f"   {result_path}")
            print("═" * 60)
            print()
        
        sys.exit(0)
        
    except FFmpegNotFound as e:
        print(f"\n❌ FFmpeg Error: {e}")
        sys.exit(1)
    except ProcessingError as e:
        print(f"\n❌ Processing Error: {e}")
        sys.exit(1)
    except KeyboardInterrupt:
        print("\n\n⚠️  Cancelled")
        sys.exit(130)
    except Exception as e:
        print(f"\n❌ Error: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
