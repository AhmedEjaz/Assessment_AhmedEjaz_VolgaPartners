#!/usr/bin/env python3
import argparse
import json
import logging
import sys
from pathlib import Path

from transcription_pipeline import TranscriptionPipeline


def setup_logging(verbose: bool) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Transcribe an audio file to timestamped text using OpenAI Whisper.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py recording.mp3
  python main.py interview.wav --model medium --output transcript.json
  python main.py lecture.flac --language en --model small --verbose
        """,
    )
    parser.add_argument(
        "audio_file",
        type=str,
        help="Path to the audio file (WAV, MP3, M4A, FLAC, OGG, WebM, etc.)",
    )
    parser.add_argument(
        "--model",
        choices=["tiny", "base", "small", "medium", "large"],
        default="base",
        help="Whisper model size (default: base). Larger = more accurate, slower.",
    )
    parser.add_argument(
        "--language",
        default=None,
        help="ISO-639-1 language code (e.g. 'en', 'ur'). Omit for auto-detection.",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Write JSON result to this file instead of stdout.",
    )
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Enable debug logging.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    setup_logging(args.verbose)

    audio_path = Path(args.audio_file)
    if not audio_path.exists():
        print(f"Error: file not found: {audio_path}", file=sys.stderr)
        return 1

    print(f"Transcribing: {audio_path.name}  [model={args.model}]")

    try:
        pipeline = TranscriptionPipeline(
            model_size=args.model,
            language=args.language,
        )
        result = pipeline.run(str(audio_path))
    except (ValueError, RuntimeError, FileNotFoundError) as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1

    output_json = result.to_json()

    if args.output:
        Path(args.output).write_text(output_json, encoding="utf-8")
        print(f"Saved to: {args.output}")
    else:
        print(output_json)

    print(
        f"\n--- Summary ---\n"
        f"Language : {result.language}\n"
        f"Duration : {result.duration_seconds:.1f}s\n"
        f"Segments : {len(result.segments)}\n"
        f"Text     : {result.full_text[:120]}{'...' if len(result.full_text) > 120 else ''}",
        file=sys.stderr,
    )

    return 0


if __name__ == "__main__":
    sys.exit(main())
