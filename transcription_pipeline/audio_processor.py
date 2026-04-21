import os
import tempfile
import logging
from pathlib import Path
from typing import Generator, Tuple

from pydub import AudioSegment
from pydub.exceptions import CouldntDecodeError

logger = logging.getLogger(__name__)

SUPPORTED_EXTENSIONS = {".wav", ".mp3", ".m4a", ".flac", ".ogg", ".webm", ".opus", ".aac"}
TARGET_SAMPLE_RATE = 16000
TARGET_CHANNELS = 1

CHUNK_DURATION_MS = 30_000
OVERLAP_MS = 2_000


def validate_audio_file(file_path: str) -> Path:
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Audio file not found: {file_path}")
    if not path.is_file():
        raise ValueError(f"Path is not a file: {file_path}")
    if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Unsupported format '{path.suffix}'. "
            f"Supported: {', '.join(sorted(SUPPORTED_EXTENSIONS))}"
        )
    return path


def normalize_audio(file_path: str) -> str:
    path = validate_audio_file(file_path)
    ext = path.suffix.lower().lstrip(".")

    logger.info("Normalizing audio: %s (format=%s)", path.name, ext)

    try:
        audio = AudioSegment.from_file(str(path), format=ext)
    except CouldntDecodeError as e:
        raise RuntimeError(
            f"Failed to decode '{path.name}'. "
            f"Ensure FFmpeg is installed and the file is not corrupted."
        ) from e

    audio = audio.set_channels(TARGET_CHANNELS).set_frame_rate(TARGET_SAMPLE_RATE)

    tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False, prefix="transcription_")
    audio.export(tmp.name, format="wav")
    tmp.close()

    duration_sec = len(audio) / 1000.0
    logger.info("Normalized to %s | duration=%.1fs | channels=%d | rate=%dHz",
                tmp.name, duration_sec, TARGET_CHANNELS, TARGET_SAMPLE_RATE)

    return tmp.name


def get_audio_duration_seconds(file_path: str) -> float:
    audio = AudioSegment.from_file(file_path)
    return len(audio) / 1000.0


def chunk_audio(file_path: str) -> Generator[Tuple[str, float], None, None]:
    audio = AudioSegment.from_file(file_path)
    total_ms = len(audio)

    if total_ms <= CHUNK_DURATION_MS:
        tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False, prefix="chunk_")
        audio.export(tmp.name, format="wav")
        tmp.close()
        yield tmp.name, 0.0
        return

    logger.info("Chunking audio: total=%.1fs, chunk=%.1fs, overlap=%.1fs",
                total_ms / 1000, CHUNK_DURATION_MS / 1000, OVERLAP_MS / 1000)

    start_ms = 0
    chunk_index = 0

    while start_ms < total_ms:
        end_ms = min(start_ms + CHUNK_DURATION_MS, total_ms)
        chunk = audio[start_ms:end_ms]

        tmp = tempfile.NamedTemporaryFile(
            suffix=".wav", delete=False, prefix=f"chunk_{chunk_index:04d}_"
        )
        chunk.export(tmp.name, format="wav")
        tmp.close()

        offset_seconds = start_ms / 1000.0
        logger.debug("Chunk %d: %.1fs–%.1fs -> %s", chunk_index, offset_seconds,
                     end_ms / 1000, tmp.name)

        yield tmp.name, offset_seconds

        start_ms += CHUNK_DURATION_MS - OVERLAP_MS
        chunk_index += 1
