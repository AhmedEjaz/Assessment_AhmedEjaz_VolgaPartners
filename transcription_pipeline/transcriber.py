import os
import logging
from typing import Optional

import whisper

from .models import TranscriptionSegment, TranscriptionResult

logger = logging.getLogger(__name__)

VALID_MODEL_SIZES = {"tiny", "base", "small", "medium", "large"}

# Module-level cache so the model is only loaded once per process
_model_cache: dict = {}


def load_model(model_size: str = "base") -> whisper.Whisper:
    if model_size not in VALID_MODEL_SIZES:
        raise ValueError(f"Invalid model size '{model_size}'. Choose from: {VALID_MODEL_SIZES}")

    if model_size not in _model_cache:
        logger.info("Loading Whisper model: %s", model_size)
        _model_cache[model_size] = whisper.load_model(model_size)
        logger.info("Whisper model '%s' loaded and cached", model_size)

    return _model_cache[model_size]


def transcribe_file(
    audio_path: str,
    model_size: str = "base",
    language: Optional[str] = None,
    offset_seconds: float = 0.0,
) -> TranscriptionResult:
    model = load_model(model_size)

    decode_options = {}
    if language:
        decode_options["language"] = language

    logger.info("Transcribing: %s (offset=%.1fs)", os.path.basename(audio_path), offset_seconds)

    raw = model.transcribe(audio_path, **decode_options)

    segments = []
    for seg in raw.get("segments", []):
        segments.append(
            TranscriptionSegment(
                start=round(seg["start"] + offset_seconds, 3),
                end=round(seg["end"] + offset_seconds, 3),
                text=seg["text"].strip(),
            )
        )

    duration = segments[-1].end if segments else 0.0

    return TranscriptionResult(
        full_text=raw["text"].strip(),
        language=raw.get("language", language or "unknown"),
        duration_seconds=duration,
        segments=segments,
        source_file=audio_path,
        model_used=model_size,
    )
