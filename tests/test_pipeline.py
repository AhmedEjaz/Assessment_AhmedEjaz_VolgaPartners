"""
Unit tests for the transcription pipeline.
Mocks Whisper so tests run without a GPU or model download.
"""

import os
import tempfile
import pytest
from unittest.mock import patch, MagicMock

from transcription_pipeline.models import TranscriptionSegment, TranscriptionResult
from transcription_pipeline.pipeline import TranscriptionPipeline


MOCK_WHISPER_OUTPUT = {
    "text": " Hello world. This is a test.",
    "language": "en",
    "segments": [
        {"start": 0.0, "end": 2.0, "text": " Hello world."},
        {"start": 2.0, "end": 4.0, "text": " This is a test."},
    ],
}


def make_silent_wav(duration_ms: int = 3000) -> str:
    from pydub import AudioSegment
    audio = AudioSegment.silent(duration=duration_ms, frame_rate=16000)
    tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
    audio.export(tmp.name, format="wav")
    tmp.close()
    return tmp.name


@patch("transcription_pipeline.transcriber.whisper")
def test_transcribe_short_file(mock_whisper_module):
    mock_model = MagicMock()
    mock_model.transcribe.return_value = MOCK_WHISPER_OUTPUT
    mock_whisper_module.load_model.return_value = mock_model

    wav = make_silent_wav(3000)
    try:
        pipeline = TranscriptionPipeline(model_size="base")
        result = pipeline.run(wav)

        assert isinstance(result, TranscriptionResult)
        assert result.language == "en"
        assert len(result.segments) == 2
        assert result.segments[0].start == 0.0
        assert result.segments[1].text == "This is a test."
    finally:
        os.unlink(wav)


def test_segment_to_dict():
    seg = TranscriptionSegment(start=1.5, end=3.0, text="Hello")
    d = seg.to_dict()
    assert d == {"start": 1.5, "end": 3.0, "text": "Hello"}


def test_result_to_json():
    result = TranscriptionResult(
        full_text="Hello world",
        language="en",
        duration_seconds=4.0,
        segments=[
            TranscriptionSegment(start=0.0, end=2.0, text="Hello"),
            TranscriptionSegment(start=2.0, end=4.0, text="world"),
        ],
        model_used="base",
    )
    import json
    data = json.loads(result.to_json())
    assert data["full_text"] == "Hello world"
    assert len(data["segments"]) == 2
    assert data["segments"][0]["start"] == 0.0


def test_dedup_segments():
    segments = [
        TranscriptionSegment(start=0.0, end=5.0, text="first"),
        TranscriptionSegment(start=4.8, end=7.0, text="duplicate"),  # overlaps — should be removed
        TranscriptionSegment(start=5.5, end=9.0, text="second"),
    ]
    result = TranscriptionPipeline._dedup_segments(segments)
    assert len(result) == 2
    assert result[0].text == "first"
    assert result[1].text == "second"


def test_unsupported_format_raises():
    pipeline = TranscriptionPipeline()
    with pytest.raises((ValueError, FileNotFoundError)):
        pipeline.run("audio.xyz")
