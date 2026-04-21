import os
import tempfile
import logging
from pathlib import Path

from fastapi import FastAPI, File, UploadFile, HTTPException, Query
from fastapi.responses import JSONResponse

from transcription_pipeline import TranscriptionPipeline

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger(__name__)

app = FastAPI(
    title="Transcription Pipeline API",
    description="Converts audio files to timestamped text transcriptions using OpenAI Whisper.",
    version="1.0.0",
)

SUPPORTED_CONTENT_TYPES = {
    "audio/wav", "audio/x-wav",
    "audio/mpeg", "audio/mp3",
    "audio/mp4", "audio/x-m4a",
    "audio/flac",
    "audio/ogg",
    "audio/webm",
}

EXTENSION_MAP = {
    "audio/wav": ".wav", "audio/x-wav": ".wav",
    "audio/mpeg": ".mp3", "audio/mp3": ".mp3",
    "audio/mp4": ".m4a", "audio/x-m4a": ".m4a",
    "audio/flac": ".flac",
    "audio/ogg": ".ogg",
    "audio/webm": ".webm",
}


@app.get("/health")
def health_check():
    return {"status": "ok"}


@app.post("/transcribe")
async def transcribe_audio(
    file: UploadFile = File(..., description="Audio file to transcribe"),
    model: str = Query(default="base", description="Whisper model size: tiny, base, small, medium, large"),
    language: str = Query(default=None, description="ISO-639-1 language code (e.g. 'en'). Leave empty for auto-detect."),
):
    content_type = file.content_type or ""
    if content_type not in SUPPORTED_CONTENT_TYPES:
        # Fall back to file extension if content-type is missing/wrong
        suffix = Path(file.filename or "").suffix.lower()
        if suffix not in {".wav", ".mp3", ".m4a", ".flac", ".ogg", ".webm", ".opus", ".aac"}:
            raise HTTPException(
                status_code=415,
                detail=f"Unsupported media type: '{content_type}'. Upload a WAV, MP3, M4A, FLAC, OGG, or WebM file."
            )
        ext = suffix
    else:
        ext = EXTENSION_MAP.get(content_type, Path(file.filename or "audio").suffix or ".wav")

    tmp_path = None
    try:
        contents = await file.read()
        if len(contents) == 0:
            raise HTTPException(status_code=400, detail="Uploaded file is empty.")

        with tempfile.NamedTemporaryFile(suffix=ext, delete=False, prefix="upload_") as tmp:
            tmp.write(contents)
            tmp_path = tmp.name

        logger.info("Received upload: %s (%d bytes)", file.filename, len(contents))

        pipeline = TranscriptionPipeline(model_size=model, language=language or None)
        result = pipeline.run(tmp_path)

        return JSONResponse(content=result.to_dict())

    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except RuntimeError as e:
        raise HTTPException(status_code=422, detail=str(e))
    finally:
        if tmp_path and os.path.exists(tmp_path):
            os.unlink(tmp_path)
