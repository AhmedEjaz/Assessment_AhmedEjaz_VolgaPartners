import os
import logging
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Optional

from .audio_processor import normalize_audio, chunk_audio, get_audio_duration_seconds
from .transcriber import transcribe_file
from .models import TranscriptionResult, TranscriptionSegment

logger = logging.getLogger(__name__)

# Files under this duration are transcribed in one pass (no chunking)
SHORT_FILE_THRESHOLD_SECONDS = 30.0


class TranscriptionPipeline:

    def __init__(
        self,
        model_size: str = "base",
        language: Optional[str] = None,
        max_workers: int = 2,
    ):
        self.model_size = model_size
        self.language = language
        self.max_workers = max_workers

    def run(self, audio_path: str) -> TranscriptionResult:
        logger.info("Pipeline started: %s", audio_path)

        normalized_path = normalize_audio(audio_path)

        try:
            duration = get_audio_duration_seconds(normalized_path)
            logger.info("Audio duration: %.1fs", duration)

            if duration <= SHORT_FILE_THRESHOLD_SECONDS:
                result = self._transcribe_single(normalized_path, source=audio_path)
            else:
                result = self._transcribe_chunked(normalized_path, source=audio_path)

            result.source_file = os.path.basename(audio_path)
            logger.info("Pipeline complete: %d segments, language=%s", len(result.segments), result.language)
            return result

        finally:
            if os.path.exists(normalized_path):
                os.unlink(normalized_path)

    def _transcribe_single(self, audio_path: str, source: str) -> TranscriptionResult:
        return transcribe_file(
            audio_path,
            model_size=self.model_size,
            language=self.language,
            offset_seconds=0.0,
        )

    def _transcribe_chunked(self, audio_path: str, source: str) -> TranscriptionResult:
        chunks = list(chunk_audio(audio_path))
        logger.info("Processing %d chunks with %d workers", len(chunks), self.max_workers)

        chunk_results: dict = {}
        temp_files = [path for path, _ in chunks]

        try:
            with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
                future_to_index = {
                    executor.submit(
                        transcribe_file,
                        chunk_path,
                        self.model_size,
                        self.language,
                        offset,
                    ): idx
                    for idx, (chunk_path, offset) in enumerate(chunks)
                }

                for future in as_completed(future_to_index):
                    idx = future_to_index[future]
                    chunk_results[idx] = future.result()
                    logger.debug("Chunk %d done", idx)

        finally:
            for path in temp_files:
                if os.path.exists(path):
                    os.unlink(path)

        return self._merge_results(chunk_results, len(chunks))

    def _merge_results(self, chunk_results: dict, total_chunks: int) -> TranscriptionResult:
        all_segments: list[TranscriptionSegment] = []
        text_parts: list[str] = []
        detected_language = "unknown"

        for idx in range(total_chunks):
            result = chunk_results[idx]
            all_segments.extend(result.segments)
            text_parts.append(result.full_text)
            if idx == 0:
                detected_language = result.language

        deduplicated = self._dedup_segments(all_segments)

        return TranscriptionResult(
            full_text=" ".join(t for t in text_parts if t),
            language=detected_language,
            duration_seconds=deduplicated[-1].end if deduplicated else 0.0,
            segments=deduplicated,
            model_used=self.model_size,
        )

    @staticmethod
    def _dedup_segments(segments: list) -> list:
        if not segments:
            return segments

        segments_sorted = sorted(segments, key=lambda s: s.start)
        deduplicated = [segments_sorted[0]]

        for seg in segments_sorted[1:]:
            prev = deduplicated[-1]
            # Skip if this segment starts before or within 500ms of the last one ending
            if seg.start < prev.end - 0.5:
                continue
            deduplicated.append(seg)

        return deduplicated
