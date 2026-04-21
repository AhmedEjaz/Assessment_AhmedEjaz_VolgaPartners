from dataclasses import dataclass, field, asdict
from typing import List, Optional
import json


@dataclass
class TranscriptionSegment:
    start: float
    end: float
    text: str

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class TranscriptionResult:
    full_text: str
    language: str
    duration_seconds: float
    segments: List[TranscriptionSegment] = field(default_factory=list)
    source_file: Optional[str] = None
    model_used: Optional[str] = None

    def to_dict(self) -> dict:
        return {
            "full_text": self.full_text,
            "language": self.language,
            "duration_seconds": round(self.duration_seconds, 3),
            "source_file": self.source_file,
            "model_used": self.model_used,
            "segments": [s.to_dict() for s in self.segments],
        }

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, ensure_ascii=False)
