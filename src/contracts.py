
from dataclasses import dataclass, field
from typing import Literal, Optional

LyricsStatus = Literal["available", "empty", "uncertain", "failed"]


@dataclass(frozen=True)
class LyricsResult:
    lyrics_text: str  # "" when empty or failed
    status: LyricsStatus
    language: Optional[str] = None
    confidence: Optional[float] = None  # only if the tool really provides one
    error: Optional[str] = None


@dataclass(frozen=True)
class Prediction:
    label: Literal["Hit", "Non-Hit"]
    score: float  # model score for Hit, 0 to 1
    model_variant: str  # "audio", "lyrics" or "fused"
    lyrics_status: LyricsStatus
    warnings: list[str] = field(default_factory=list)
