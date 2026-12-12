"""Copy the fields a redacted transcript can retain without source text replicas."""

from __future__ import annotations

import hashlib
import math
from typing import Any, TypeGuard

from .models import Segment
from .speaker_id import get_speaker_id


def _number(value: Any) -> TypeGuard[int | float]:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        return False
    return math.isfinite(value)


class RedactedSegments:
    """Keep labels consistent inside a copy without mutating caller-owned objects."""

    def __init__(self, salt: str | None):
        self._salt = salt
        self._labels: dict[str, str] = {}

    def _speaker(self, source: Segment) -> dict[str, Any] | None:
        identity = get_speaker_id(source.speaker)
        if not identity:
            return None
        if identity not in self._labels:
            if self._salt is None:
                number = len(self._labels)
            else:
                value = f"{self._salt}:speaker:{identity}".encode()
                number = int.from_bytes(hashlib.sha256(value).digest()[:8], "big")
            self._labels[identity] = f"spk_{number}"
        speaker: dict[str, Any] = {"id": self._labels[identity]}
        if isinstance(source.speaker, dict):
            confidence = source.speaker.get("confidence")
            if _number(confidence) and 0 <= confidence <= 1:
                speaker["confidence"] = confidence
        return speaker

    def copy(self, source: Segment, text: str) -> Segment:
        # Arbitrary annotations, word tokens, rendered descriptions, outcomes and
        # error text can repeat the original words. Keep only known scalar fields.
        state = source.audio_state or {}
        scalars = {}
        for key in ("pitch", "energy", "rate"):
            value = state.get(key)
            if _number(value):
                scalars[key] = value
        tone = source.tone if source.tone in ("neutral", "positive", "negative") else None
        return Segment(
            id=source.id,
            start=source.start,
            end=source.end,
            text=text,
            speaker=self._speaker(source),
            tone=tone,
            audio_state=scalars or None,
        )
