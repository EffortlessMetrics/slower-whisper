"""Conservative audio screens for opt-in enrollment and matching.

Activity is an energy heuristic. It cannot establish consent, identify speech
or exclude an unlabelled second voice.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from .speaker_id import get_speaker_id

if TYPE_CHECKING:
    from .models import Segment, Transcript


class SampleError(ValueError):
    """Actionable enrollment diagnostic, without user content."""


def _mixed(segment: Segment) -> bool:
    speaker = segment.speaker
    label = get_speaker_id(speaker)
    if not label or isinstance(speaker, dict) and speaker.get("overlap"):
        return True
    return any(word.speaker and word.speaker != label for word in segment.words or [])


def clean_indices(transcript: Transcript) -> set[int]:
    """Skip ambiguous assignments and intersecting segments, even in unordered input."""
    segments = transcript.segments
    allowed = set()
    latest_end = 0.0
    latest_index = -1
    for index in sorted(range(len(segments)), key=lambda i: segments[i].start):
        segment = segments[index]
        if segment.start < latest_end:
            allowed.discard(latest_index)
        elif not _mixed(segment):
            allowed.add(index)
        if segment.end > latest_end:
            latest_index, latest_end = index, segment.end
    return allowed


def check_enrollment(
    samples: np.ndarray, rate: int, start: float, transcript: Transcript | None
) -> None:
    """Require three seconds of material and at least two seconds above -46 dBFS."""
    if rate <= 0 or len(samples) < 3 * rate:
        raise SampleError("Supply at least three seconds of clean single-speaker audio.")
    if (
        not np.isfinite(samples).all()
        or np.count_nonzero(np.abs(samples) >= 0.999) > len(samples) * 0.01
    ):
        raise SampleError("Use a finite, unclipped recording.")
    window = max(1, round(rate / 50))
    frames = samples[: len(samples) // window * window].reshape(-1, window)
    power = np.mean(np.square(frames, dtype=np.float64), axis=1)
    if np.count_nonzero(power >= 0.005**2) * window < rate * 2:
        raise SampleError("Insufficient active audio. Choose a longer, clearer spoken passage.")
    if transcript is not None:
        end = start + len(samples) / rate
        selected = [seg for seg in transcript.segments if seg.start < end and seg.end > start]
        labels = {get_speaker_id(seg.speaker) for seg in selected}
        if len(labels) != 1 or any(_mixed(seg) for seg in selected):
            raise SampleError("Use a labelled single-speaker interval without overlap.")
