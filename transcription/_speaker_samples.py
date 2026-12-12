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


_MIN_POWER = 0.005**2


def _active_windows(samples: np.ndarray, window: int) -> int:
    frames = samples[: len(samples) // window * window].reshape(-1, window)
    power = np.mean(np.square(frames, dtype=np.float64), axis=1)
    return int(np.count_nonzero(power >= _MIN_POWER))


def _check_gap(samples: np.ndarray, window: int) -> None:
    """Screen uncovered intervals, including short gaps and the end of a clip."""
    tail = samples[len(samples) // window * window :]
    if _active_windows(samples, window) or (
        tail.size and np.mean(np.square(tail, dtype=np.float64)) >= _MIN_POWER
    ):
        raise SampleError("Speaker labels must cover all active enrollment audio.")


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
    if _active_windows(samples, window) * window < rate * 2:
        raise SampleError("Insufficient active audio. Choose a longer, clearer spoken passage.")
    if transcript is not None:
        offset = int(start * rate)
        end = (offset + len(samples)) / rate
        selected = sorted(
            (seg for seg in transcript.segments if seg.start < end and seg.end > offset / rate),
            key=lambda seg: seg.start,
        )
        labels = {get_speaker_id(seg.speaker) for seg in selected}
        if len(labels) != 1 or any(_mixed(seg) for seg in selected):
            raise SampleError("Use a labelled single-speaker interval without overlap.")
        previous = 0
        for seg in selected:
            left = max(0, round(seg.start * rate) - offset)
            right = min(len(samples), round(seg.end * rate) - offset)
            if left < previous or right <= left:
                raise SampleError("Use a labelled single-speaker interval without overlap.")
            _check_gap(samples[previous:left], window)
            previous = right
        _check_gap(samples[previous:], window)
