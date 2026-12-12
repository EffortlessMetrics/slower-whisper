"""Validate eager and lazy ASR results before exposing any transcript text."""

from __future__ import annotations

import logging
import math
from collections.abc import Iterator, Mapping
from itertools import pairwise
from operator import index
from typing import Any

from .exceptions import ASRInferenceError, ASROutputError
from .models import Segment, Word

logger = logging.getLogger(__name__)


def _iterate(raw: Any) -> Iterator[Any]:
    if isinstance(raw, (str, bytes, bytearray, Mapping)):
        raise ASROutputError(
            "The ASR backend returned an invalid segment collection",
            context={"violation": "segment_collection_type"},
        )
    try:
        try:
            iterator = iter(raw)
        except TypeError as exc:
            raise ASROutputError(
                "The ASR backend returned a non-iterable segment collection",
                context={"violation": "segments_not_iterable"},
            ) from exc
        yield from iterator
    except ASROutputError:
        raise
    except Exception as exc:
        raise ASRInferenceError(
            "ASR inference failed while consuming segment output",
            context={"phase": "segment_iteration"},
        ) from exc


def _invalid(position: int, violation: str) -> ASROutputError:
    return ASROutputError(
        "The ASR backend returned an invalid segment",
        context={"segment_index": position, "violation": violation},
    )


def _words(raw_words: Any, position: int) -> list[Word]:
    """Keep only measured optional words. Do not substitute timing or confidence."""
    words = []
    for word_index, raw in enumerate(raw_words):
        try:
            text = raw.word
            start = float(raw.start)
            end = float(raw.end)
            probability = float(raw.probability)
            if (
                not isinstance(text, str)
                or not text.strip()
                or not 0 <= start <= end < math.inf
                or not 0 <= probability <= 1
            ):
                raise ValueError("invalid word")
        except Exception:
            logger.warning("Skipping invalid word at segment %d, word %d", position, word_index)
            continue
        words.append(Word(word=text, start=start, end=end, probability=probability))
    return words


def _segment(raw: Any, position: int, *, word_timestamps: bool) -> Segment:
    try:
        start = float(raw.start)
        end = float(raw.end)
    except Exception as exc:
        raise _invalid(position, "required_shape") from exc
    if not (math.isfinite(start) and math.isfinite(end)):
        raise _invalid(position, "non_finite_timing")
    if start < 0 or end < 0:
        raise _invalid(position, "negative_timing")
    if end < start:
        raise _invalid(position, "end_before_start")
    try:
        text = raw.text
    except Exception as exc:
        raise _invalid(position, "missing_text") from exc
    if not isinstance(text, str):
        raise _invalid(position, "text_not_string")

    try:
        raw_words = getattr(raw, "words", None) if word_timestamps else None
        words = _words(raw_words, position) if raw_words is not None else None
        tokens = getattr(raw, "tokens", None)
        measurement = Segment(
            id=position,
            start=start,
            end=end,
            text=text.strip(),
            words=words or None,
            tokens=[index(token) for token in tokens] if tokens is not None else None,
            avg_logprob=float(getattr(raw, "avg_logprob", 0.0)),
            compression_ratio=float(getattr(raw, "compression_ratio", 1.0)),
            no_speech_prob=float(getattr(raw, "no_speech_prob", 0.0)),
            temperature=float(getattr(raw, "temperature", 0.0)),
            seek=int(getattr(raw, "seek", 0)),
        )
    except Exception as exc:
        raise _invalid(position, "invalid_optional_fields") from exc
    if not all(
        math.isfinite(value)
        for value in (
            measurement.avg_logprob,
            measurement.compression_ratio,
            measurement.no_speech_prob,
            measurement.temperature,
        )
    ):
        raise _invalid(position, "invalid_optional_fields")
    return measurement


def parse_asr_result(result: Any, *, word_timestamps: bool = False) -> tuple[list[Segment], Any]:
    """Consume a provider result once. Return nothing until the last segment validates."""
    if not isinstance(result, tuple) or len(result) != 2:
        raise ASROutputError(
            "The ASR backend returned an invalid transcription result",
            context={"violation": "result_shape"},
        )
    raw_segments, info = result
    segments = [
        _segment(raw, i, word_timestamps=word_timestamps)
        for i, raw in enumerate(_iterate(raw_segments))
    ]
    if any(left.start > right.start for left, right in pairwise(segments)):
        segments.sort(key=lambda item: (item.start, item.end))
        for i, segment in enumerate(segments):
            segment.id = i
    return segments, info
