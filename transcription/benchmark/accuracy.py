"""Consistent normalization and recording-level scoring for English ASR benchmarks."""

from __future__ import annotations

import re
from collections.abc import Callable

NORMALIZATION = "lower-strip-punctuation-v1"


def normalize_text(text: str) -> str:
    """Lowercase, remove punctuation and collapse whitespace."""
    return " ".join(re.sub(r"[^\w\s]", "", text.lower()).split()) if text else ""


def load_scorer() -> Callable[[str, str], tuple[float, float]]:
    """Import the optional dependency before timing or starting model inference."""
    import jiwer

    def score(reference: str, hypothesis: str) -> tuple[float, float]:
        return jiwer.wer(reference, hypothesis) * 100, jiwer.cer(reference, hypothesis) * 100

    return score
