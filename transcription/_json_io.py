"""Finite JSON numbers for uploaded transcripts, model replies and persisted events."""

from __future__ import annotations

import json
import math
from typing import Any


def _finite(value: str) -> float:
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("Expected a finite JSON number")
    return number


def loads_finite(text: str) -> Any:
    """Reject nonstandard constants and exponents outside the float range, at any depth."""
    return json.loads(text, parse_constant=_finite, parse_float=_finite)
