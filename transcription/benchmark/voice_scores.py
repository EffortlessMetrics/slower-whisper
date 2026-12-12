"""Open-set identification and verification statistics without retaining trial identities."""

from __future__ import annotations

import math
from bisect import bisect_right
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

# A score is in bin k exactly when k/1000 <= score < (k+1)/1000.
# Testing k/1000 against the stored bin then agrees with the registry's >=.
_SCALE = 1000
_GRID = tuple(i / _SCALE for i in range(-_SCALE, _SCALE + 1))
_COLUMNS = ("same", "different", "correct_best", "wrong_best", "unknown_best")


def _bin(score: float) -> int:
    if isinstance(score, bool) or not -1 <= score <= 1:
        raise ValueError("Expected a finite cosine similarity")
    return bisect_right(_GRID, score) - 1 - _SCALE


def validate_target(target: float) -> None:
    if type(target) not in (float, int) or not 0 <= target < 1:
        raise ValueError("The unknown-speaker false acceptance target must be in [0, 1)")


@dataclass
class VoiceScores:
    """One split. Pair trials and one-to-many decisions have different denominators."""

    gallery_size: int
    same: Counter[int] = field(default_factory=Counter)
    different: Counter[int] = field(default_factory=Counter)
    correct_best: Counter[int] = field(default_factory=Counter)
    wrong_best: Counter[int] = field(default_factory=Counter)
    unknown_best: Counter[int] = field(default_factory=Counter)
    known_ties: int = 0
    unknown_ties: int = 0

    def __post_init__(self) -> None:
        if type(self.gallery_size) is not int or self.gallery_size < 2:
            raise ValueError("Use at least two enrolled voices")

    @property
    def known(self) -> int:
        return self.same.total()

    @property
    def unknown(self) -> int:
        return self.unknown_best.total() + self.unknown_ties

    def add(self, scores: Sequence[float], target: int | None) -> None:
        """Record one query against every enrolled profile. None denotes an unknown."""
        if len(scores) != self.gallery_size:
            raise ValueError("Missing or extra gallery comparison")
        if target is not None and (type(target) is not int or not 0 <= target < len(scores)):
            raise ValueError("Invalid reference index")
        bins = [_bin(score) for score in scores]
        for i, key in enumerate(bins):
            column = self.same if i == target else self.different
            column[key] += 1

        # Both sorting and tie detection precede binning. Close scores can
        # share a reported bin without tying in the underlying comparison.
        best = max(scores)
        if scores.count(best) > 1:
            if target is None:
                self.unknown_ties += 1
            else:
                self.known_ties += 1
        elif target is None:
            self.unknown_best[_bin(best)] += 1
        elif scores[target] == best:
            self.correct_best[bins[target]] += 1
        else:
            self.wrong_best[_bin(best)] += 1

    def _check(self, *, split: bool = True) -> None:
        if split and (not self.known or not self.unknown):
            raise ValueError("Both enrolled and unknown probes are required")
        if (
            not self.known + self.unknown
            or self.known != self.correct_best.total() + self.wrong_best.total() + self.known_ties
            or self.different.total()
            != (self.known + self.unknown) * self.gallery_size - self.known
            or self.correct_best - self.same
            or self.wrong_best + self.unknown_best - self.different
        ):
            raise ValueError("Inconsistent pair or identification counts")

    def to_dict(self) -> dict[str, Any]:
        """Sparse histograms carry no names, sample references, waveforms or vectors."""
        self._check(split=False)
        return {
            "gallery_size": self.gallery_size,
            "bins_per_unit": _SCALE,
            "known_ties": self.known_ties,
            "unknown_ties": self.unknown_ties,
            **{key: [[k, v] for k, v in sorted(getattr(self, key).items())] for key in _COLUMNS},
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> VoiceScores:
        required = {"gallery_size", "bins_per_unit", "known_ties", "unknown_ties", *_COLUMNS}
        if not isinstance(raw, dict) or set(raw) != required or raw["bins_per_unit"] != _SCALE:
            raise ValueError("Invalid score distribution")
        result = cls(raw["gallery_size"])
        for key in ("known_ties", "unknown_ties"):
            if type(raw[key]) is not int or raw[key] < 0:
                raise ValueError("Invalid tie count")
            setattr(result, key, raw[key])
        for name in _COLUMNS:
            rows = raw[name]
            if not isinstance(rows, list) or len(rows) > len(_GRID):
                raise ValueError("Invalid histogram")
            previous = -_SCALE - 1
            for row in rows:
                if (
                    not isinstance(row, list)
                    or len(row) != 2
                    or any(type(n) is not int for n in row)
                ):
                    raise ValueError("Invalid histogram entry")
                key, count = row
                if not previous < key <= _SCALE or count <= 0:
                    raise ValueError("Invalid histogram range or count")
                getattr(result, name)[key] = count
                previous = key
        result._check(split=False)
        return result

    def include(self, condition: VoiceScores) -> None:
        """Pool counts from a test condition, even when one class is absent there."""
        condition._check(split=False)
        if self.gallery_size != condition.gallery_size:
            raise ValueError("Inconsistent enrollment count")
        for column in _COLUMNS:
            getattr(self, column).update(getattr(condition, column))
        self.known_ties += condition.known_ties
        self.unknown_ties += condition.unknown_ties

    def decisions(self, threshold: float | None) -> dict[str, int | None]:
        """Raw counts keep one-sided conditions and missing thresholds explicit."""

        def count(column: Counter[int]) -> int | None:
            if threshold is None:
                return None
            return sum(n for k, n in column.items() if k / _SCALE >= threshold)

        return {
            "known_probes": self.known,
            "unknown_probes": self.unknown,
            "correct_accepts": count(self.correct_best),
            "misidentifications": count(self.wrong_best),
            "unknown_accepts": count(self.unknown_best),
        }

    def calibrate(self, max_far: float) -> float | None:
        """Lowest grid threshold meeting the development unknown false acceptance bound."""
        validate_target(max_far)
        self._check()
        accepted = sum(v for k, v in self.unknown_best.items() if k >= 0)
        for index in range(_SCALE + 1):
            if accepted / self.unknown <= max_far:
                # Rejecting everyone provides no usable operating point.
                if any(k >= index for k in self.correct_best):
                    return index / _SCALE
                break
            accepted -= self.unknown_best[index]
        return None

    def at(self, threshold: float) -> dict[str, float]:
        """Measure both verification pairs and complete identification attempts."""
        self._check()
        key = _bin(threshold)
        if threshold < 0 or threshold != key / _SCALE:
            raise ValueError("Expected a nonnegative grid threshold")

        def count(column: Counter[int]) -> int:
            return sum(n for k, n in column.items() if k >= key)

        correct = count(self.correct_best)
        wrong = count(self.wrong_best)
        return {
            "verification_far": count(self.different) / self.different.total(),
            "verification_frr": (self.known - count(self.same)) / self.known,
            "unknown_false_accept_rate": count(self.unknown_best) / self.unknown,
            "known_rejection_rate": (self.known - correct - wrong) / self.known,
            "known_misidentification_rate": wrong / self.known,
            "known_correct_accept_rate": correct / self.known,
        }

    def describe(self, threshold: float | None) -> dict[str, Any]:
        """Interpolate EER on the verification curve, including the reject-all endpoint."""
        self._check()
        points = [{"threshold": None, "far": 0.0, "frr": 1.0, "true_accept_rate": 0.0}]
        positive = negative = 0
        same_count, different_count = self.known, self.different.total()
        previous_far, previous_frr = 0.0, 1.0
        eer = None
        for index in sorted(self.same.keys() | self.different.keys(), reverse=True):
            positive += self.same[index]
            negative += self.different[index]
            far = negative / different_count
            frr = (same_count - positive) / same_count
            points.append(
                {
                    "threshold": index / _SCALE,
                    "far": far,
                    "frr": frr,
                    "true_accept_rate": positive / same_count,
                }
            )
            if eer is None and far >= frr:
                distance = previous_frr - previous_far
                fraction = distance / (distance + (far - frr))
                eer = previous_far + (far - previous_far) * fraction
            previous_far, previous_frr = far, frr
        assert eer is not None and math.isfinite(eer)
        return {
            "known_probes": self.known,
            "unknown_probes": self.unknown,
            "closed_set_top1": self.correct_best.total() / self.known,
            "verification_eer": eer,
            "verification_roc_det": points,
            "at_threshold": self.at(threshold) if threshold is not None else None,
        }
