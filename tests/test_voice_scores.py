"""Identification trials and verification pairs have deliberately different denominators."""

from __future__ import annotations

import math
import random

import pytest

from transcription.benchmark.voice_scores import VoiceScores


def scores() -> VoiceScores:
    table = VoiceScores(2)
    table.add([0.8, 0.1], 0)
    table.add([0.7, 0.9], 0)
    table.add([0.5, 0.5], 1)
    table.add([0.5, 0.25], None)
    table.add([0.1, 0.6], None)
    table.add([0.9, 0.9], None)
    return table


def test_distinct_pair_and_open_set_denominators_and_ties():
    table = scores()
    assert table.calibrate(0) == 0.601
    assert table.calibrate(1 / 3) == 0.501
    assert table.calibrate(2 / 3) == 0
    assert table.known == 3
    assert table.unknown == 3
    assert table.known_ties == table.unknown_ties == 1
    assert table.at(0.6) == {
        "verification_far": 4 / 9,
        "verification_frr": 1 / 3,
        "unknown_false_accept_rate": 1 / 3,
        "known_rejection_rate": 1 / 3,
        "known_misidentification_rate": 1 / 3,
        "known_correct_accept_rate": 1 / 3,
    }
    assert table.describe(0.6)["closed_set_top1"] == 1 / 3


def test_replay_histograms_no_point_outcomes_or_fabricated_thresholds():
    original = scores()
    restored = VoiceScores.from_dict(original.to_dict())
    assert restored == original
    assert restored.calibrate(0.25) == original.calibrate(0.25)
    assert restored.describe(0.1) == original.describe(0.1)
    restored.add([1, 0], None)
    assert restored.calibrate(0) is None
    assert restored.describe(None)["at_threshold"] is None


def test_binning_retains_exact_decisions_at_and_around_inclusive_cutoffs():
    for boundary in (0, 0.009, 0.145, 0.29, 0.58, 0.7, 0.999, 1):
        for value in (math.nextafter(boundary, -1), boundary, math.nextafter(boundary, 1)):
            table = VoiceScores(2)
            table.add([value, -1], 0)
            table.add([value, -1], None)
            metrics = table.at(boundary)
            assert metrics["known_correct_accept_rate"] == (value >= boundary)
            assert metrics["unknown_false_accept_rate"] == (value >= boundary)
            assert metrics["verification_frr"] == (value < boundary)


def test_rounded_scores_that_share_a_bin_still_have_a_unique_leader():
    table = VoiceScores(2)
    table.add([0.70002, 0.70001], 0)
    table.add([0.9, 0.2], None)
    assert table.describe(0.7)["closed_set_top1"] == 1
    assert table.calibrate(0) is None


@pytest.mark.parametrize(
    ("positive", "negative", "expected"), [(1, 0, 0), (0.2, 0.2, 0.5), (-0.2, 0.2, 1.0)]
)
def test_verification_equal_error_and_curve_endpoints(positive, negative, expected):
    table = VoiceScores(2)
    table.add([positive, negative], 0)
    table.add([negative, negative], None)
    info = table.describe(None)
    assert info["verification_eer"] == expected
    points = info["verification_roc_det"]
    assert (points[0]["far"], points[0]["frr"]) == (0, 1)
    assert (points[-1]["far"], points[-1]["frr"]) == (1, 0)
    assert all(p["true_accept_rate"] == pytest.approx(1 - p["frr"]) for p in points)


def test_calibration_matches_explicit_exhaustive_threshold_search():
    rng = random.Random(291)
    for _ in range(15):
        gallery = 4
        table = VoiceScores(gallery)
        trials = []
        for i in range(20):
            row = [rng.random() for _ in range(gallery)]
            label = i % gallery if i < 10 else None
            table.add(row, label)
            trials.append((row, label))

        def feasible(t, trials):
            accepted = sum(label is None and max(row) >= t for row, label in trials)
            hit = any(
                label is not None and max(row) >= t and row.index(max(row)) == label
                for row, label in trials
            )
            return hit and accepted / 10 <= 0.2

        expected = next((k / 1000 for k in range(1001) if feasible(k / 1000, trials)), None)
        assert table.calibrate(0.2) == expected


@pytest.mark.parametrize("bad", [-1.0, 1.0, math.inf, math.nan, True, "0.5"])
def test_reject_invalid_targets(bad):
    with pytest.raises(ValueError):
        scores().calibrate(bad)


def test_incomplete_or_nonfinite_evidence_is_rejected_before_accumulation():
    table = VoiceScores(2)
    with pytest.raises(ValueError, match="two"):
        VoiceScores(1)
    for row in ([1], [0, 0, 0], [1, math.nan], [math.inf, 0], [0, -1.1]):
        with pytest.raises(ValueError):
            table.add(row, 0)
    assert not table.same and not table.different
    with pytest.raises(ValueError):
        table.add([1, 0], 2)
    table.add([1, 0], 0)
    with pytest.raises(ValueError):
        table.calibrate(0.5)
    with pytest.raises(ValueError):
        table.describe(0.7)


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("known_ties", True),
        ("unknown_ties", -1),
        ("bins_per_unit", 100),
        ("same", [[500, 2]]),
        ("different", []),
        ("same", [[1001, 1]]),
        ("same", [[500, 0]]),
        ("unknown_best", [[500, 1], [500, 1]]),
        ("correct_best", [[601, 1]]),
        ("wrong_best", [[301, 1]]),
        ("same", [[500, True]]),
        ("raw_embedding", [1]),
    ],
)
def test_reject_inconsistent_histograms(name, value):
    with pytest.raises(ValueError):
        VoiceScores.from_dict({**scores().to_dict(), name: value})
