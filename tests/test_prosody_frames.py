"""Frame geometry and measurement parity for mono prosody, with just NumPy installed."""

from __future__ import annotations

import subprocess
import sys

import numpy as np
import pytest

from transcription import prosody


def reference_rms(audio, width):
    """Direct implementation of centered, zero-padded, quarter-frame RMS."""
    padded = np.pad(audio, width // 2)
    return np.array(
        [
            np.sqrt(np.mean(np.square(padded[i : i + width], dtype=np.float32)))
            for i in range(0, len(padded) - width + 1, max(1, width // 4))
        ]
    )


@pytest.mark.parametrize("length", [1, 2, 3, 4, 13, 511, 512, 2047, 2048, 2049, 16000, 16001])
@pytest.mark.parametrize("dtype", [np.int16, np.float32, np.float64])
def test_frame_geometry_and_energy_include_the_edges(length, dtype):
    # Reversed, noncontiguous audio. Amplify before converting to catch integer overflow.
    audio = (np.random.default_rng(4).uniform(-1, 1, length * 2) * 500).astype(dtype)[::-2]
    expected = reference_rms(audio, min(2048, length))
    mean = float(expected.mean())
    actual = prosody.extract_energy_features(audio, 16000)
    assert actual == {
        "rms_mean": mean,
        "rms_std": float(expected.std()),
        "db_rms": float(20 * np.log10(mean + 1e-10)),
    }
    np.testing.assert_array_equal(prosody._frame_rms(audio), reference_rms(audio, 2048))


@pytest.mark.parametrize(
    "audio",
    [
        np.array([], dtype=np.float32),
        np.array(1.0),
        np.ones((2048, 2)),
        np.array(["bad"]),
        np.r_[np.zeros(8192), np.nan],
        np.r_[np.inf, np.zeros(8192)],
    ],
)
def test_unmeasurable_audio_has_no_energy_or_pause_observations(audio):
    assert prosody.extract_energy_features(audio, 16000) == {
        "rms_mean": None,
        "rms_std": None,
        "db_rms": None,
    }
    assert prosody.detect_pauses(audio, 16000) == []


def test_silence_shares_last_frame_boundary_and_minimum_is_inclusive():
    # Last center is 4096 samples even though there is a partial hop after it.
    audio = np.zeros(4200, dtype=np.float32)
    assert prosody.detect_pauses(audio, 16000, min_pause_duration=0.256) == [(0.0, 0.256)]
    assert prosody.detect_pauses(audio, 16000, min_pause_duration=0.256001) == []
    assert prosody.extract_pause_features(audio, 16000, 0.5) == {
        "count": 1,
        "longest_ms": 256,
        "total_duration_ms": 256,
        "density_per_sec": 2.0,
    }


def test_internal_and_trailing_pauses_with_a_nonstandard_sample_rate():
    audio = np.zeros(512 * 48, dtype=np.float32)
    audio[512 * 10 : 512 * 16] = 1
    audio[512 * 26 : 512 * 32] = 1
    # Each 2048-sample window starts two hops before its center.
    assert prosody.detect_pauses(audio, 8192) == [
        (0.0, 9 / 16),
        (18 / 16, 25 / 16),
        (34 / 16, 48 / 16),
    ]


def test_threshold_is_strict_and_short_audio_keeps_fixed_pause_windows():
    audio = np.ones(1536, dtype=np.float32)
    # Centered windows cover 1024, 1536, 1536 and 1024 samples respectively.
    level = 20 * np.log10(reference_rms(audio, 2048) + 1e-10)
    assert (
        prosody.detect_pauses(audio, 8192, silence_threshold=float(level[0]), min_pause_duration=0)
        == []
    )
    assert prosody.detect_pauses(audio, 8192, silence_threshold=-2, min_pause_duration=0.01) == [
        (0.0, 1 / 16)
    ]


@pytest.mark.parametrize("length, expected", [(513, 2), (2048, 1), (24000, 1)])
def test_combined_extraction_only_computes_distinct_frame_sizes(monkeypatch, length, expected):
    audio = np.random.default_rng(21).uniform(-0.8, 0.8, length).astype(np.float32)
    audio[:4000] = 0
    energy = prosody.extract_energy_features(audio, 16000)
    pauses = prosody.extract_pause_features(audio, 16000, length / 16000)
    original = prosody._frame_rms
    calls = []

    def record(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(prosody, "_frame_rms", record)
    result = prosody.extract_prosody(audio, 16000, "Check these frames")
    assert len(calls) == expected
    assert result["energy"]["db_rms"] == energy["db_rms"]
    assert result["pauses"]["count"] == pauses["count"]
    assert result["pauses"]["longest_ms"] == pauses["longest_ms"]


def test_prosody_first_use_never_loads_the_resampling_stack():
    # Isolate the import check from other tests and optional dependency mocks.
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
import numpy as np
from transcription.prosody import extract_prosody

features = extract_prosody(np.ones(8192, dtype=np.float32), 16000, 'Test')
assert features['energy']['level'] == 'very_loud'
assert features['pauses']['count'] == 0
assert not {'librosa', 'numba', 'llvmlite'}.intersection(sys.modules)
""",
        ],
        check=True,
    )
