"""Compare streaming audio measurements with independent scalar reductions."""

from __future__ import annotations

import numpy as np
import pytest

from transcription import audio_health
from transcription.prosody_extended import analyze_monotony


def _original(samples, rate):
    rms = float(np.sqrt(np.mean(samples**2)))
    energy = samples**2
    high = np.percentile(energy, 90)
    low = max(np.percentile(energy, 10), 1e-10)
    snr = float(np.clip(10.0 * np.log10(high / low), 0, 60)) if high >= 1e-10 else 0.0
    centroid = None
    if len(samples) >= 64:
        magnitude = np.abs(np.fft.rfft(samples * np.hanning(len(samples))))
        if np.sum(magnitude) >= 1e-10:
            frequencies = np.fft.rfftfreq(len(samples), d=1.0 / rate)
            center = np.sum(frequencies * magnitude) / np.sum(magnitude)
            centroid = float(np.clip(center, 0.0, rate / 2.0))
    return rms, snr, centroid


@pytest.mark.parametrize("rate", [8000, 16000, 44100, 48000])
def test_scratch_energy_matches_two_independent_scalar_percentiles(rate):
    rng = np.random.default_rng(7501)
    for length in (1, 2, 7, 63, 64, 65, 160, 319, 320, 512, 1600, 4096, 4097, 8192):
        values = rng.integers(-32768, 32768, size=length, dtype=np.int16)
        for data in (values, np.zeros_like(values), np.resize([-32768, 0, 32767], length)):
            pcm = data.astype("<i2").tobytes()
            expected = _original(data.astype(np.float32) / 32768.0, rate)
            health = audio_health.analyze_chunk_health(pcm, rate)
            assert (health.rms_energy, health.snr_proxy, health.spectral_centroid) == expected


def test_regular_frames_reuse_geometry_and_only_partition_private_energy(monkeypatch):
    audio_health._cached_grid.cache_clear()
    original = np.percentile
    buffers = []

    def percentile(values, q, **kwargs):
        assert kwargs["overwrite_input"] is True
        buffers.append(values)
        return original(values, q, **kwargs)

    monkeypatch.setattr(np, "percentile", percentile)
    for i in range(100):
        samples = np.full(320, i + 1, dtype="<i2")
        health = audio_health.analyze_chunk_health(samples.tobytes(), 16000)
        assert health.rms_energy == (i + 1) / 32768.0
    assert len(buffers) == 200
    assert all(a is b for a, b in zip(buffers[::2], buffers[1::2], strict=True))
    assert len({id(b) for b in buffers}) == 100
    info = audio_health._cached_grid.cache_info()
    assert (info.hits, info.misses, info.currsize) == (99, 1, 1)
    assert all(not array.flags.writeable for array in audio_health._cached_grid(320, 16000))


def test_grid_count_and_size_are_bounded_and_rate_is_part_of_the_key():
    audio_health._cached_grid.cache_clear()
    for size in range(300, 330):
        audio_health.analyze_chunk_health(bytes(size * 2), 8000)
    assert audio_health._cached_grid.cache_info().currsize == 16
    first = audio_health._cached_grid(320, 8000)
    second = audio_health._cached_grid(320, 16000)
    assert first[1][-1] == 4000
    assert second[1][-1] == 8000
    before = audio_health._cached_grid.cache_info()
    audio_health.analyze_chunk_health(bytes(4097 * 2), 8000)
    assert audio_health._cached_grid.cache_info() == before


@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.int16])
def test_pitch_deciles_preserve_scalar_precision_and_leave_input_untouched(dtype):
    rng = np.random.default_rng(10)
    for size in (3, 4, 11, 12, 31, 128, 513):
        values = rng.uniform(80, 220, 2 * size).astype(dtype)[::2]
        values.flags.writeable = False
        expected = np.percentile(values, 90) - np.percentile(values, 10)
        assert analyze_monotony(values).pitch_range_hz == expected
