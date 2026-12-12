"""Functional and scheduling contracts for bounded audio enrichment."""

from __future__ import annotations

import json
from contextlib import nullcontext
from threading import Event, current_thread
from unittest.mock import Mock

import numpy as np
import pytest

from transcription import api, cli, prosody
from transcription import audio_enrichment as audio
from transcription._concurrency import ordered_results
from transcription.config import EnrichmentConfig
from transcription.exceptions import ConfigurationError
from transcription.models import Segment, Transcript


def make_transcript(count=6):
    return Transcript(
        "meeting.wav",
        "en",
        [
            Segment(100 - i, i, i + 1, "What should we do?" if i % 2 else "Done.")
            for i in range(count)
        ],
    )


@pytest.mark.parametrize("invalid", [True, 0, -1, 33, 1.0, "4", None])
def test_worker_bound_is_validated_before_loading_models(invalid, tmp_path, monkeypatch):
    monkeypatch.setattr(audio, "get_emotion_recognizer", Mock(side_effect=AssertionError))
    with pytest.raises(ConfigurationError, match="max_workers"):
        EnrichmentConfig(max_workers=invalid)
    with pytest.raises(ConfigurationError, match="max_workers"):
        audio.enrich_transcript_audio(
            make_transcript(), tmp_path / "missing.wav", max_workers=invalid
        )


def test_cli_config_and_env_worker_precedence(tmp_path, monkeypatch):
    config = tmp_path / "options.json"
    config.write_text('{"max_workers":1,"enable_emotion":false}')
    monkeypatch.setenv("SLOWER_WHISPER_ENRICH_MAX_WORKERS", "3")
    assert EnrichmentConfig.from_sources().max_workers == 3
    assert EnrichmentConfig.from_sources(config_file=config).max_workers == 1
    args = cli.build_parser().parse_args(["enrich", "--config", str(config), "--max-workers", "5"])
    selected = cli._config_from_enrich_args(args)
    assert selected.max_workers == 5 and not selected.enable_emotion
    monkeypatch.setenv("SLOWER_WHISPER_ENRICH_MAX_WORKERS", "many")
    with pytest.raises(ValueError, match="MAX_WORKERS"):
        EnrichmentConfig.from_env()


def test_ordered_map_never_queues_a_whole_recording():
    gate = Event()
    issued = []

    def inputs():
        for i in range(1000):
            issued.append(i)
            yield i

    def process(i):
        if i == 0:
            assert gate.wait(timeout=10)
        elif i == 1:
            gate.set()
        return i

    results = ordered_results(process, inputs(), workers=2)
    assert next(results) == 0 and issued == [0, 1]
    assert list(results) == list(range(1, 1000))
    with pytest.raises(ValueError):
        next(ordered_results(process, [], workers=0))


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_parallel_reads_keep_inference_serial_and_ordered_despite_failures(
    device, monkeypatch, tmp_path
):
    # This test instruments the device boundary. It requires no accelerator.
    owner = current_thread()
    calls = []
    second_read = Event()

    class Extractor:
        def reader_session(self):
            return nullcontext()

        def extract_segment(self, start, end, **kwargs):
            assert current_thread() != owner
            if start == 0:
                assert second_read.wait(timeout=10)
            elif start == 1:
                second_read.set()
            elif start == 3:
                raise OSError("bad slice")
            return np.array([start], dtype=np.float32), 16000

    class Recognizer:
        def extract_emotion_dimensional(self, signal, rate):
            assert current_thread() == owner and rate == 16000
            calls.append(("dim", int(signal[0])))
            if signal[0] == 1:
                raise RuntimeError("model unavailable")
            return {"valence": {"score": 0.6, "level": "neutral"}}

        def extract_emotion_categorical(self, signal, rate):
            assert current_thread() == owner and rate == 16000
            calls.append(("cat", int(signal[0])))
            return {"categorical": {"primary": "neutral", "confidence": 0.7}}

    factory = Mock(return_value=Recognizer())
    monkeypatch.setattr(audio, "AudioSegmentExtractor", Mock(return_value=Extractor()))
    monkeypatch.setattr(audio, "get_emotion_recognizer", factory)
    transcript = make_transcript()
    result = audio.enrich_transcript_audio(
        transcript,
        tmp_path / "mock.wav",
        enable_prosody=False,
        enable_categorical_emotion=True,
        device=device,
        max_workers=2,
    )
    factory.assert_called_once_with(
        device=device, dimensional_model_name=None, categorical_model_name=None, sources=None
    )
    assert result is transcript and [s.id for s in result.segments] == [100, 99, 98, 97, 96, 95]
    assert calls == [(op, i) for i in (0, 1, 2, 4, 5) for op in ("dim", "cat")]
    stats = result.meta["audio_enrichment"]
    assert (stats["success_count"], stats["partial_count"], stats["failed_count"]) == (4, 1, 1)
    assert "bad slice" in result.segments[3].audio_state["extraction_status"]["errors"][0]
    assert "model unavailable" in result.segments[1].audio_state["extraction_status"]["errors"][0]


def test_real_waveforms_are_measured_once_with_identical_results_in_order(tmp_path, monkeypatch):
    sf = pytest.importorskip("soundfile")
    sample_rate = 16000
    count = 7
    waveform = np.concatenate(
        [
            np.sin(2 * np.pi * (120 + i * 30) * np.arange(sample_rate) / sample_rate)
            * (0.1 + i * 0.05)
            for i in range(count)
        ]
    )
    path = tmp_path / "meeting.wav"
    sf.write(path, waveform, sample_rate)
    source, rate = sf.read(path, dtype="float32")
    reference = make_transcript(count)
    sample = [
        {"audio": source[i * rate : (i + 1) * rate], "sr": rate, "text": segment.text}
        for i, segment in enumerate(reference.segments)
    ]
    expected = prosody.compute_speaker_baseline(sample)
    measure = Mock(wraps=audio.extract_prosody)
    monkeypatch.setattr(audio, "extract_prosody", measure)
    outputs = []
    for workers in (1, 2, 4, 16):
        result = api.enrich_transcript(
            make_transcript(count),
            path,
            EnrichmentConfig(
                enable_emotion=False,
                max_workers=workers,
                enable_turn_metadata=False,
                enable_speaker_stats=False,
            ),
        )
        receipt = result.meta["audio_enrichment"]
        assert receipt["success_count"] == count
        assert receipt["effective_workers"] == min(workers, count)
        assert receipt["speaker_baseline"] == expected
        assert measure.call_count == count
        measure.reset_mock()
        states = [s.audio_state for s in result.segments]
        outputs.append(json.dumps(states, sort_keys=True, allow_nan=False))
    assert len(set(outputs)) == 1


def test_native_praat_lookup_matches_prior_linear_hertz_query():
    pm = pytest.importorskip("parselmouth")
    from parselmouth.praat import call

    sr = 16000
    t = np.arange(sr) / sr
    signal = np.sin(2 * np.pi * (120 * t + 70 * t * t))
    signal[4000:9000] = 0
    sound = pm.Sound(signal, sampling_frequency=sr)
    pitch = call(sound, "To Pitch", 0.0, 75, 600)
    sampled = np.array(
        [
            call(pitch, "Get value at time", x, "Hertz", "Linear")
            for x in np.arange(sound.xmin, sound.xmax, 0.01)
        ]
    )
    voiced = sampled[np.isfinite(sampled) & (sampled > 0)]
    assert 0 < len(voiced) < len(sampled)
    result = prosody.extract_pitch_features(signal, sr)
    assert result["mean_hz"] == float(np.mean(voiced))
    assert result["std_hz"] == float(np.std(voiced))
    assert result["min_hz"] == float(np.min(voiced))
    assert result["max_hz"] == float(np.max(voiced))


def test_bad_baseline_does_not_discard_individual_results(monkeypatch, tmp_path):
    reader = Mock()
    reader.reader_session.return_value = nullcontext()
    reader.extract_segment.return_value = (np.ones(32, dtype="float32"), 16000)
    monkeypatch.setattr(audio, "AudioSegmentExtractor", Mock(return_value=reader))
    monkeypatch.setattr(
        audio, "extract_prosody", lambda *a, **kw: {"energy": {"db_rms": -30, "level": "quiet"}}
    )
    monkeypatch.setattr(
        audio, "baseline_from_prosody", Mock(side_effect=ValueError("bad baseline"))
    )
    result = audio.enrich_transcript_audio(
        make_transcript(3), tmp_path / "test.wav", enable_emotion=False, max_workers=2
    )
    receipt = result.meta["audio_enrichment"]
    assert receipt["success_count"] == 3
    assert not receipt["speaker_baseline_computed"] and "bad baseline" in receipt["baseline_error"]
    assert all(seg.audio_state["prosody"]["energy"]["level"] == "quiet" for seg in result.segments)


def test_missing_recording_fails_each_segment_after_one_open(tmp_path, monkeypatch):
    reader = Mock(side_effect=OSError("unreadable recording"))
    model = Mock(side_effect=AssertionError("should not load a checkpoint"))
    monkeypatch.setattr(audio, "AudioSegmentExtractor", reader)
    monkeypatch.setattr(audio, "get_emotion_recognizer", model)
    path = tmp_path / "missing.wav"
    result = audio.enrich_transcript_audio(make_transcript(200), path, max_workers=4)
    reader.assert_called_once_with(path)
    model.assert_not_called()
    info = result.meta["audio_enrichment"]
    assert info["effective_workers"] == 0
    assert info["failed_count"] == 200
    errors = [segment.audio_state["extraction_status"]["errors"] for segment in result.segments]
    assert all(len(row) == 1 and "unreadable recording" in row[0] for row in errors)
    assert len({id(row) for row in errors}) == 200
