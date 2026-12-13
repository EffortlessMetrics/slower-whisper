"""The real-model quality gate must distinguish zero error from no measurement."""

import json
import math
import sys
import types
from dataclasses import replace

import pytest

from benchmarks import eval_diarization as evaluation
from transcription.diarization import Diarizer, SpeakerTurn

PERFECT = evaluation.SampleResult("perfect", evaluation.DerMetrics(0.0), 2, 2, 0, 0.1)


def test_perfect_overlapping_speakers_and_missed_speaker():
    pytest.importorskip("pyannote.metrics.diarization")
    reference = [SpeakerTurn(0, 3, "a"), SpeakerTurn(0, 3, "b")]
    perfect = evaluation.compute_der(reference, reference, duration=3.0)
    assert perfect == evaluation.DerMetrics(0.0, 0.0, 0.0, 0.0)
    missed = evaluation.compute_der(reference, reference[:1], duration=3.0)
    assert missed.value == pytest.approx(0.5)
    assert missed.missed == pytest.approx(3.0)


def test_full_recording_counts_false_alarms_in_trailing_silence():
    pytest.importorskip("pyannote.metrics.diarization")
    reference = [SpeakerTurn(0, 3, "a"), SpeakerTurn(0, 3, "b")]
    hypothesis = [*reference, SpeakerTurn(3, 6, "late")]
    score = evaluation.compute_der(reference, hypothesis, duration=4.0)
    # One false-alarm second lies inside the recording, two seconds outside.
    assert score.false_alarm == pytest.approx(1.0)
    assert score.value == pytest.approx(1 / 6)


@pytest.mark.parametrize("value", [None, -0.1, math.nan, math.inf, -math.inf])
def test_incomplete_run_cannot_pass_on_good_subset(value):
    bad = replace(PERFECT, id="partial", der=evaluation.DerMetrics(value))
    errors = evaluation.gate_errors([PERFECT, bad])
    assert errors == ["partial: missing or invalid DER"]


def test_gate_requires_complete_samples_and_preserves_thresholds():
    assert evaluation.gate_errors([])
    for bad in (
        replace(PERFECT, error="failed to load"),
        replace(PERFECT, speaker_count=None),
        replace(PERFECT, expected_speaker_count=None),
    ):
        assert evaluation.gate_errors([PERFECT, bad])
    limit = replace(PERFECT, der=evaluation.DerMetrics(2.0), speaker_count=3)
    assert evaluation.gate_errors([PERFECT, limit]) == []
    assert len(evaluation.gate_errors([limit])) == 2


@pytest.mark.parametrize("mode", ["stub", "missing"])
def test_gate_rejects_fake_backends(monkeypatch, mode, capsys):
    monkeypatch.setenv("SLOWER_WHISPER_PYANNOTE_MODE", mode)
    assert evaluation.main(["--gate"]) == 2
    assert "real pyannote" in capsys.readouterr().err


@pytest.mark.parametrize("secret", ["", "   ", None])
def test_empty_credentials_fail_before_loading(monkeypatch, secret, capsys):
    monkeypatch.setenv("SLOWER_WHISPER_PYANNOTE_MODE", "auto")
    if secret is None:
        monkeypatch.delenv("HF_TOKEN", raising=False)
    else:
        monkeypatch.setenv("HF_TOKEN", secret)
    assert evaluation.main(["--gate"]) == 2
    assert "HF_TOKEN" in capsys.readouterr().err
    with pytest.raises(RuntimeError, match="HF_TOKEN"):
        Diarizer()._ensure_pipeline()


@pytest.mark.parametrize("failure", [None, TypeError("invalid layer")])
def test_unavailable_pipeline_never_cached_or_retried(monkeypatch, tmp_path, failure):
    monkeypatch.setenv("SLOWER_WHISPER_PYANNOTE_MODE", "auto")
    monkeypatch.setenv("SLOWER_WHISPER_CACHE_ROOT", str(tmp_path))
    monkeypatch.setenv("HF_TOKEN", "test")
    calls = []

    class Pipeline:
        @classmethod
        def from_pretrained(cls, model_id, **kwargs):
            calls.append(model_id)
            if failure:
                raise failure
            return None

    monkeypatch.setitem(sys.modules, "pyannote.audio", types.SimpleNamespace(Pipeline=Pipeline))
    diarizer = Diarizer()
    with pytest.raises(RuntimeError, match="Failed to load pyannote pipeline"):
        diarizer._ensure_pipeline()
    assert diarizer._pipeline is None
    assert len(calls) == 1


def test_gate_returns_nonzero_and_writes_diagnostics(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("HF_TOKEN", "test")
    monkeypatch.setenv("SLOWER_WHISPER_PYANNOTE_MODE", "auto")
    failed = replace(PERFECT, id="failed", error="private diagnostics")
    monkeypatch.setattr(evaluation, "evaluate_sample", lambda *_: failed)
    output = tmp_path / "results.json"
    args = [
        "--gate",
        "--limit",
        "1",
        "--output-json",
        str(output),
        "--output-md",
        str(tmp_path / "summary.md"),
    ]
    assert evaluation.main(args) == 1
    assert json.loads(output.read_text())["results"][0]["error"] == "private diagnostics"
    assert capsys.readouterr().err == "FAIL: failed: evaluation failed\n"
