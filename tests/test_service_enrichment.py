"""Round-trip REST transcripts through enrichment using the API's own multipart contract."""

from __future__ import annotations

import asyncio
import io
import json
import wave
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest

pytest.importorskip("fastapi")
pytest.importorskip("soundfile")
from fastapi.testclient import TestClient  # noqa: E402

from transcription import TranscriptionConfig  # noqa: E402
from transcription.models import Segment, Transcript, Word  # noqa: E402
from transcription.service import create_app  # noqa: E402
from transcription.service_runtime import ASRRuntime, RuntimeProfile, RuntimeState  # noqa: E402


def tone():
    samples = 6000 * np.sin(2 * np.pi * 200 * np.arange(32000) / 16000)
    raw = io.BytesIO()
    with wave.open(raw, "wb") as wav:
        wav.setparams((1, 2, 16000, 0, "NONE", "NONE"))
        wav.writeframes(samples.astype("<i2").tobytes())
    return raw.getvalue()


class AlignedEngine:
    """Control only decoding. Run the actual runtime, normalization and prosody code."""

    def __init__(self, cfg):
        self.cfg = cfg
        self.model_load_attempts = []

    def transcribe_file(self, audio_path):
        return Transcript(
            audio_path.name,
            "en",
            [
                Segment(0, 0, 1, "Hello", words=[Word("Hello", 0.1, 0.9, 0.95, "spk_0")]),
                Segment(1, 1, 2, "Next", words=[Word("Next", 1.2, 1.6, 0.88)]),
            ],
        )

    def close(self):
        pass


@pytest.fixture
def client():
    profile = RuntimeProfile.from_config(
        TranscriptionConfig(model="tiny", device="cpu", compute_type="int8", word_timestamps=True)
    )
    runtime = ASRRuntime(profile, engine_factory=AlignedEngine)
    with TestClient(create_app(runtime_factory=lambda: runtime)) as client:
        assert runtime.ready
        yield client
    assert runtime.state is RuntimeState.STOPPED


def post_enrich(client, document, audio, *, prosody=True, emotion=False):
    return client.post(
        "/enrich",
        files={
            "transcript": ("call.json", document, "application/json"),
            "audio": ("call.wav", audio, "audio/wav"),
        },
        params={"enable_prosody": prosody, "enable_emotion": emotion, "device": "cpu"},
    )


@pytest.mark.integration
def test_transcribe_then_enrich(client, monkeypatch):
    from transcription import service_serialization

    # Both projections and response encoding can scale with the full transcript.
    encode = service_serialization._transcript_to_dict
    contexts = []

    def observed(*args, **kwargs):
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            contexts.append("worker")
        else:
            contexts.append("event loop")
        return encode(*args, **kwargs)

    monkeypatch.setattr(service_serialization, "_transcript_to_dict", observed)
    audio = tone()
    raw = client.post("/transcribe", files={"audio": ("call.wav", audio, "audio/wav")})
    assert raw.status_code == 200, raw.text
    before = raw.json()
    assert before["segments"][0]["words"][0]["speaker"] == "spk_0"
    response = post_enrich(client, raw.content, audio)
    assert response.status_code == 200, response.text
    after = response.json()
    assert contexts == ["worker", "worker"]
    assert after["file"] == after["file_name"] == before["file"] == "call.wav"
    assert after["meta"]["audio_file"] == before["meta"]["audio_file"]
    assert after["meta"]["receipt"] == before["meta"]["receipt"]
    assert after["meta"]["audio_enrichment"]["success_count"] == 2
    for original, enriched in zip(before["segments"], after["segments"], strict=True):
        state = enriched.pop("audio_state")
        assert state["extraction_status"]["prosody"] == "success"
        assert state["extraction_status"]["emotion_dimensional"] == "skipped"
        assert state["prosody"]["pitch"]["mean_hz"] == pytest.approx(200, abs=1)
        original.pop("audio_state")
        assert enriched == original


@pytest.mark.parametrize(
    "alignment",
    [{}, {"words": []}, {"words": [{"word": "ok", "start": 0.2, "end": 0.7, "probability": 0.72}]}],
)
def test_uploaded_word_lists_remain_distinguishable(client, alignment):
    segment = {"id": 12, "start": 0, "end": 1, "text": "ok", **alignment}
    data = json.dumps({"file": "call.wav", "segments": [segment]}).encode()
    response = post_enrich(client, data, tone())
    assert response.status_code == 200, response.text
    (saved,) = response.json()["segments"]
    if "words" in alignment:
        assert saved["words"] == alignment["words"]
    else:
        assert "words" not in saved


@pytest.mark.parametrize("confidence", [0.0, 1.0, None])
def test_word_probability_bounds_and_documented_default(client, confidence):
    word = {"word": "ok", "start": 0, "end": 0.75}
    if confidence is not None:
        word["probability"] = confidence
    segment = {"id": 0, "start": 0, "end": 1, "text": "ok", "words": [word]}
    data = json.dumps({"file": "call.wav", "segments": [segment]}).encode()
    response = post_enrich(client, data, tone())
    assert response.status_code == 200, response.text
    (saved,) = response.json()["segments"][0]["words"]
    assert saved == {**word, "probability": 1.0 if confidence is None else confidence}


@pytest.mark.parametrize("label", [{}, {"speaker": None}, {"speaker": "spk_012"}])
def test_word_speaker_round_trip_validates_against_the_shipped_schema(client, label, tmp_path):
    from transcription.validation import validate_transcript_json

    word = {"word": "ok", "start": 0, "end": 0.75, "probability": 0.8, **label}
    segment = {"id": 0, "start": 0, "end": 1, "text": "ok", "words": [word]}
    document = {"schema_version": 2, "file": "call.wav", "language": "en", "segments": [segment]}
    response = post_enrich(client, json.dumps(document).encode(), tone())
    assert response.status_code == 200, response.text
    (saved,) = response.json()["segments"][0]["words"]
    assert saved.get("speaker") == label.get("speaker")
    path = tmp_path / "enriched.json"
    path.write_bytes(response.content)
    assert validate_transcript_json(path) == (True, [])


@pytest.mark.parametrize(
    "invalid",
    [
        {},
        "",
        [{"word": "missing times"}],
        [{"word": 1, "start": 0, "end": 1}],
        [{"word": "bool", "start": False, "end": 1}],
        [{"word": "negative", "start": -1, "end": 0}],
        [{"word": "reversed", "start": 1, "end": 0}],
        [{"word": "range", "start": 0, "end": 1, "probability": 1.1}],
        [{"word": "type", "start": 0, "end": 1, "probability": True}],
        [{"word": "number", "start": 0, "end": 1, "probability": "NaN"}],
        [{"word": "speaker", "start": 0, "end": 1, "speaker": ["spk_0"]}],
        *[
            [{"word": "speaker", "start": 0, "end": 1, "speaker": label}]
            for label in ("SPEAKER_00", "", "spk_", "spk_１", "spk_1x", "spk_1\n")
        ],
    ],
)
def test_invalid_alignments_are_rejected_before_audio_processing(client, invalid, monkeypatch):
    from transcription import service_enrich

    probe = Mock()
    monkeypatch.setattr(service_enrich, "validate_audio_format", probe)
    segment = {"id": 3, "start": 0, "end": 1, "text": "sample", "words": invalid}
    request = json.dumps({"file": "call.wav", "segments": [segment]}).encode()
    response = post_enrich(client, request, tone())
    assert response.status_code == 400, response.text
    probe.assert_not_called()
    assert "words" in response.json()["detail"]


def test_nonfinite_annotation_is_rejected_before_result_encoding(client):
    request = b'{"file":"a.wav","segments":[{"id":0,"start":0,"end":1,"text":"a"}],"annotations":{"score":1e400}}'
    response = post_enrich(client, request, tone())
    assert response.status_code == 400
    assert "Invalid transcript JSON" in response.json()["detail"]


@pytest.mark.parametrize("prosody", [False, True])
def test_unavailable_emotion_with_or_without_other_measurements(client, monkeypatch, prosody):
    from transcription import emotion

    monkeypatch.setattr(emotion, "EMOTION_AVAILABLE", False)
    monkeypatch.setattr(emotion, "_recognizer_instance", None)
    monkeypatch.setattr(emotion, "_recognizer_profile", None)
    data = json.dumps(
        {"file": "call.wav", "segments": [{"id": 9, "start": 0, "end": 1, "text": "ok"}]}
    ).encode()
    response = post_enrich(client, data, tone(), prosody=prosody, emotion=True)
    if not prosody:
        assert response.status_code == 500
        assert response.json()["detail"] == "Enrichment failed"
        return
    assert response.status_code == 200, response.text
    (segment,) = response.json()["segments"]
    status = segment["audio_state"]["extraction_status"]
    assert status["prosody"] == "success"
    assert status["emotion_dimensional"] != "success"
    assert status["errors"]
    assert segment["audio_state"]["emotion"] is None


def test_metadata_only_does_not_retry_or_reject_an_earlier_failed_measurement(client):
    state = {"extraction_status": {"prosody": "failed", "errors": ["old measurement"]}}
    segment = {"id": 6, "start": 0, "end": 1, "text": "hi", "audio_state": state}
    data = json.dumps({"file_name": "call.wav", "segments": [segment]}).encode()
    response = post_enrich(client, data, tone(), prosody=False, emotion=False)
    assert response.status_code == 200, response.text
    assert response.json()["segments"][0]["audio_state"] == state


@pytest.mark.smoke
@pytest.mark.timeout(120)
def test_cpu_speech_preserves_the_transcribed_words_and_receipt():
    fixture = (
        Path(__file__).resolve().parents[1] / "benchmarks/data/asr/audio/status_update_clean.wav"
    )
    audio = fixture.read_bytes()
    config = TranscriptionConfig(
        model="tiny", device="cpu", compute_type="int8", language="en", word_timestamps=True
    )
    runtime = ASRRuntime(RuntimeProfile.from_config(config))
    with TestClient(create_app(runtime_factory=lambda: runtime)) as client:
        assert runtime.ready
        before = client.post("/transcribe", files={"audio": (fixture.name, audio, "audio/wav")})
        assert before.status_code == 200, before.text
        after = post_enrich(client, before.content, audio)
        assert after.status_code == 200, after.text
    original = before.json()
    enriched = after.json()
    assert original["segments"] and any(s.get("words") for s in original["segments"])
    assert enriched["meta"]["receipt"] == original["meta"]["receipt"]
    for left, right in zip(original["segments"], enriched["segments"], strict=True):
        assert right.pop("audio_state")["extraction_status"]["prosody"] == "success"
        left.pop("audio_state")
        assert left == right
