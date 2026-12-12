"""The deprecated SSE endpoint delivers one complete batch at the consumer's pace."""

from __future__ import annotations

import asyncio
import json
import wave
from pathlib import Path
from threading import Event

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from transcription import TranscriptionConfig, service_sse  # noqa: E402
from transcription.models import Segment, Transcript  # noqa: E402
from transcription.service import app  # noqa: E402


def _event(chunk: str) -> dict:
    assert chunk.startswith("data: ") and chunk.endswith("\n\n")
    return json.loads(chunk.removeprefix("data: "))


@pytest.fixture
def recording(tmp_path: Path) -> Path:
    audio = tmp_path / "normalized.wav"
    with wave.open(str(audio), "wb") as wav:
        wav.setnchannels(1)
        wav.setframerate(16000)
        wav.setsampwidth(2)
        wav.writeframes(bytes(2 * 16000 * 2))
    return audio


def _batch(count: int = 2) -> Transcript:
    return Transcript(
        file_name="internal.wav",
        language="en",
        segments=[Segment(id=i, start=i, end=i + 1, text=str(i)) for i in range(count)],
    )


def test_direct_router_and_application_share_the_same_two_endpoints():
    from fastapi import FastAPI
    from fastapi.routing import APIRoute

    from transcription import service_runtime_transcribe, service_transcribe

    mounted = FastAPI()
    mounted.include_router(service_transcribe.router)
    for application in (mounted, app):
        paths = application.openapi()["paths"]
        assert "/transcribe" in paths and "/transcribe/stream" in paths
        assert "deprecated" not in paths["/transcribe"]["post"]
        assert paths["/transcribe/stream"]["post"]["deprecated"]
    assert service_transcribe.transcribe_audio is service_runtime_transcribe.transcribe_audio
    assert [r.path for r in service_transcribe.sse_router.routes if isinstance(r, APIRoute)] == [
        "/transcribe/stream"
    ]


def test_bare_router_cannot_start_a_second_model_on_demand(recording):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from transcription import service_transcribe

    mounted = FastAPI()
    mounted.include_router(service_transcribe.router)
    with TestClient(mounted) as client:
        response = client.post(
            "/transcribe", files={"audio": ("meeting.wav", recording.read_bytes(), "audio/wav")}
        )
    assert response.status_code == 503
    assert response.json()["error"]["type"] == "runtime_not_ready"


def test_openapi_describes_a_deprecated_batch_transport():
    operation = app.openapi()["paths"]["/transcribe/stream"]["post"]
    assert operation["deprecated"]
    assert "batch" in operation["description"].lower()
    response = operation["responses"]["200"]
    assert response["headers"]["X-Transcription-Mode"]["schema"]["enum"] == ["batch"]
    examples = response["content"]["text/event-stream"]["example"]
    assert [json.loads(line[6:])["type"] for line in examples.splitlines() if line] == [
        "FINALIZED",
        "FINALIZED",
        "SESSION_ENDED",
    ]


@pytest.mark.asyncio
async def test_no_output_until_speaker_assignment_and_one_event_per_segment(recording, monkeypatch):
    from transcription import asr_engine, diarization_orchestrator

    ready, release, closed = Event(), Event(), Event()

    class Engine:
        def __init__(self, cfg):
            assert cfg.word_timestamps and cfg.model_name == "tiny"

        def transcribe_file(self, path):
            assert path == recording
            return _batch()

        def close(self):
            closed.set()

    def assign(transcript, path, config):
        assert path == recording and config.enable_diarization
        ready.set()
        assert release.wait(5)
        for index, segment in enumerate(transcript.segments):
            segment.speaker = {"id": f"spk_{index}"}
        return transcript

    monkeypatch.setattr(asr_engine, "TranscriptionEngine", Engine)
    monkeypatch.setattr(diarization_orchestrator, "_maybe_run_diarization", assign)
    config = TranscriptionConfig(
        model="tiny", device="cpu", word_timestamps=True, enable_diarization=True
    )
    results = service_sse._generate_sse_transcription(
        recording, config, True, source_name="meeting.wav"
    )
    first = asyncio.create_task(anext(results))
    try:
        assert await asyncio.to_thread(ready.wait, 5)
        assert not first.done()
    finally:
        release.set()
    events = [_event(await first)] + [_event(value) async for value in results]
    assert [event["type"] for event in events] == ["FINALIZED", "FINALIZED", "SESSION_ENDED"]
    assert [event["event_id"] for event in events] == [1, 2, 3]
    assert len({event["stream_id"] for event in events}) == 1
    assert [event["segment_id"] for event in events[:-1]] == ["seg-0", "seg-1"]
    assert [event["payload"]["segment"]["speaker"]["id"] for event in events[:-1]] == [
        "spk_0",
        "spk_1",
    ]
    complete = events[-1]["payload"]
    assert closed.is_set()
    assert complete["file_name"] == complete["meta"]["audio_file"] == "meeting.wav"
    assert complete["meta"]["audio_duration_sec"] == 2.0
    assert complete["meta"]["model_name"] == "tiny"
    assert complete["meta"]["receipt"]["model"] == "tiny"
    assert "root" not in complete["meta"]
    assert str(recording.parent) not in str(complete)
    assert complete["total_segments"] == complete["stats"]["segments_finalized"] == 2
    assert complete["stats"]["segments_partial"] == 0


@pytest.mark.asyncio
async def test_http_backpressure_and_close_stop_serialization(recording, monkeypatch):
    batch = _batch(2000)
    seen = []

    def serialize(segment, *, include_words):
        seen.append(segment.id)
        return {"id": segment.id}

    monkeypatch.setattr(service_sse, "_run_batch", lambda *_: batch)
    monkeypatch.setattr(service_sse, "_segment_to_dict", serialize)
    results = service_sse._generate_sse_transcription(recording, TranscriptionConfig(), False)
    for expected in range(2):
        assert _event(await anext(results))["event_id"] == expected + 1
        assert len(seen) == expected + 1
    await results.aclose()
    assert seen == [0, 1]


@pytest.mark.asyncio
@pytest.mark.parametrize("missing", [False, True])
async def test_failed_batch_has_only_one_terminal_error(recording, monkeypatch, missing):
    def fail(*_):
        if missing:
            pytest.fail("A missing file must fail before ASR")
        raise RuntimeError("internal model detail")

    monkeypatch.setattr(service_sse, "_run_batch", fail)
    stream = service_sse._generate_sse_transcription(
        recording.with_name("absent.wav") if missing else recording, TranscriptionConfig(), False
    )
    events = [_event(value) async for value in stream]
    (error,) = events
    assert error["type"] == "ERROR"
    assert error["payload"]["code"] == ("file_not_found" if missing else "transcription_error")
    assert not error["payload"]["recoverable"]
    assert "internal model detail" not in str(error)


@pytest.mark.asyncio
async def test_silence_has_no_phantom_segment(recording, monkeypatch):
    monkeypatch.setattr(service_sse, "_run_batch", lambda *_: _batch(0))
    stream = service_sse._generate_sse_transcription(recording, TranscriptionConfig(), False)
    (ended,) = [_event(value) async for value in stream]
    assert ended["type"] == "SESSION_ENDED"
    assert ended["payload"]["total_segments"] == 0


@pytest.mark.parametrize("failure,status", [("conversion", 400), ("missing", 500), ("setup", 500)])
def test_batch_stream_cleans_upload_before_a_response_exists(
    recording, monkeypatch, failure, status
):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from transcription import audio_io, service_transcribe

    uploads = []

    def validate(path):
        assert path.read_bytes() == recording.read_bytes()
        uploads.append(path.parent)
        if failure == "setup":
            raise OSError("Unable to read the staged recording")

    def normalize(source, output):
        if failure == "conversion":
            output.write_bytes(b"partial")
            raise audio_io.FFmpegError("Invalid recording")

    monkeypatch.setattr(service_transcribe, "validate_audio_format", validate)
    monkeypatch.setattr(audio_io, "normalize_single", normalize)
    mounted = FastAPI()
    mounted.include_router(service_transcribe.router)
    with TestClient(mounted) as client:
        response = client.post(
            "/transcribe/stream",
            files={"audio": ("meeting.wav", recording.read_bytes(), "audio/wav")},
        )
    assert response.status_code == status
    assert len(uploads) == 1 and not uploads[0].exists()
    assert recording.is_file()
