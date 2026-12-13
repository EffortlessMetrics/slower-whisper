"""Transcript upload rejection at the helper and multipart service boundaries."""

from __future__ import annotations

import json
from unittest.mock import patch

import pytest

pytest.importorskip("fastapi")

from fastapi import HTTPException  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from transcription.service import app  # noqa: E402
from transcription.service_validation import validate_transcript_json  # noqa: E402

INVALID_TRANSCRIPTS = [
    pytest.param(
        b'{"file":"a","segments":[{"id":-1,"start":0,"end":1,"text":"x"}]}',
        "segment",
        id="negative-id",
    ),
    pytest.param(
        b'{"file":"a","segments":[{"id":5,"start":0,"end":1,"text":"x"},'
        b'{"id":5,"start":1,"end":2,"text":"y"}]}',
        "segment",
        id="duplicate-id",
    ),
    pytest.param(b'{"file":"a","segments":[null]}', "segment at index", id="null-segment"),
    pytest.param(b'{"file":"a","segments":[{}]}', "segment at index", id="missing-fields"),
    pytest.param(
        b'{"file":"a","segments":[{"id":1,"start":0,"end":NaN,"text":"x"}]}',
        "Invalid transcript JSON",
        id="nonfinite",
    ),
    pytest.param(
        b'{"file":"a","segments":[{"id":1,"start":2,"end":1,"text":"x"}]}',
        "segment at index",
        id="reversed",
    ),
    pytest.param(
        b'{"file":"a","segments":[{"id":1,"start":false,"end":1,"text":"x"}]}',
        "segment at index",
        id="boolean-time",
    ),
    pytest.param(
        b'{"file":"a","segments":[{"id":1,"start":0,"end":1,"text":"x","words":[null]}]}',
        "structure",
        id="invalid-words",
    ),
    pytest.param(b"null", "must be a JSON object", id="null"),
    pytest.param(b"true", "must be a JSON object", id="true"),
    pytest.param(b"false", "must be a JSON object", id="false"),
    pytest.param(b"42", "must be a JSON object", id="integer"),
    pytest.param(b"1.5", "must be a JSON object", id="float"),
    pytest.param(b'"file_name segments"', "must be a JSON object", id="string"),
    pytest.param(b"[]", "must be a JSON object", id="empty-array"),
    pytest.param(b'["file_name", "segments"]', "must be a JSON object", id="field-array"),
    pytest.param(b"\xff", "Invalid transcript JSON", id="invalid-utf8"),
    pytest.param(b"\xfe\xff\x00", "Invalid transcript JSON", id="truncated-utf16"),
    pytest.param(b"\xff\xfe\x00\x00\x00", "Invalid transcript JSON", id="truncated-utf32"),
    pytest.param(b"{not valid json", "parse error at line 1, column 2", id="malformed-json"),
]


@pytest.mark.parametrize(("payload", "message"), INVALID_TRANSCRIPTS)
def test_invalid_transcript_is_bad_request(payload: bytes, message: str) -> None:
    """Reject invalid roots and byte encodings as client errors in the helper."""
    with pytest.raises(HTTPException) as exc_info:
        validate_transcript_json(payload)

    assert exc_info.value.status_code == 400
    assert message in exc_info.value.detail


@pytest.mark.parametrize(("payload", "message"), INVALID_TRANSCRIPTS)
def test_enrich_rejects_invalid_transcript_before_processing(payload: bytes, message: str) -> None:
    """Return structured HTTP 400 without invoking downstream audio or enrichment work."""
    client = TestClient(app, raise_server_exceptions=False)
    with (
        patch("transcription.service_enrich.save_upload_file_streaming") as save_audio,
        patch("transcription.service_enrich.validate_audio_format") as probe_audio,
        patch("transcription.api.load_transcript") as load_transcript,
        patch("transcription.service_enrich.enrich_transcript") as enrich_transcript,
    ):
        response = client.post(
            "/enrich",
            files={
                "transcript": ("transcript.json", payload, "application/json"),
                "audio": ("test.wav", b"unused audio", "audio/wav"),
            },
        )

    assert response.status_code == 400
    body = response.json()
    assert body["error"]["type"] == "bad_request"
    assert body["error"]["status_code"] == 400
    assert body["detail"] == body["error"]["message"]
    assert message in body["detail"]
    assert body["error"]["request_id"] == response.headers["x-request-id"]
    save_audio.assert_not_called()
    probe_audio.assert_not_called()
    load_transcript.assert_not_called()
    enrich_transcript.assert_not_called()


def test_decode_error_does_not_echo_uploaded_bytes(caplog: pytest.LogCaptureFixture) -> None:
    """Keep submitted content out of decode-failure response details and logs."""
    with pytest.raises(HTTPException) as exc_info:
        validate_transcript_json(b'{"private-note": "private-content-\xff"}')

    assert exc_info.value.status_code == 400
    assert "private-content" not in str(exc_info.value.detail)
    assert "private-content" not in caplog.text


def test_valid_unicode_object_is_accepted() -> None:
    """Continue accepting UTF-8 objects with Unicode source names and segment text."""
    payload = json.dumps(
        {
            "file_name": "会議.wav",
            "segments": [{"id": 0, "start": 0.0, "end": 1.0, "text": "こんにちは 🌍"}],
        },
        ensure_ascii=False,
    ).encode("utf-8")

    validate_transcript_json(payload)


@pytest.mark.parametrize("file_key", ["file", "file_name"])
def test_enrich_uses_parsed_file_and_api_transcripts_without_disk_roundtrip(file_key):
    payload = json.dumps(
        {
            file_key: "hello.wav",
            "segments": [{"id": 0, "start": 0, "end": 1, "text": "Hello"}],
        }
    )
    client = TestClient(app)
    with (
        patch("transcription.service_enrich.validate_audio_format"),
        patch("transcription.api.load_transcript") as load_from_disk,
        patch(
            "transcription.service_enrich.enrich_transcript",
            side_effect=lambda **kw: kw["transcript"],
        ) as enrich,
    ):
        response = client.post(
            "/enrich", files={"transcript": ("a.json", payload), "audio": ("a.wav", b"audio")}
        )
    assert response.status_code == 200
    assert response.json()["segments"][0]["text"] == "Hello"
    assert enrich.call_args.kwargs["transcript"].file_name == "hello.wav"
    load_from_disk.assert_not_called()


@pytest.mark.asyncio
async def test_enrich_limits_transcript_read_before_validation(monkeypatch):
    from unittest.mock import AsyncMock

    from transcription import service_enrich

    monkeypatch.setattr(service_enrich, "MAX_TRANSCRIPT_SIZE_MB", 1)
    audio = AsyncMock()
    transcript = AsyncMock()
    transcript.read.return_value = b"x" * (1024 * 1024 + 1)
    with pytest.raises(HTTPException) as error:
        await service_enrich.enrich_audio(transcript, audio)
    assert error.value.status_code == 413
    transcript.read.assert_awaited_once_with(1024 * 1024 + 1)
    audio.read.assert_not_awaited()
