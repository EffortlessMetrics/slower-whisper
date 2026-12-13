"""Run on stdin with python -I inside a deployment image. No checkout or test dependencies."""

from __future__ import annotations

import base64
import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request
import wave
from importlib import metadata
from pathlib import Path

FIXTURE = Path("/data/raw_audio/meeting.wav")
ORIGIN = "http://127.0.0.1:8000"


def identity() -> dict:
    import slower_whisper
    import transcription
    from transcription.build_info import get_package_build_info

    version = metadata.version("slower-whisper")
    assert transcription.__version__ == slower_whisper.__version__ == version
    for module in [transcription, slower_whisper]:
        assert "site-packages" in Path(module.__file__).resolve().parts
    assert os.getuid() != 0 and os.access("/cache", os.W_OK) and os.access("/data", os.W_OK)
    return {"version": version, "uid": os.getuid(), **get_package_build_info().to_dict()}


def check_speech(lines: list[str]) -> None:
    """Allow small decoder differences while rejecting silence and placeholder text."""
    words = " ".join(lines).casefold()
    assert "budget" in words and "friday" in words, "Expected the recorded meeting fixture"


def check_batch() -> dict:
    subprocess.run(
        [
            "slower-whisper",
            "transcribe",
            "--root",
            "/data",
            "--device",
            "cpu",
            "--model",
            "tiny",
            "--compute-type",
            "int8",
            "--language",
            "en",
            "--word-timestamps",
        ],
        check=True,
        timeout=120,
        stdout=sys.stderr,
    )
    output = Path("/data/whisper_json/meeting.json")
    report = json.loads(output.read_bytes())
    check_speech([s["text"] for s in report["segments"]])
    subprocess.run(
        ["slower-whisper", "validate", output], check=True, timeout=30, stdout=sys.stderr
    )
    return {"batch_segments": len(report["segments"])}


def _request_json(request: str | urllib.request.Request, *, timeout: int) -> dict:
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.load(response)
    except urllib.error.HTTPError as exc:
        exc.close()
        raise


def check_rest(version: str) -> dict:
    # A fresh container is live only after the service startup hook has completed.
    deadline = time.monotonic() + 90
    while True:
        try:
            ready = _request_json(ORIGIN + "/health/ready", timeout=5)
            assert ready["checks"]["runtime"]["ready"] is True
            break
        except OSError:
            if time.monotonic() >= deadline:
                raise
            time.sleep(0.5)
    live = _request_json(ORIGIN + "/health/live", timeout=5)
    assert live["version"] == version
    request = urllib.request.Request(
        ORIGIN + "/transcribe",
        data=(
            b'--boundary\r\nContent-Disposition: form-data; name="audio"; filename="meeting.wav"\r\n'
            b"Content-Type: audio/wav\r\n\r\n" + FIXTURE.read_bytes() + b"\r\n--boundary--\r\n"
        ),
        headers={"Content-Type": "multipart/form-data; boundary=boundary"},
    )
    segments = _request_json(request, timeout=90)["segments"]
    check_speech([s["text"] for s in segments])
    assert any(s.get("words") for s in segments)
    return {"rest_segments": len(segments)}


def check_stream() -> dict:
    from websockets.sync.client import connect

    with (
        wave.open(str(FIXTURE), "rb") as audio,
        connect("ws://127.0.0.1:8000/stream", proxy=None, close_timeout=5) as socket,
    ):
        assert (audio.getframerate(), audio.getnchannels(), audio.getsampwidth()) == (16_000, 1, 2)
        socket.send(json.dumps({"type": "START_SESSION"}))
        started = json.loads(socket.recv(timeout=20))
        assert started["type"].upper() == "SESSION_STARTED"
        previous = started["event_id"]
        sequence = 0
        while data := audio.readframes(8_000):
            sequence += 1
            socket.send(
                json.dumps(
                    {
                        "type": "AUDIO_CHUNK",
                        "sequence": sequence,
                        "data": base64.b64encode(data).decode("ascii"),
                    }
                )
            )
        socket.send(json.dumps({"type": "END_SESSION"}))
        finals = []
        for _ in range(128):
            event = json.loads(socket.recv(timeout=45))
            assert event["stream_id"] == started["stream_id"] and event["event_id"] > previous
            previous = event["event_id"]
            kind = event["type"].upper()
            if kind == "SESSION_ENDED":
                break
            if kind == "FINALIZED":
                assert event["payload"]["final"] is True
                finals.append(event["payload"]["text"])
            else:
                assert kind == "PARTIAL", kind
        else:
            raise AssertionError("Missing terminal event")
    check_speech(finals)
    return {"ws_finalized": len(finals), "ws_last_event": previous}


def main() -> None:
    result = identity()
    variant = sys.argv[1]
    if variant in {"cpu", "api-full", "gpu"}:
        import torch
        import torchaudio

        assert (torch.version.cuda is not None) == (variant == "gpu")
        result.update(torch=torch.__version__, torchaudio=torchaudio.__version__)
    if variant.startswith("gpu"):
        import ctypes

        for name in ["libcudnn.so.9", "libcublas.so.12"]:
            ctypes.CDLL(name)
        result["cuda_libraries_loaded"] = True
    elif variant.startswith("api"):
        result.update(check_rest(result["version"]))
        result.update(check_stream())
    else:
        result.update(check_batch())
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
