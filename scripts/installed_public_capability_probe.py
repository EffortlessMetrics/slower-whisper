#!/usr/bin/env python3
"""First use of a single installed product profile. Run with Python -I outside the checkout."""

from __future__ import annotations

import argparse
import asyncio
import io
import os
import subprocess
import sys
import warnings
import wave
from importlib.metadata import version
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch


def _wav_bytes(*, frames: int = 16000) -> bytes:
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(16_000)
        wav.writeframes(bytes(2 * frames))
    return buffer.getvalue()


class Silence:
    """Substitute only the model boundary. Read the WAV that actually reached it."""

    def __init__(self):
        self.calls = 0

    def transcribe(self, path, **kwargs):
        with wave.open(path, "rb") as wav:
            assert (wav.getnchannels(), wav.getframerate(), wav.getnframes()) == (1, 16000, 16000)
            assert not any(wav.readframes(16000))
        self.calls += 1
        return iter([]), SimpleNamespace(language="en", duration=1.0, duration_after_vad=0.0)


def _config():
    from transcription import TranscriptionConfig

    return TranscriptionConfig(model="tiny", device="cpu", compute_type="int8", language="en")


def _probe_base() -> None:
    from slower_whisper import WhisperModel
    from transcription import transcribe_bytes, transcribe_file
    from transcription.llm_provider import (
        AnthropicProvider,
        LLMConfig,
        LLMProviderDependencyError,
        OpenAIProvider,
    )
    from transcription.semantic_adapter import LocalKeywordAdapter
    from transcription.validation import validate_transcript_json
    from transcription.writers import write_json

    assert LocalKeywordAdapter().health_check().available
    for name, provider in [("openai", OpenAIProvider), ("anthropic", AnthropicProvider)]:
        assert find_spec(name) is None
        try:
            asyncio.run(provider(LLMConfig(provider=name)).complete("system", "user"))
        except LLMProviderDependencyError as exc:
            assert f"[semantic-{name}]" in str(exc)
        else:
            raise AssertionError(f"Missing {name} dependency was not reported")
    for extra in ("torch", "fastapi", "llama_index", "langchain_core"):
        assert find_spec(extra) is None, extra
    path = Path("source.wav").resolve()
    path.write_bytes(_wav_bytes())
    engine = Silence()
    with patch("transcription.asr_engine.WhisperModel", return_value=engine):
        direct = transcribe_file(path, Path("output"), _config())
        memory = transcribe_bytes(path.read_bytes(), _config(), file_name=path.name)
        model = WhisperModel("tiny", device="cpu", local_files_only=True)
        segments, info = model.transcribe(path, language="en", word_timestamps=True)
    assert engine.calls == 3
    assert segments == [] and info.duration == 1 and info.language_probability is None
    for name, transcript in (("file", direct), ("bytes", memory)):
        assert transcript.segments == []
        assert transcript.file_name == path.name
        output = Path(f"{name}.json")
        write_json(transcript, output)
        valid, errors = validate_transcript_json(output)
        assert valid, errors
    console = Path(sys.executable).parent / "slower-whisper"
    subprocess.run([console, "validate", "file.json", "bytes.json"], check=True)
    for program in [console, console.with_name("slower-whisper-dogfood")]:
        subprocess.run([program, "--help"], stdout=subprocess.DEVNULL, check=True)


def _probe_api() -> None:
    from fastapi.testclient import TestClient

    from transcription.asr_engine import TranscriptionEngine
    from transcription.service import create_app
    from transcription.service_runtime import ASRRuntime, RuntimeProfile, RuntimeState

    backend = Silence()
    created = []

    def create_engine(cfg):
        engine = TranscriptionEngine(cfg, backend_factory=lambda *_: backend)
        created.append(engine)
        return engine

    runtime = ASRRuntime(RuntimeProfile.from_config(_config()), engine_factory=create_engine)
    app = create_app(runtime_factory=lambda: runtime)
    with TestClient(app) as client:
        assert client.get("/health/live").status_code == 200
        ready = client.get("/health/ready")
        assert ready.status_code == 200, ready.text
        checks = ready.json()["checks"]
        assert checks["runtime"]["ready"] is True
        assert checks["ffmpeg"]["status"] == checks["resources"]["status"] == "ok"
        response = client.post(
            "/transcribe", files={"audio": ("fixture.wav", _wav_bytes(), "audio/wav")}
        )
        assert response.status_code == 200, response.text
        assert response.json()["segments"] == [] and backend.calls == 1
        config = client.get("/stream/config").json()
        assert config["supported_audio_formats"] == ["pcm_s16le"]
        assert config["optional_live_enrichment"] is False
        with client.websocket_connect("/stream") as socket:
            socket.send_json({"type": "START_SESSION"})
            started = socket.receive_json()
            assert started["type"].upper() == "SESSION_STARTED"
            socket.send_json({"type": "END_SESSION"})
            ended = socket.receive_json()
            assert ended["type"].upper() == "SESSION_ENDED"
            assert started["stream_id"] == ended["stream_id"]
    assert len(created) == 1 and runtime.state is RuntimeState.STOPPED


def _check_outcomes(adapter) -> None:
    from transcription.models import Segment, Transcript
    from transcription.outcomes import LLMOutcomeExtractor

    doc = Transcript("sample.wav", "en", [Segment(0, 0.0, 1.0, "Welcome.")])
    result = LLMOutcomeExtractor(adapter).extract(doc)
    assert result.backend == "llm" and result.outcomes == []


def _probe_cloud(name: str) -> None:
    """Exercise the installed SDK and its HTTP payloads without sending a request."""
    import json

    import httpx

    from transcription.semantic_adapter import ChunkContext, create_adapter

    if name == "openai":
        from openai import AsyncOpenAI as sdk

        target, path = "openai.AsyncOpenAI", "/v1/chat/completions"
    else:
        from anthropic import AsyncAnthropic as sdk

        target, path = "anthropic.AsyncAnthropic", "/v1/messages"

    clients = []
    calls = []
    payloads = [
        '{"topics":["release"],"intent":"statement","sentiment":"neutral","action_items":[],"risk_tags":[]}',
        '{"outcomes":[]}',
    ]

    def respond(request):
        assert request.method == "POST" and request.url.path == path
        body = json.loads(request.content)
        assert body["model"] == ("gpt-4o" if name == "openai" else "claude-sonnet-4-6")
        assert body["messages"][-1]["role"] == "user"
        text = payloads[len(calls)]
        calls.append(body)
        if name == "openai":
            result = {
                "id": "example",
                "object": "chat.completion",
                "created": 1,
                "model": body["model"],
                "choices": [{"index": 0, "message": {"role": "assistant", "content": text}}],
                "usage": {"prompt_tokens": 7, "completion_tokens": 5, "total_tokens": 12},
            }
        else:
            result = {
                "id": "example",
                "type": "message",
                "role": "assistant",
                "model": body["model"],
                "content": [{"type": "text", "text": text}],
                "stop_reason": "end_turn",
                "usage": {"input_tokens": 7, "output_tokens": 5},
            }
        return httpx.Response(200, json=result)

    def new_client(**kwargs):
        http = httpx.AsyncClient(transport=httpx.MockTransport(respond))
        clients.append(http)
        url = "https://provider.invalid" + ("/v1" if name == "openai" else "")
        return sdk(**kwargs, base_url=url, http_client=http)

    with patch(target, side_effect=new_client):
        adapter = create_adapter(name, api_key="unused", max_retries=0)
        annotation = adapter.annotate_chunk(
            "The release artifact is ready.",
            ChunkContext(speaker_id="spk_0", start=0.0, end=2.0),
        )
        assert len(calls) == 1 and clients[0].is_closed
        _check_outcomes(adapter)
        assert len(calls) == len(clients) == 2 and all(c.is_closed for c in clients)
    assert annotation.provider == name
    assert annotation.normalized.topics == ["release"]
    assert type(adapter._provider).__module__ == "transcription.llm_provider"


def _probe_integrations() -> None:
    from pathlib import Path
    from tempfile import TemporaryDirectory

    from langchain_core.documents import Document as LangChainDocument
    from llama_index.core import Document as LlamaIndexDocument

    from transcription.integrations.langchain_loader import SlowerWhisperLoader
    from transcription.integrations.llamaindex_reader import SlowerWhisperReader
    from transcription.models import Chunk, Segment, Transcript, Turn
    from transcription.writers import write_json

    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "sample.json"
        transcript = Transcript(
            file_name="sample.wav",
            language="en",
            segments=[
                Segment(id=0, start=0.0, end=1.0, text="hello", speaker={"id": "spk_0"}),
            ],
            turns=[
                Turn(
                    id="turn_0",
                    speaker_id="spk_0",
                    segment_ids=[0],
                    start=0.0,
                    end=1.0,
                    text="hello",
                    metadata={},
                )
            ],
        )
        write_json(transcript, path)
        langchain_docs = SlowerWhisperLoader(path).load()
        llama_docs = SlowerWhisperReader(path).load_data()
        assert len(langchain_docs) == 1
        assert len(llama_docs) == 1
        assert isinstance(langchain_docs[0], LangChainDocument)
        assert isinstance(llama_docs[0], LlamaIndexDocument)
        assert langchain_docs[0].page_content == "hello"
        assert "hello" in str(llama_docs[0].text)

        transcript.segments.append(Segment(12, 1.0, 2.0, "again"))
        transcript.chunks = [Chunk("saved", 0.0, 2.0, segment_ids=[0, 12])]
        write_json(transcript, path)
        (document,) = SlowerWhisperLoader(path).load()
        (node,) = SlowerWhisperReader(path).load_data()
        assert document.page_content == node.text == "hello again"
        for item in (document, node):
            assert item.metadata["segment_ids"] == [0, 12]
            assert item.metadata["chunk_id"] == "saved"


def _probe_local() -> None:
    import accelerate

    from transcription.local_llm_provider import MockLocalLLMProvider, is_available
    from transcription.semantic_adapter import LocalLLMSemanticAdapter

    assert accelerate.__version__ and is_available()
    adapter = LocalLLMSemanticAdapter()
    assert adapter.model
    local = MockLocalLLMProvider(default_response='{"outcomes":[]}')
    with patch("transcription.local_llm_provider.LocalLLMProvider", return_value=local):
        _check_outcomes(adapter)
    assert local.call_count == 1


def _probe_audio(profile: str) -> None:
    import numpy as np

    from transcription.audio_utils import AudioSegmentExtractor

    audio = Path("fixture.wav")
    audio.write_bytes(_wav_bytes())
    clip, rate = AudioSegmentExtractor(audio).extract_segment(0.25, 0.75)
    assert rate == 16000 and clip.dtype == np.float32 and clip.shape == (8000,)
    assert not np.any(clip)

    full = profile in {"full", "enrich"}
    if full or profile == "diarization":
        from pyannote.audio import Pipeline
        from pyannote.audio.core.io import Audio

        from transcription.diarization import Diarizer, _load_waveform_input, assign_speakers
        from transcription.models import Segment, Transcript

        assert Pipeline.from_pretrained
        # Exercise the installed audio reader before substituting model output.
        samples, sample_rate = Audio()(_load_waveform_input(audio))
        assert sample_rate == 16_000 and samples.shape == (1, 16_000)
        assert not samples.count_nonzero().item()
        os.environ["SLOWER_WHISPER_PYANNOTE_MODE"] = "stub"
        turns = Diarizer(device="cpu", min_speakers=2, max_speakers=2).run(audio)
        assert [turn.speaker_id for turn in turns] == ["SPEAKER_00", "SPEAKER_01"]
        assert turns[0].start == 0.0 < turns[0].end <= turns[1].start < turns[1].end
        assert turns[1].end >= 1.0
        transcript = Transcript(
            file_name=audio.name,
            language="en",
            segments=[
                Segment(id=i, start=t.start, end=t.end, text="test") for i, t in enumerate(turns)
            ],
        )
        assigned = assign_speakers(transcript, turns)
        assert len({s.speaker["id"] for s in assigned.segments}) == 2

    if full or profile == "emotion":
        from transcription.emotion import EMOTION_AVAILABLE, EmotionRecognizer

        assert EMOTION_AVAILABLE
        recognizer = EmotionRecognizer()
        for sr, dtype in [(16000, np.float32), (16000, np.int16), (8000, np.int16)]:
            tone = np.sin(2 * np.pi * 220 * np.arange(sr) / sr)
            samples = (tone * (0.5 if dtype is np.float32 else 3000)).astype(dtype)
            normalized, valid = recognizer._validate_audio(samples, sr)
            assert valid and normalized.dtype == np.float32 and normalized.shape == (16000,)
            assert np.isfinite(normalized).all() and 0.4 < np.abs(normalized).max() <= 1
        assert recognizer._dimensional_model is None
        assert recognizer._categorical_model is None

    if full or profile == "enrich-prosody":
        import parselmouth

        from transcription.prosody import extract_prosody

        assert parselmouth.__version__
        tone = np.sin(2 * np.pi * 220 * np.arange(16000) / 16000).astype(np.float32)
        features = extract_prosody(tone, 16000, "test tone")
        assert 215 < features["pitch"]["mean_hz"] < 225, features
        assert np.isfinite(features["energy"]["db_rms"])


def main() -> None:
    import slower_whisper
    import transcription
    from transcription.build_info import get_package_build_info

    parser = argparse.ArgumentParser()
    parser.add_argument("profile")
    parser.add_argument("--version", required=True)
    parser.add_argument("--commit", required=True)
    parser.add_argument("--build-id", required=True)
    args = parser.parse_args()
    profile = args.profile
    identity = get_package_build_info()
    assert identity.build_id == args.build_id
    assert identity.source_commit == args.commit[:12]
    assert sys.flags.isolated and __debug__
    for module in (slower_whisper, transcription):
        path = Path(module.__file__).resolve()
        assert path.is_relative_to(sys.prefix) and "site-packages" in path.parts, path
        assert module.__version__ == version("slower-whisper") == args.version
    assert find_spec("transcription.historian") is None
    if profile == "base":
        _probe_base()
    elif profile == "api":
        _probe_api()
    elif profile == "integrations":
        # Catch interpreter incompatibilities on first import, before module caching.
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            _probe_integrations()
    elif profile == "semantic-local":
        _probe_local()
    elif profile in ("semantic-openai", "semantic-anthropic"):
        _probe_cloud(profile.removeprefix("semantic-"))
    elif profile in ("emotion", "diarization", "full", "enrich", "enrich-basic", "enrich-prosody"):
        _probe_audio(profile)
    else:
        raise ValueError(f"Unknown profile {profile}")
    print(f"Installed {profile} accepted on Python {sys.version.split()[0]}")


if __name__ == "__main__":
    main()
