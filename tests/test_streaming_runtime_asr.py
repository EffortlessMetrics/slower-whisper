"""Process-runtime adapter contract for incremental PCM ASR."""

from __future__ import annotations

import wave
from pathlib import Path
from types import SimpleNamespace

import pytest

from transcription.config import AsrConfig, TranscriptionConfig
from transcription.exceptions import RuntimeNotReadyError
from transcription.service_runtime import ASRRuntime, RuntimeProfile
from transcription.streaming_runtime_asr import RuntimeIncrementalASRBackend


def pcm(samples: int, value: int = 7) -> bytes:
    return value.to_bytes(2, "little", signed=True) * samples


class RecordingEngine:
    instances = 0

    def __init__(self, cfg: AsrConfig) -> None:
        type(self).instances += 1
        self.cfg = cfg
        self.calls: list[tuple[int, int, int]] = []
        self.close_count = 0
        self.model_load_attempts = [
            {
                "device": cfg.device,
                "compute_type": cfg.compute_type or "unknown",
                "outcome": "selected",
                "reason_code": "ok",
            }
        ]

    def transcribe_file(self, path: Path):
        with wave.open(str(path), "rb") as wav_file:
            self.calls.append(
                (
                    wav_file.getframerate(),
                    wav_file.getnchannels(),
                    wav_file.getnframes(),
                )
            )
        return SimpleNamespace(
            segments=[
                SimpleNamespace(text=" first "),
                SimpleNamespace(text=""),
                SimpleNamespace(text="second"),
            ]
        )

    def close(self) -> None:
        self.close_count += 1


def runtime_profile() -> RuntimeProfile:
    return RuntimeProfile.from_config(
        TranscriptionConfig(
            model="tiny",
            device="cpu",
            compute_type="int8",
            language="en",
            task="transcribe",
            beam_size=3,
            vad_min_silence_ms=400,
            word_timestamps=False,
        )
    )


@pytest.mark.asyncio
async def test_adapter_reuses_process_engine_and_writes_exact_pcm_wav() -> None:
    RecordingEngine.instances = 0
    engines: list[RecordingEngine] = []

    def factory(cfg: AsrConfig) -> RecordingEngine:
        engine = RecordingEngine(cfg)
        engines.append(engine)
        return engine

    runtime = ASRRuntime(runtime_profile(), engine_factory=factory)
    await runtime.start()
    adapter = RuntimeIncrementalASRBackend(runtime)

    first = await adapter.transcribe(
        pcm(160),
        sample_rate=16_000,
        start_sample=0,
        end_sample=160,
    )
    second = await adapter.transcribe(
        pcm(320),
        sample_rate=16_000,
        start_sample=0,
        end_sample=320,
    )

    assert first == second == "first second"
    assert RecordingEngine.instances == 1
    assert engines[0].calls == [(16_000, 1, 160), (16_000, 1, 320)]
    assert runtime.max_observed_inferences == 1

    await runtime.close()
    assert engines[0].close_count == 1


@pytest.mark.asyncio
async def test_adapter_rejects_invalid_pcm_before_runtime_work() -> None:
    engines: list[RecordingEngine] = []

    def factory(cfg: AsrConfig) -> RecordingEngine:
        engine = RecordingEngine(cfg)
        engines.append(engine)
        return engine

    runtime = ASRRuntime(runtime_profile(), engine_factory=factory)
    await runtime.start()
    adapter = RuntimeIncrementalASRBackend(runtime)

    with pytest.raises(TypeError, match="must be bytes"):
        await adapter.transcribe(
            bytearray(pcm(1)),  # type: ignore[arg-type]
            sample_rate=16_000,
            start_sample=0,
            end_sample=1,
        )
    with pytest.raises(ValueError, match="16 kHz"):
        await adapter.transcribe(
            pcm(1),
            sample_rate=8_000,
            start_sample=0,
            end_sample=1,
        )
    with pytest.raises(ValueError, match="complete"):
        await adapter.transcribe(
            b"\x00",
            sample_rate=16_000,
            start_sample=0,
            end_sample=1,
        )
    with pytest.raises(ValueError, match="bounds"):
        await adapter.transcribe(
            pcm(1),
            sample_rate=16_000,
            start_sample=2,
            end_sample=1,
        )
    with pytest.raises(ValueError, match="span"):
        await adapter.transcribe(
            pcm(2),
            sample_rate=16_000,
            start_sample=0,
            end_sample=1,
        )

    assert engines[0].calls == []
    await runtime.close()


@pytest.mark.asyncio
async def test_adapter_fails_typed_when_runtime_is_not_ready() -> None:
    runtime = ASRRuntime(runtime_profile(), engine_factory=RecordingEngine)
    adapter = RuntimeIncrementalASRBackend(runtime)

    with pytest.raises(RuntimeNotReadyError) as exc_info:
        await adapter.transcribe(
            pcm(1),
            sample_rate=16_000,
            start_sample=0,
            end_sample=1,
        )

    assert exc_info.value.context == {"state": "stopped"}


@pytest.mark.asyncio
async def test_runtime_prefers_native_pcm_without_touching_a_temporary_directory(monkeypatch):
    import tempfile
    import threading

    from transcription.asr_engine import TranscriptionEngine

    class NativeModel:
        supports_pcm = True

        def __init__(self):
            self.calls = []

        def transcribe(self, samples, **kwargs):
            import numpy as np

            assert samples.dtype == np.float32
            assert samples.shape == (6,)
            self.calls.append((samples.copy(), kwargs, threading.get_ident()))
            data = [SimpleNamespace(start=0.0, end=0.0003, text="  all samples ")]
            return iter(data), SimpleNamespace(language="en")

    model = NativeModel()
    runtime = ASRRuntime(
        runtime_profile(),
        engine_factory=lambda cfg: TranscriptionEngine(cfg, backend_factory=lambda *args: model),
    )
    await runtime.start()
    adapter = RuntimeIncrementalASRBackend(runtime)
    try:
        # The previous implementation failed before dispatch if the temporary volume was full.
        def no_space(*args, **kwargs):
            raise OSError(28, "No space left on device")

        monkeypatch.setattr(tempfile, "TemporaryDirectory", no_space)
        raw = bytes.fromhex("0080 ffff 0000 0100 0001 ff7f")
        actual = await adapter.transcribe(raw, sample_rate=16000, start_sample=17, end_sample=23)
        assert actual == "all samples"
        [(samples, options, thread)] = model.calls
        assert thread != threading.get_ident()
        assert samples.tolist() == [n / 32768 for n in (-32768, -1, 0, 1, 256, 32767)]
        assert options["language"] == "en"
        assert options["beam_size"] == 3
        assert options["vad_parameters"]["min_silence_duration_ms"] == 400
        assert runtime.max_observed_inferences == 1
    finally:
        await runtime.close()


@pytest.mark.asyncio
async def test_native_pcm_error_is_never_retried_as_a_file():
    from transcription.exceptions import ASRInferenceError

    class BrokenNative(RecordingEngine):
        def transcribe_pcm(self, pcm_s16le, *, sample_rate):
            raise ASRInferenceError("inference failed")

    runtime = ASRRuntime(runtime_profile(), engine_factory=BrokenNative)
    await runtime.start()
    try:
        with pytest.raises(ASRInferenceError, match="inference failed"):
            await RuntimeIncrementalASRBackend(runtime).transcribe(
                pcm(320), sample_rate=16000, start_sample=0, end_sample=320
            )
        assert runtime.engine.calls == []
        assert runtime.status()["active_inferences"] == 0
    finally:
        await runtime.close()
