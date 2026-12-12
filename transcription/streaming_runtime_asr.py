"""Process-runtime backend adapter for revision-aware streaming ASR.

The process-owned engine receives mono PCM on the inference worker. A private
WAV is needed only for compatibility with engines that accept files alone.
"""

from __future__ import annotations

from typing import Any, cast

from .config import TranscriptionConfig, WhisperTask
from .exceptions import ASROutputError, RuntimeNotReadyError
from .models import Transcript
from .service_runtime import ASRRuntime
from .streaming_pcm import temporary_pcm_wav


class RuntimeIncrementalASRBackend:
    """Adapt the process-owned engine to the incremental PCM backend port."""

    def __init__(self, runtime: ASRRuntime) -> None:
        self.runtime = runtime
        profile = runtime.profile
        self._runtime_config = TranscriptionConfig(
            model=profile.model,
            device=profile.device,
            compute_type=profile.compute_type,
            language=profile.language,
            task=cast(WhisperTask, profile.task),
            beam_size=profile.beam_size,
            vad_min_silence_ms=profile.vad_min_silence_ms,
            word_timestamps=profile.word_timestamps,
            skip_existing_json=False,
        )

    async def transcribe(
        self,
        pcm_s16le: bytes,
        *,
        sample_rate: int,
        start_sample: int,
        end_sample: int,
    ) -> str:
        """Transcribe one active-prefix snapshot through the owned runtime."""
        if not isinstance(pcm_s16le, bytes):
            raise TypeError("pcm_s16le must be bytes")
        if sample_rate != 16_000:
            raise ValueError("runtime incremental ASR requires a 16 kHz sample rate")
        if len(pcm_s16le) % 2 != 0:
            raise ValueError("pcm_s16le must contain complete 16-bit samples")
        if start_sample < 0 or end_sample < start_sample:
            raise ValueError("incremental sample bounds are invalid")
        sample_count = len(pcm_s16le) // 2
        if end_sample - start_sample != sample_count:
            raise ValueError("incremental sample span does not match the PCM payload")
        if not self.runtime.ready:
            raise RuntimeNotReadyError(
                "The process-owned ASR runtime is not ready",
                context={"state": self.runtime.state.value},
            )

        transcript = await self.runtime.run_inference(
            lambda engine: _transcribe_pcm(engine, pcm_s16le, sample_rate),
            config=self._runtime_config,
        )
        return _transcript_text(transcript)


def _transcribe_pcm(engine: Any, pcm_s16le: bytes, sample_rate: int) -> Transcript:
    native = getattr(engine, "transcribe_pcm", None)
    if callable(native):
        return cast(Transcript, native(pcm_s16le, sample_rate=sample_rate))

    # Select this path by capability only. Never retry a failed model call.
    with temporary_pcm_wav(pcm_s16le, sample_rate) as path:
        return cast(Transcript, engine.transcribe_file(path))


def _transcript_text(transcript: Transcript) -> str:
    parts: list[str] = []
    for segment in transcript.segments:
        text = segment.text
        if not isinstance(text, str):
            raise ASROutputError(
                "Incremental ASR transcript segment text is invalid",
                context={"violation": "segment_text_not_string"},
            )
        normalized = text.strip()
        if normalized:
            parts.append(normalized)
    return " ".join(parts)
