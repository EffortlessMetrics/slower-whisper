"""Adapt an already loaded, caller-owned model to direct and incremental ASR."""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING, Any

from .asr_output import parse_asr_result
from .exceptions import ASRInferenceError, ASROutputError
from .models import Segment
from .streaming_pcm import pcm_s16le_to_float32, temporary_pcm_wav

if TYPE_CHECKING:
    import numpy as np

    from .asr_engine import WhisperModelProtocol


class StreamingModel:
    """Use the caller's decoder settings without loading or taking ownership of the model."""

    def __init__(
        self, model: WhisperModelProtocol, *, beam_size: int, language: str | None
    ) -> None:
        self.model = model
        self.options: dict[str, Any] = {"beam_size": beam_size}
        if language:
            self.options["language"] = language

    def _decode(self, audio: np.ndarray) -> list[Segment]:
        """Consume lazy output within the lifetime of any compatibility file."""
        try:
            supports_pcm = getattr(self.model, "supports_pcm", None)
            if supports_pcm is not False:
                try:
                    source: Any = audio
                    result = self.model.transcribe(source, **self.options)
                except TypeError as error:
                    # Older file-only adapters do not advertise their input type.
                    # Only retry an explicit path rejection, never a model failure.
                    if supports_pcm is True or not str(error).lower().startswith(
                        ("expected str, bytes or os.pathlike", "expected a file path")
                    ):
                        raise
                else:
                    return parse_asr_result(result)[0]

            # Recover the exact S16LE input, including negative full scale.
            pcm = (audio * 32768.0).clip(-32768, 32767).astype("<i2").tobytes()
            with temporary_pcm_wav(pcm, 16_000) as path:
                return parse_asr_result(self.model.transcribe(str(path), **self.options))[0]
        except (ASRInferenceError, ASROutputError):
            raise
        except Exception as exc:
            raise ASRInferenceError(
                "ASR inference failed", context={"phase": "transcribe"}
            ) from exc

    async def decode(self, audio: np.ndarray) -> list[Segment]:
        return await asyncio.to_thread(self._decode, audio)

    async def transcribe(
        self,
        pcm_s16le: bytes,
        *,
        sample_rate: int,
        start_sample: int,
        end_sample: int,
    ) -> str:
        """Decode one active prefix from the incremental ASR session."""
        if (
            sample_rate != 16_000
            or start_sample < 0
            or (end_sample - start_sample) * 2 != len(pcm_s16le)
        ):
            raise ValueError("Invalid incremental PCM span or sample rate")
        segments = await self.decode(pcm_s16le_to_float32(pcm_s16le))
        return " ".join(segment.text for segment in segments if segment.text)
