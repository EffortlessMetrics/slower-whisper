"""Compatibility adapter for direct chunked transcription.

The adapter buffers one PCM window, tests recent audio for silence and
projects model segments onto a sample clock. The public WebSocket route
uses the revision-aware controller in streaming_revision_controller.
"""

from __future__ import annotations

import asyncio
import logging
import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

from .streaming import StreamChunk
from .streaming_pcm import pcm_s16le_to_float32, temporary_pcm_wav

if TYPE_CHECKING:
    from .asr_engine import WhisperModelProtocol

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class StreamingASRConfig:
    """Configuration for StreamingASRAdapter.

    Attributes:
        min_chunk_duration_sec: Minimum audio duration before attempting transcription.
            Shorter values increase responsiveness but may produce less accurate results.
        max_chunk_duration_sec: Maximum audio duration before forcing transcription.
            Ensures latency doesn't grow unbounded during continuous speech.
        sample_rate: Expected audio sample rate in Hz. Must be 16000 for Whisper.
        vad_energy_threshold: RMS energy threshold for speech detection (0.0-1.0).
            Values below this are considered silence.
        vad_silence_duration_sec: Duration of silence needed to finalize a segment.
        language: Optional language code for transcription.
        beam_size: Beam size for decoding (higher = more accurate but slower).
    """

    min_chunk_duration_sec: float = 1.0
    max_chunk_duration_sec: float = 30.0
    sample_rate: int = 16000
    vad_energy_threshold: float = 0.01
    vad_silence_duration_sec: float = 0.8
    language: str | None = None
    beam_size: int = 5


@dataclass
class TranscriptionSegment:
    """Internal representation of a transcribed segment.

    Used to track partial and finalized transcription results
    before conversion to StreamChunk.
    """

    start: float  # Seconds relative to the decoded window
    end: float
    text: str
    is_final: bool = False


class StreamingASRAdapter:
    """Adapts batch faster-whisper for streaming use via VAD-triggered chunked transcription.

    This adapter enables real-time transcription by:
    1. Buffering at most one pending PCM window
    2. Using energy-based VAD to detect speech boundaries
    3. Transcribing complete speech segments using faster-whisper
    4. Returning results as StreamChunk objects compatible with StreamingSession

    The adapter maintains internal state across audio chunks, enabling it to
    detect speech segments that span multiple `ingest_audio` calls.

    Example:
        >>> adapter = StreamingASRAdapter(model, config)
        >>> for pcm_bytes in audio_stream:
        ...     chunks = await adapter.ingest_audio(pcm_bytes)
        ...     for chunk in chunks:
        ...         print(f"[{chunk['start']:.2f}-{chunk['end']:.2f}] {chunk['text']}")
        >>> final_chunks = await adapter.flush()  # End-of-stream

    Thread Safety:
        This class is NOT thread-safe. Each WebSocket session should have
        its own adapter instance.
    """

    def __init__(
        self,
        model: WhisperModelProtocol,
        config: StreamingASRConfig | None = None,
    ) -> None:
        """Initialize the streaming ASR adapter.

        Args:
            model: A faster-whisper model instance (WhisperModel or compatible).
                   Must implement the transcribe() method accepting numpy arrays.
            config: Configuration for streaming behavior. Defaults to StreamingASRConfig().
        """
        self.model = model
        self.config = config or StreamingASRConfig()

        self._samples_per_sec = self.config.sample_rate
        if self._samples_per_sec != 16_000:
            raise ValueError("StreamingASRAdapter requires 16 kHz PCM")
        for field in ("min_chunk_duration_sec", "vad_silence_duration_sec"):
            value = getattr(self.config, field)
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{field} must be finite and nonnegative")
        if not 0.0 <= self.config.vad_energy_threshold <= 1.0:
            raise ValueError("vad_energy_threshold must be finite and within [0, 1]")
        max_samples = self.config.max_chunk_duration_sec * self._samples_per_sec
        if not math.isfinite(max_samples) or max_samples < 1:
            raise ValueError("max_chunk_duration_sec must cover a finite, positive sample count")
        self._max_samples = int(max_samples)
        self._pending_pcm = bytearray()
        self._consumed_samples = 0

        logger.debug(
            "StreamingASRAdapter initialized: config=%s",
            self.config,
        )

    def _pcm_bytes_to_float32(self, pcm_bytes: bytes | bytearray) -> np.ndarray:
        """Convert PCM S16LE bytes to float32 numpy array.

        Args:
            pcm_bytes: Raw PCM audio in signed 16-bit little-endian format.

        Returns:
            Numpy float32 array with values normalized to [-1.0, 1.0].
        """
        return pcm_s16le_to_float32(pcm_bytes)

    def _calculate_energy(self, audio: np.ndarray) -> float:
        """Calculate RMS energy of audio segment.

        Args:
            audio: Float32 audio array.

        Returns:
            RMS energy value (0.0-1.0 for normalized audio).
        """
        if len(audio) == 0:
            return 0.0
        return float(np.sqrt(np.mean(audio**2)))

    def _detect_speech_frames(self, audio: np.ndarray, frame_size_ms: int = 30) -> list[bool]:
        """Detect speech in audio using frame-wise energy analysis.

        Args:
            audio: Float32 audio array.
            frame_size_ms: Frame size in milliseconds for energy calculation.

        Returns:
            List of booleans indicating speech presence for each frame.
        """
        frame_size = int(self.config.sample_rate * frame_size_ms / 1000)
        if frame_size <= 0:
            raise ValueError("frame_size_ms must cover at least one sample")
        num_frames = len(audio) // frame_size
        if not num_frames:
            return []
        frames = audio[: num_frames * frame_size].reshape(num_frames, frame_size)
        energies = np.sqrt(np.mean(np.square(frames), axis=1))
        # The old scalar test compared a Python float. A float32 comparison
        # can round a threshold just below an observed RMS up to equality.
        decisions: list[bool] = (
            energies.astype(np.float64) > self.config.vad_energy_threshold
        ).tolist()
        return decisions

    def _process_vad(self, audio: np.ndarray) -> tuple[np.ndarray | None, bool]:
        """Select the part to decode and whether to retire the entire window."""
        if len(audio) >= self._max_samples:
            return audio, True
        if len(audio) < self.config.min_chunk_duration_sec * self._samples_per_sec:
            return None, False

        silence = int(self.config.vad_silence_duration_sec * self._samples_per_sec)
        if 0 < silence <= len(audio):
            recent = audio[-silence:]
            frame_ms = 30
            decisions = self._detect_speech_frames(recent, frame_ms)
            frame_samples = self._samples_per_sec * frame_ms // 1000
            tail = recent[len(decisions) * frame_samples :]
            # A non-integral number of frames (e.g. 800 ms) can end in
            # speech. Only trim the interval if every sample was examined.
            if (
                not any(decisions)
                and self._calculate_energy(tail) <= self.config.vad_energy_threshold
            ):
                return (audio[:-silence] if len(audio) > silence else None), True

        return audio, False

    async def _transcribe_audio(
        self,
        audio: np.ndarray,
    ) -> list[TranscriptionSegment]:
        """Transcribe audio using faster-whisper model.

        This method runs the blocking transcription in a thread pool to avoid
        blocking the asyncio event loop.

        Args:
            audio: Float32 audio array (16kHz mono).

        Returns:
            List of TranscriptionSegment objects.
        """
        if len(audio) == 0:
            return []

        def _sync_transcribe() -> list[TranscriptionSegment]:
            """Synchronous transcription worker."""
            try:
                # Build kwargs for transcribe
                kwargs: dict[str, Any] = {
                    "beam_size": self.config.beam_size,
                }
                if self.config.language:
                    kwargs["language"] = self.config.language

                # Check if model supports numpy array input
                # Some older versions or mocks may not
                # Note: faster-whisper accepts str | BinaryIO | np.ndarray but our
                # WhisperModelProtocol only declares str for compatibility with
                # the batch transcription path.
                try:
                    # Cast to Any to bypass the Protocol's str-only signature
                    # faster-whisper actually accepts numpy arrays
                    audio_input: Any = audio
                    segments_iter, _info = self.model.transcribe(audio_input, **kwargs)
                except TypeError:
                    # Fall back to temp file approach
                    logger.debug("Model doesn't accept numpy array, using temp file")
                    return self._transcribe_via_tempfile(audio, kwargs)

                # Collect segments
                segments: list[TranscriptionSegment] = []
                for seg in segments_iter:
                    text = getattr(seg, "text", "").strip()
                    if text:
                        segments.append(
                            TranscriptionSegment(
                                start=float(getattr(seg, "start", 0.0)),
                                end=float(getattr(seg, "end", 0.0)),
                                text=text,
                            )
                        )

                return segments

            except Exception as e:
                logger.warning("Transcription failed: %s", e)
                return []

        # Run in thread pool to avoid blocking event loop
        return await asyncio.to_thread(_sync_transcribe)

    def _transcribe_via_tempfile(
        self,
        audio: np.ndarray,
        kwargs: dict[str, Any],
    ) -> list[TranscriptionSegment]:
        """Transcribe audio by writing to a temporary WAV file.

        Fallback method when model doesn't support numpy array input.

        Args:
            audio: Float32 audio array.
            kwargs: Additional transcribe kwargs.

        Returns:
            List of TranscriptionSegment objects.
        """
        # PCM decoded with 1/32768 round-trips exactly, including -32768.
        pcm = (audio * 32768.0).clip(-32768, 32767).astype("<i2").tobytes()
        with temporary_pcm_wav(pcm, self._samples_per_sec) as tmp_path:
            # Transcribe from file
            segments_iter, _info = self.model.transcribe(str(tmp_path), **kwargs)

            segments: list[TranscriptionSegment] = []
            for seg in segments_iter:
                text = getattr(seg, "text", "").strip()
                if text:
                    segments.append(
                        TranscriptionSegment(
                            start=float(getattr(seg, "start", 0.0)),
                            end=float(getattr(seg, "end", 0.0)),
                            text=text,
                        )
                    )

            return segments

    async def _decode_pending(self, *, flush: bool = False) -> list[StreamChunk]:
        """Project one window onto the original sample clock, including skipped silence."""
        sample_count = len(self._pending_pcm) // 2
        if not sample_count:
            return []
        if not flush and sample_count < min(
            self._max_samples, self.config.min_chunk_duration_sec * self._samples_per_sec
        ):
            return []
        samples = self._pcm_bytes_to_float32(self._pending_pcm)
        audio, final = (samples, True) if flush else self._process_vad(samples)
        start = self._consumed_samples / self._samples_per_sec
        segments = await self._transcribe_audio(audio) if audio is not None else []

        if final:
            self._consumed_samples += sample_count
            self._pending_pcm.clear()

        return [
            {
                "start": start + segment.start,
                "end": start + segment.end,
                "text": segment.text,
                "speaker_id": None,
            }
            for segment in segments
        ]

    async def ingest_audio(self, pcm_bytes: bytes) -> list[StreamChunk]:
        """Ingest complete 16 kHz mono S16LE samples and return absolute-time chunks.

        A single call can cross multiple maximum windows. A partial decode
        keeps the current window and its original time offset until finalized.
        """
        if len(pcm_bytes) % 2:
            raise ValueError("PCM must contain complete 16-bit samples")
        remaining = memoryview(pcm_bytes)
        chunks: list[StreamChunk] = []
        while remaining:
            take = min(len(remaining), self._max_samples * 2 - len(self._pending_pcm))
            self._pending_pcm.extend(remaining[:take])
            remaining = remaining[take:]
            chunks.extend(await self._decode_pending())
        return chunks

    async def flush(self) -> list[StreamChunk]:
        """Decode the remaining samples once, even for a short final window."""
        return await self._decode_pending(flush=True)

    def reset(self) -> None:
        """Clear pending audio and restart the sample clock for a new stream."""
        self._pending_pcm.clear()
        self._consumed_samples = 0

    @property
    def buffer_duration_sec(self) -> float:
        """Cumulative audio received since reset, including finalized windows."""
        return (self._consumed_samples + len(self._pending_pcm) // 2) / self._samples_per_sec

    @property
    def pending_duration_sec(self) -> float:
        """Duration of the audio still retained in memory."""
        return len(self._pending_pcm) / (2 * self._samples_per_sec)


__all__ = [
    "StreamingASRAdapter",
    "StreamingASRConfig",
]
