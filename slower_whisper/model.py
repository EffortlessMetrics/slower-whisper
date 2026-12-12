"""Migration wrapper for the documented faster-whisper subset.

Model loading and transcript validation are owned by the shared ASR engine.
Per-call decoding controls never modify its persistent configuration.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Iterable
from pathlib import Path
from threading import Lock
from typing import TYPE_CHECKING, Any, BinaryIO

from ._inputs import audio_path
from .compat import LanguageResult, Segment, TranscriptionInfo, detection_result

if TYPE_CHECKING:
    from transcription.models import Transcript

logger = logging.getLogger(__name__)

# Type alias for audio input (matches faster-whisper)
# Using Any for numpy array to avoid requiring numpy at import time
AudioInput = str | Path | BinaryIO | Any  # Any covers np.ndarray


class WhisperModel:
    """Transcribe with a familiar subset of faster-whisper's Python API.

    This wrapper returns an eager segment list. See docs/FASTER_WHISPER_MIGRATION.md
    for supported model names, options and result differences.

    After calling transcribe(), the enriched Transcript is available via
    the `last_transcript` property for access to slower-whisper features
    like speaker diarization, turns, and audio enrichment.

    Args:
        model_size_or_path: A supported model name. Custom directories and Hub identifiers are unsupported.
        device: Device to use ("auto", "cpu", "cuda"). Default: "auto".
        compute_type: Compute type for inference. Default: "default" (auto-select).
        device_index: GPU device index(es) for multi-GPU. Default: 0.
        cpu_threads: Number of CPU threads. Default: 0 (auto).
        num_workers: Number of transcription workers. Default: 1.
        download_root: Custom download directory for models.
        local_files_only: Only use local model files. Default: False.

    Example:
        >>> model = WhisperModel("base", device="cpu")
        >>> segments, info = model.transcribe("audio.wav")
        >>> print(f"Language: {info.language}")
        >>> for seg in segments:
        ...     print(f"[{seg.start:.2f}s] {seg.text}")
    """

    def __init__(
        self,
        model_size_or_path: str = "base",
        device: str = "auto",
        compute_type: str = "default",
        device_index: int | list[int] = 0,
        cpu_threads: int = 0,
        num_workers: int = 1,
        download_root: str | None = None,
        local_files_only: bool = False,
    ) -> None:
        from transcription.config_validation import validate_compute_type, validate_model_name

        if device not in {"auto", "cpu", "cuda"}:
            raise ValueError("Invalid device. Expected auto, cpu or cuda")
        indices = device_index if isinstance(device_index, list) else [device_index]
        if not indices or any(type(index) is not int or index < 0 for index in indices):
            raise ValueError("device_index must be a nonnegative integer or list of indices")
        if type(cpu_threads) is not int or cpu_threads < 0:
            raise ValueError("cpu_threads must be a nonnegative integer")
        if type(num_workers) is not int or num_workers < 1:
            raise ValueError("num_workers must be a positive integer")
        if type(local_files_only) is not bool:
            raise ValueError("local_files_only must be a boolean")
        if download_root is not None and (
            not isinstance(download_root, str | Path) or not str(download_root).strip()
        ):
            raise ValueError("download_root must be a nonempty path")
        self._model_size_or_path = validate_model_name(model_size_or_path)
        self._device = device
        self._compute_type = (
            compute_type
            if compute_type in ("default", "auto")
            else validate_compute_type(compute_type) or "default"
        )
        self._device_index = list(indices) if isinstance(device_index, list) else device_index
        self._cpu_threads = cpu_threads
        self._num_workers = num_workers
        self._download_root = download_root
        self._local_files_only = local_files_only

        # Lazy initialization - engine is created on first transcribe call
        self._engine: Any = None
        self._last_transcript: Transcript | None = None

        self._load_lock = Lock()
        self._language_cache: dict[tuple[Any, ...], LanguageResult] = {}
        self._cache_lock = Lock()

    def _ensure_engine(self) -> Any:
        """Create one engine even if the first callers arrive concurrently."""
        with self._load_lock:
            if self._engine is not None:
                return self._engine
            from transcription.asr_engine import TranscriptionEngine, WhisperLoadOptions
            from transcription.device import resolve_device
            from transcription.legacy_config import AsrConfig

            resolved = resolve_device(self._device)  # type: ignore[arg-type]
            compute_type = self._compute_type
            if compute_type in {"default", "auto"}:
                compute_type = resolved.compute_type
            if resolved.device == "cpu" and compute_type in ("float16", "int8_float16"):
                logger.warning("Coercing %s to int8 for CPU inference", compute_type)
                compute_type = "int8"
            config = AsrConfig(
                model_name=self._model_size_or_path,
                device=resolved.device,
                compute_type=compute_type,
            )
            load = WhisperLoadOptions(
                device_index=self._device_index,
                cpu_threads=self._cpu_threads,
                num_workers=self._num_workers,
                download_root=Path(self._download_root).expanduser()
                if self._download_root
                else None,
                local_files_only=self._local_files_only,
            )
            self._engine = TranscriptionEngine(config, load_options=load)
            return self._engine

    @property
    def last_transcript(self) -> Transcript | None:
        """Access the last transcription result as a slower-whisper Transcript.

        This provides access to slower-whisper's enriched features like:
        - Speaker diarization (transcript.speakers, transcript.turns)
        - Audio enrichment (segment.audio_state)
        - Conversation analysis (transcript.chunks, transcript.speaker_stats)

        Returns:
            The Transcript from the last transcribe() call, or None if no
            transcription has been performed yet.

        Example:
            >>> segments, info = model.transcribe("audio.wav")
            >>> transcript = model.last_transcript
            >>> if transcript.turns:
            ...     for turn in transcript.turns:
            ...         print(f"Speaker {turn.speaker_id}: {turn.text}")
        """
        return self._last_transcript

    def transcribe(
        self,
        audio: AudioInput,
        language: str | None = None,
        task: str = "transcribe",
        beam_size: int = 5,
        best_of: int = 5,
        patience: float = 1.0,
        length_penalty: float = 1.0,
        repetition_penalty: float = 1.0,
        no_repeat_ngram_size: int = 0,
        temperature: float | list[float] | tuple[float, ...] = (
            0.0,
            0.2,
            0.4,
            0.6,
            0.8,
            1.0,
        ),
        compression_ratio_threshold: float | None = 2.4,
        log_prob_threshold: float | None = -1.0,
        no_speech_threshold: float | None = 0.6,
        condition_on_previous_text: bool = True,
        prompt_reset_on_temperature: float = 0.5,
        initial_prompt: str | Iterable[int] | None = None,
        prefix: str | None = None,
        suppress_blank: bool = True,
        suppress_tokens: list[int] | None = None,
        without_timestamps: bool = False,
        max_initial_timestamp: float = 1.0,
        word_timestamps: bool = False,
        prepend_punctuations: str = '"\'"¿([{-',
        append_punctuations: str = '"\'.。,，!！?？:：")]}、',
        multilingual: bool = False,
        vad_filter: bool = True,
        vad_parameters: dict[str, Any] | None = None,
        max_new_tokens: int | None = None,
        chunk_length: int | None = None,
        clip_timestamps: str | list[float] = "0",
        hallucination_silence_threshold: float | None = None,
        hotwords: str | None = None,
        language_detection_threshold: float = 0.5,
        language_detection_segments: int = 1,
        log_progress: bool = False,
        # slower-whisper extensions (ignored by faster-whisper code)
        diarize: bool = False,
        enrich: bool = False,
        sample_rate: int | None = None,
    ) -> tuple[list[Segment], TranscriptionInfo]:
        """Return a materialized segment list and per-call measurements.

        The provider receives decoding parameters by keyword, including VAD,
        prompt and timestamp options. Use sample_rate only with a mono sample
        array. Optional audio postprocessing remains best effort.
        """
        if task not in ("transcribe", "translate"):
            raise ValueError("task must be transcribe or translate")
        if type(beam_size) is not int or beam_size < 1:
            raise ValueError("beam_size must be a positive integer")
        if type(vad_filter) is not bool or type(word_timestamps) is not bool:
            raise ValueError("vad_filter and word_timestamps must be booleans")
        if vad_parameters is not None and not isinstance(vad_parameters, dict):
            raise TypeError("vad_parameters must be a dictionary")
        if not vad_filter and vad_parameters is not None:
            raise ValueError("vad_parameters requires vad_filter=True")
        if vad_filter and clip_timestamps != "0":
            raise ValueError("clip_timestamps requires vad_filter=False")
        if type(language_detection_segments) is not int or language_detection_segments < 1:
            raise ValueError("language_detection_segments must be positive")
        if language_detection_threshold is None or not 0 <= language_detection_threshold <= 1:
            raise ValueError("language_detection_threshold must be in [0, 1]")
        if prefix and hotwords:
            raise ValueError("Use prefix or hotwords individually")
        if type(diarize) is not bool or type(enrich) is not bool:
            raise ValueError("diarize and enrich must be booleans")
        vad = {"min_silence_duration_ms": 500, **(vad_parameters or {})} if vad_filter else None
        options = {
            "language": language,
            "task": task,
            "beam_size": beam_size,
            "best_of": best_of,
            "patience": patience,
            "length_penalty": length_penalty,
            "repetition_penalty": repetition_penalty,
            "no_repeat_ngram_size": no_repeat_ngram_size,
            "temperature": tuple(temperature) if isinstance(temperature, list) else temperature,
            "compression_ratio_threshold": compression_ratio_threshold,
            "log_prob_threshold": log_prob_threshold,
            "no_speech_threshold": no_speech_threshold,
            "condition_on_previous_text": condition_on_previous_text,
            "prompt_reset_on_temperature": prompt_reset_on_temperature,
            "initial_prompt": (
                list(initial_prompt)
                if initial_prompt is not None and not isinstance(initial_prompt, str)
                else initial_prompt
            ),
            "prefix": prefix,
            "suppress_blank": suppress_blank,
            "suppress_tokens": list(suppress_tokens) if suppress_tokens is not None else [-1],
            "without_timestamps": without_timestamps,
            "max_initial_timestamp": max_initial_timestamp,
            "word_timestamps": word_timestamps,
            "prepend_punctuations": prepend_punctuations,
            "append_punctuations": append_punctuations,
            "multilingual": multilingual,
            "vad_filter": vad_filter,
            "vad_parameters": vad,
            "max_new_tokens": max_new_tokens,
            "chunk_length": chunk_length,
            "clip_timestamps": list(clip_timestamps)
            if isinstance(clip_timestamps, list)
            else clip_timestamps,
            "hallucination_silence_threshold": hallucination_silence_threshold,
            "hotwords": hotwords,
            "language_detection_threshold": language_detection_threshold,
            "language_detection_segments": language_detection_segments,
            "log_progress": log_progress,
        }
        with audio_path(audio, sample_rate) as path:
            engine = self._ensure_engine()
            transcript = engine.transcribe_file(path, decoding_options=options)
            if diarize:
                transcript = self._apply_diarization(transcript, path)
            if enrich:
                transcript = self._apply_enrichment(transcript, path)
            segments = [Segment.from_internal(seg) for seg in transcript.segments]
            info = TranscriptionInfo.from_transcript(
                transcript, transcription_options=options, vad_options=vad
            )
            self._last_transcript = transcript
            return segments, info

    def _apply_diarization(self, transcript: Transcript, audio_path: Path) -> Transcript:
        """Apply speaker diarization to the transcript."""
        try:
            from transcription.diarization import Diarizer, assign_speakers
        except ImportError as e:
            logger.warning(
                "Diarization requested but pyannote.audio not available: %s. "
                "Install with: pip install slower-whisper[diarization]",
                e,
            )
            return transcript

        try:
            # Run diarization to get speaker turns
            diarizer = Diarizer()
            speaker_turns = diarizer.run(audio_path)

            # Assign speakers to transcript segments
            return assign_speakers(transcript, speaker_turns)
        except Exception as e:
            logger.warning("Diarization failed: %s", e, exc_info=True)
            return transcript

    def _apply_enrichment(self, transcript: Transcript, audio_path: Path) -> Transcript:
        """Apply audio enrichment to the transcript."""
        try:
            from transcription.api import enrich_transcript
            from transcription.enrichment_config import EnrichmentConfig
        except ImportError as e:
            logger.warning(
                "Enrichment requested but dependencies not available: %s. "
                "Install with: pip install slower-whisper[enrich-basic]",
                e,
            )
            return transcript

        try:
            config = EnrichmentConfig(device="cpu")  # Safe default
            return enrich_transcript(transcript, audio_path, config)
        except Exception as e:
            logger.warning("Enrichment failed: %s", e, exc_info=True)
            return transcript

    @property
    def model(self) -> Any:
        """Access the underlying faster-whisper model (for advanced use)."""
        engine = self._ensure_engine()
        return engine.model

    @property
    def device(self) -> str:
        """The device being used for inference."""
        if self._engine is not None:
            return str(self._engine.cfg.device)
        return self._device

    @property
    def compute_type(self) -> str:
        """The compute type being used for inference."""
        if self._engine is not None:
            return str(self._engine.cfg.compute_type or "unknown")
        return self._compute_type

    @property
    def supported_languages(self) -> list[str]:
        """Languages supported by the model.

        Returns a list of ISO 639-1 language codes supported by the loaded model.
        For multilingual models, this includes all ~100 languages Whisper supports.
        For English-only models (on backends that support them), this returns ["en"].

        Returns:
            List of supported language codes (e.g., ["en", "es", "fr", ...]).

        Example:
            >>> model = WhisperModel("base")
            >>> print(model.supported_languages[:5])
            ['en', 'zh', 'de', 'es', 'ru']
        """
        engine = self._ensure_engine()
        underlying = engine.model

        # Check if the underlying model has supported_languages
        if hasattr(underlying, "supported_languages"):
            return list(underlying.supported_languages)

        # Fallback: check if model is multilingual
        if hasattr(underlying, "model") and hasattr(underlying.model, "is_multilingual"):
            if underlying.model.is_multilingual:
                # Return common Whisper languages
                return list(_WHISPER_LANGUAGE_CODES)
            return ["en"]

        # Default fallback: assume multilingual
        return list(_WHISPER_LANGUAGE_CODES)

    def detect_language(
        self,
        audio: AudioInput,
        vad_filter: bool = False,
        vad_parameters: dict[str, Any] | None = None,
        language_detection_segments: int = 1,
        language_detection_threshold: float = 0.5,
        sample_rate: int | None = None,
    ) -> LanguageResult:
        """Return language, optional measured probability and optional score list.

        The cache is scoped to this model, the input file identity and the
        detection controls. File-like and array inputs are never cached.
        """
        if not vad_filter and vad_parameters is not None:
            raise ValueError("vad_parameters requires vad_filter=True")
        if type(language_detection_segments) is not int or language_detection_segments < 1:
            raise ValueError("language_detection_segments must be positive")
        if type(vad_filter) is not bool:
            raise ValueError("vad_filter must be a boolean")
        if vad_parameters is not None and not isinstance(vad_parameters, dict):
            raise TypeError("vad_parameters must be a dictionary")
        if not 0 <= language_detection_threshold <= 1:
            raise ValueError("language_detection_threshold must be in [0, 1]")
        options = {
            "vad_filter": vad_filter,
            "vad_parameters": dict(vad_parameters) if vad_parameters is not None else None,
            "language_detection_segments": language_detection_segments,
            "language_detection_threshold": language_detection_threshold,
        }
        with audio_path(audio, sample_rate) as path:
            key = None
            if isinstance(audio, str | Path):
                stat = path.stat()
                key = (
                    path.resolve(),
                    stat.st_dev,
                    stat.st_ino,
                    stat.st_size,
                    stat.st_mtime_ns,
                    stat.st_ctime_ns,
                    json.dumps(options, sort_keys=True, allow_nan=False),
                )
                with self._cache_lock:
                    cached = self._language_cache.get(key)
                if cached is not None:
                    return self._copy_detection(cached)
            engine = self._ensure_engine()
            detect = getattr(engine.model, "detect_language", None)
            result: LanguageResult
            if callable(detect):
                from faster_whisper.audio import decode_audio

                result = detection_result(detect(audio=decode_audio(str(path)), **options))
            else:
                transcript = engine.transcribe_file(path, decoding_options=options)
                info = TranscriptionInfo.from_transcript(transcript)
                result = (
                    info.language or "unknown",
                    info.language_probability,
                    info.all_language_probs,
                )
            if key is not None:
                with self._cache_lock:
                    if len(self._language_cache) >= 128:
                        self._language_cache.pop(next(iter(self._language_cache)))
                    self._language_cache[key] = self._copy_detection(result)
            return result

    @staticmethod
    def _copy_detection(result: LanguageResult) -> LanguageResult:
        language, probability, scores = result
        return language, probability, list(scores) if scores is not None else None

    def clear_language_cache(self) -> None:
        """Clear the language detection cache.

        Call this if you need to re-detect language for previously analyzed files,
        for example if the audio content has changed.
        """
        with self._cache_lock:
            self._language_cache.clear()


# Whisper's supported language codes (ISO 639-1)
# This is a subset of the most common ones; the full list has ~100 languages
_WHISPER_LANGUAGE_CODES = [
    "en",
    "zh",
    "de",
    "es",
    "ru",
    "ko",
    "fr",
    "ja",
    "pt",
    "tr",
    "pl",
    "ca",
    "nl",
    "ar",
    "sv",
    "it",
    "id",
    "hi",
    "fi",
    "vi",
    "he",
    "uk",
    "el",
    "ms",
    "cs",
    "ro",
    "da",
    "hu",
    "ta",
    "no",
    "th",
    "ur",
    "hr",
    "bg",
    "lt",
    "la",
    "mi",
    "ml",
    "cy",
    "sk",
    "te",
    "lv",
    "bn",
    "sr",
    "az",
    "sl",
    "kn",
    "et",
    "mk",
    "br",
    "eu",
    "is",
    "hy",
    "ne",
    "mn",
    "bs",
    "kk",
    "sq",
    "sw",
    "gl",
    "mr",
    "pa",
    "si",
    "km",
    "sn",
    "yo",
    "so",
    "af",
    "oc",
    "ka",
    "be",
    "tg",
    "sd",
    "gu",
    "am",
    "yi",
    "lo",
    "uz",
    "fo",
    "ht",
    "ps",
    "tk",
    "nn",
    "mt",
    "sa",
    "lb",
    "my",
    "bo",
    "tl",
    "mg",
    "as",
    "tt",
    "haw",
    "ln",
    "ha",
    "ba",
    "jw",
    "su",
    "yue",
]
