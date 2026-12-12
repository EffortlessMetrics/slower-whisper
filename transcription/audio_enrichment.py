"""
Audio enrichment orchestrator module.

This module combines all feature extraction modules (audio_utils, prosody,
emotion, audio_rendering) to enrich transcription segments with comprehensive
audio state information including:
- Prosodic features (pitch, energy, rate, pauses)
- Emotional features (valence, arousal, categorical emotions)
- Rendered text annotations for human/LLM readability

The orchestrator handles extraction failures gracefully, logs errors, and
returns partial results when some features cannot be extracted.
"""

from __future__ import annotations

import logging
from contextlib import closing
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from ._concurrency import ordered_results
from ._emotion_source import EmotionSources
from .audio_rendering import render_audio_state
from .audio_utils import AudioSegmentExtractor
from .emotion import (
    DummyEmotionRecognizer,
    EmotionRecognizerLike,
    get_emotion_recognizer,
    identify_emotion_sources,
)
from .enrichment_cache import EnrichmentCache, open_cache
from .enrichment_config import validate_workers
from .exceptions import ConfigurationError
from .models import AUDIO_STATE_VERSION, Segment, Transcript
from .prosody import apply_prosody_levels, baseline_from_prosody, extract_prosody

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class _Measurement:
    state: dict[str, Any]
    audio: np.ndarray | None = None
    rate: int = 0
    cache_key: bytes | None = None


def _empty_state() -> dict[str, Any]:
    """Each segment has independent status and error containers."""
    return {
        "_schema_version": AUDIO_STATE_VERSION,
        "prosody": None,
        "emotion": None,
        "rendering": "[audio: neutral]",
        "extraction_status": {
            "prosody": "skipped",
            "emotion_dimensional": "skipped",
            "emotion_categorical": "skipped",
            "errors": [],
        },
    }


def _measure(
    extractor: AudioSegmentExtractor | None,
    wav_path: Path,
    segment: Segment,
    enable_prosody: bool,
    speaker_baseline: dict[str, Any] | None = None,
    *,
    cache: EnrichmentCache | None = None,
) -> _Measurement:
    """Read one segment and measure prosody. Workers never own models or mutate the transcript."""
    audio_state = _empty_state()
    try:
        # Use provided extractor or create new one as fallback
        if extractor is None:
            extractor = AudioSegmentExtractor(wav_path)

        audio_data, sample_rate = extractor.extract_segment(
            segment.start,
            segment.end,
            clamp=True,
            min_duration=0.0,
        )

        logger.debug(
            "Extracted segment [%.2fs - %.2fs]: %d samples at %d Hz",
            segment.start,
            segment.end,
            len(audio_data),
            sample_rate,
        )

    except Exception as e:
        error_msg = f"Failed to extract audio segment: {e}"
        logger.error(error_msg, exc_info=True)
        audio_state["extraction_status"]["errors"].append(error_msg)
        return _Measurement(audio_state)

    key = None
    if cache is not None:
        key, features = cache.lookup(audio_data, sample_rate, segment.text)
        if features is not None:
            audio_state.update(features)
            status = audio_state["extraction_status"]
            if enable_prosody:
                status["prosody"] = "success"
            if cache.sources and cache.sources.dimensional:
                status["emotion_dimensional"] = "success"
            if cache.sources and cache.sources.categorical:
                status["emotion_categorical"] = "success"
            return _Measurement(audio_state)

    # Extract prosodic features
    if enable_prosody:
        try:
            prosody_result = extract_prosody(
                audio_data,
                sample_rate,
                segment.text,
                speaker_baseline=speaker_baseline,
                start_time=segment.start,
                end_time=segment.end,
            )
            audio_state["prosody"] = prosody_result
            audio_state["extraction_status"]["prosody"] = "success"
            logger.debug("Prosody extraction succeeded for segment %s", segment.id)

        except Exception as e:
            error_msg = f"Prosody extraction failed: {e}"
            logger.error(error_msg, exc_info=True)
            audio_state["extraction_status"]["prosody"] = "failed"
            audio_state["extraction_status"]["errors"].append(error_msg)

    return _Measurement(audio_state, audio_data, sample_rate, key)


def _add_emotion(
    measurement: _Measurement,
    segment: Segment,
    enable_emotion: bool,
    enable_categorical_emotion: bool,
    recognizer: EmotionRecognizerLike | None,
) -> None:
    """Keep model calls on the owning thread in transcript order, including for CUDA."""
    if measurement.audio is None:
        return
    audio_data, sample_rate = measurement.audio, measurement.rate
    audio_state = measurement.state
    # Extract emotional features
    emotion_data = {}
    if enable_emotion or enable_categorical_emotion:
        recognizer = recognizer or get_emotion_recognizer()
        if isinstance(recognizer, DummyEmotionRecognizer):
            audio_state["extraction_status"]["errors"].append(
                "Emotion dependencies unavailable. Install slower-whisper[emotion]."
            )
            enable_emotion = enable_categorical_emotion = False

    if enable_emotion:
        try:
            assert recognizer is not None
            dimensional_result = recognizer.extract_emotion_dimensional(audio_data, sample_rate)
            emotion_data.update(dimensional_result)
            audio_state["extraction_status"]["emotion_dimensional"] = "success"
            logger.debug("Dimensional emotion extraction succeeded for segment %s", segment.id)

        except Exception as e:
            error_msg = f"Dimensional emotion extraction failed: {e}"
            logger.error(error_msg, exc_info=True)
            audio_state["extraction_status"]["emotion_dimensional"] = "failed"
            audio_state["extraction_status"]["errors"].append(error_msg)

    if enable_categorical_emotion:
        try:
            assert recognizer is not None
            categorical_result = recognizer.extract_emotion_categorical(audio_data, sample_rate)
            emotion_data.update(categorical_result)
            audio_state["extraction_status"]["emotion_categorical"] = "success"
            logger.debug("Categorical emotion extraction succeeded for segment %s", segment.id)

        except Exception as e:
            error_msg = f"Categorical emotion extraction failed: {e}"
            logger.error(error_msg, exc_info=True)
            audio_state["extraction_status"]["emotion_categorical"] = "failed"
            audio_state["extraction_status"]["errors"].append(error_msg)

    if emotion_data:
        audio_state["emotion"] = emotion_data


def _render(audio_state: dict[str, Any]) -> None:
    # Render audio state as text annotation
    try:
        render_input = _build_render_input(audio_state)
        audio_state["rendering"] = render_audio_state(render_input)

    except Exception as e:
        error_msg = f"Audio rendering failed: {e}"
        logger.warning(error_msg)
        audio_state["extraction_status"]["errors"].append(error_msg)
        audio_state["rendering"] = "[audio: neutral]"


def _enrich_segment_with_extractor(
    extractor: AudioSegmentExtractor | None,
    wav_path: Path,
    segment: Segment,
    enable_prosody: bool = True,
    enable_emotion: bool = True,
    enable_categorical_emotion: bool = False,
    speaker_baseline: dict[str, Any] | None = None,
    recognizer: EmotionRecognizerLike | None = None,
) -> dict[str, Any]:
    """
    Internal helper that reuses an existing AudioSegmentExtractor.

    If extractor is None, creates a new one (fallback for robustness).
    This avoids repeated file opens when processing multiple segments.
    """
    measurement = _measure(extractor, wav_path, segment, enable_prosody, speaker_baseline)
    if measurement.audio is not None:
        _add_emotion(measurement, segment, enable_emotion, enable_categorical_emotion, recognizer)
        _render(measurement.state)
    return measurement.state


def enrich_segment_audio(
    wav_path: Path,
    segment: Segment,
    enable_prosody: bool = True,
    enable_emotion: bool = True,
    enable_categorical_emotion: bool = False,
    speaker_baseline: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """
    Enrich a single segment with audio features.

    This is a public API wrapper around _enrich_segment_with_extractor() that creates
    a new AudioSegmentExtractor for each call. For batch processing of multiple segments
    from the same file, use enrich_transcript_audio() which reuses the extractor.

    This function extracts prosodic and emotional features from the audio
    corresponding to a transcript segment and creates a comprehensive audio_state
    dictionary matching the JSON schema.

    Args:
        wav_path: Path to the normalized 16kHz WAV file.
        segment: Segment object containing start/end times and text.
        enable_prosody: If True, extract prosodic features (pitch, energy, rate, pauses).
        enable_emotion: If True, extract dimensional emotion features (valence, arousal).
        enable_categorical_emotion: If True, also extract categorical emotion labels.
        speaker_baseline: Optional baseline statistics for speaker-relative normalization.
                         Should contain keys: pitch_median, energy_median, rate_median, etc.

    Returns:
        Dictionary matching the audio_state schema:
        {
            "prosody": {
                "pitch": {"level": "high", "mean_hz": 245.3, "std_hz": 32.1, ...},
                "energy": {"level": "loud", "db_rms": -8.2, ...},
                "rate": {"level": "fast", "syllables_per_sec": 6.3, ...},
                "pauses": {"count": 2, "longest_ms": 320, ...}
            },
            "emotion": {
                "valence": {"level": "negative", "score": 0.35},
                "arousal": {"level": "high", "score": 0.68},
                "dominance": {"level": "neutral", "score": 0.52},
                "categorical": {...}  # Optional
            },
            "rendering": "[audio: high pitch, loud volume, fast speech, excited tone]",
            "extraction_status": {
                "prosody": "success",
                "emotion_dimensional": "success",
                "emotion_categorical": "skipped",
                "errors": []
            }
        }

    Raises:
        FileNotFoundError: If wav_path does not exist.
        ValueError: If segment times are invalid.
    """
    # Call internal helper with extractor=None to create new extractor
    return _enrich_segment_with_extractor(
        extractor=None,  # Will create new AudioSegmentExtractor internally
        wav_path=wav_path,
        segment=segment,
        enable_prosody=enable_prosody,
        enable_emotion=enable_emotion,
        enable_categorical_emotion=enable_categorical_emotion,
        speaker_baseline=speaker_baseline,
    )


@dataclass(frozen=True, slots=True)
class _MeasurementPlan:
    """Separate measurement and model selection from transcript-wide normalization."""

    prosody: bool
    dimensional: bool
    categorical: bool
    device: str | None
    dimensional_model: str | None
    categorical_model: str | None
    sources: EmotionSources | None = None

    def identify_models(self) -> EmotionSources | None:
        if self.sources is not None:
            return self.sources
        if not self.dimensional and not self.categorical:
            return None
        return identify_emotion_sources(
            self.device,
            self.dimensional,
            self.categorical,
            self.dimensional_model,
            self.categorical_model,
        )

    def collect(
        self,
        segments: list[Segment],
        extractor: AudioSegmentExtractor,
        path: Path,
        workers: int,
        cache: EnrichmentCache | None,
    ) -> None:
        def measure(segment: Segment) -> _Measurement:
            return _measure(extractor, path, segment, self.prosody, cache=cache)

        recognizer = None
        # On a downstream error, join the workers before closing any recording resources.
        with closing(ordered_results(measure, segments, workers=workers)) as measurements:
            for segment, result in zip(segments, measurements, strict=True):
                if result.audio is not None and (self.dimensional or self.categorical):
                    if recognizer is None:
                        recognizer = get_emotion_recognizer(
                            device=self.device,
                            dimensional_model_name=self.dimensional_model,
                            categorical_model_name=self.categorical_model,
                            sources=cache.sources if cache else self.sources,
                        )
                    _add_emotion(result, segment, self.dimensional, self.categorical, recognizer)
                if cache and result.cache_key is not None:
                    cache.save(result.cache_key, result.state)
                segment.audio_state = result.state
                # Only compact feature dictionaries survive until the baseline pass.
                del result


def enrich_transcript_audio(
    transcript: Transcript,
    wav_path: Path,
    enable_prosody: bool = True,
    enable_emotion: bool = True,
    enable_categorical_emotion: bool = False,
    compute_baseline: bool = True,
    *,
    max_workers: int = 1,
    use_cache: bool = False,
    device: str | None = None,
    dimensional_model_name: str | None = None,
    categorical_model_name: str | None = None,
    _emotion_sources: EmotionSources | None = None,
) -> Transcript:
    """
    Enrich an entire transcript with audio features for all segments.

    This function processes all segments in a transcript, extracting audio
    features and populating the audio_state field of each segment. It optionally
    computes speaker baseline statistics for speaker-relative normalization.

    Args:
        transcript: Transcript object to enrich (modified in-place).
        wav_path: Path to the normalized 16kHz WAV file.
        enable_prosody: If True, extract prosodic features.
        enable_emotion: If True, extract dimensional emotion features.
        enable_categorical_emotion: If True, also extract categorical emotions.
        compute_baseline: Use the existing sample of segments for relative levels.
        max_workers: Limit concurrent audio reads and prosody measurements. Model
                     calls remain on the calling thread. One runs serially.
        use_cache: Persist derived measurements locally. Off by default.
        device: Emotion device. When omitted, select CUDA if available.
        dimensional_model_name: Compatible dimensional checkpoint ID or directory.
        categorical_model_name: Compatible categorical checkpoint ID or directory.

    Returns:
        The enriched Transcript object (same as input, modified in-place).
        Also updates transcript.meta with audio enrichment metadata.

    Example:
        >>> from pathlib import Path
        >>> from transcription.models import Transcript, Segment
        >>>
        >>> # Load existing transcript
        >>> transcript = Transcript(
        ...     file_name="audio.wav",
        ...     language="en",
        ...     segments=[
        ...         Segment(id=0, start=0.0, end=2.5, text="Hello world"),
        ...         Segment(id=1, start=2.5, end=5.0, text="How are you?")
        ...     ]
        ... )
        >>>
        >>> # Enrich with audio features
        >>> wav_path = Path("normalized/audio.wav")
        >>> enriched = enrich_transcript_audio(transcript, wav_path)
        >>>
        >>> # Check results
        >>> print(enriched.segments[0].audio_state["rendering"])
        [audio: neutral]
    """
    validate_workers(max_workers)
    if _emotion_sources is not None and (
        device != _emotion_sources.device
        or enable_emotion != (_emotion_sources.dimensional is not None)
        or enable_categorical_emotion != (_emotion_sources.categorical is not None)
        or dimensional_model_name is not None
        or categorical_model_name is not None
    ):
        raise ConfigurationError("Pinned emotion inputs must match the requested device and heads")
    if not isinstance(use_cache, bool):
        raise ConfigurationError("use_cache must be a boolean")
    if not transcript.segments:
        logger.warning("Transcript has no segments to enrich")
        return transcript

    logger.info(
        "Starting audio enrichment for %d segments (prosody=%s, emotion=%s, categorical=%s)",
        len(transcript.segments),
        enable_prosody,
        enable_emotion,
        enable_categorical_emotion,
    )

    stats: dict[str, int] | None = None
    # Validate the recording once before scheduling any measurements.
    try:
        shared_extractor = AudioSegmentExtractor(wav_path)
    except Exception as exc:
        logger.error("Failed to create audio extractor for %s: %s", wav_path, exc)
        # A file-level failure affects all segments. Report it once per segment
        # without opening the same missing file repeatedly or initializing models.
        workers = 0
        for segment in transcript.segments:
            segment.audio_state = _empty_state()
            segment.audio_state["extraction_status"]["errors"].append(
                f"Failed to extract audio segment: {exc}"
            )
    else:
        workers = min(max_workers, len(transcript.segments))
        plan = _MeasurementPlan(
            enable_prosody,
            enable_emotion,
            enable_categorical_emotion,
            device,
            dimensional_model_name,
            categorical_model_name,
            _emotion_sources,
        )
        with open_cache(
            enabled=use_cache, acoustic=plan.prosody, resolve_models=plan.identify_models
        ) as cache:
            with shared_extractor.reader_session():
                plan.collect(transcript.segments, shared_extractor, wav_path, workers, cache)
            if cache:
                stats = cache.stats

    speaker_baseline: dict[str, Any] | None = None
    baseline_error: str | None = None
    if compute_baseline and enable_prosody:
        # Preserve the original sampling stride and the exact numeric inputs, but
        # reuse the measurements instead of decoding and analyzing these slices twice.
        stride = max(1, len(transcript.segments) // 20)
        samples = [
            p
            for seg in transcript.segments[::stride]
            if (p := (seg.audio_state or {}).get("prosody")) is not None
        ]
        if samples:
            try:
                speaker_baseline = baseline_from_prosody(samples)
            except Exception as exc:
                baseline_error = f"Failed to compute speaker baseline: {exc}"
                logger.exception(baseline_error)
        else:
            baseline_error = "Could not compute speaker baseline (no valid segments extracted)"
            logger.warning(baseline_error)

    success_count = partial_count = failed_count = 0
    for segment in transcript.segments:
        state = segment.audio_state
        assert state is not None
        if speaker_baseline is not None and state["prosody"] is not None:
            apply_prosody_levels(state["prosody"], speaker_baseline)
        status = state["extraction_status"]
        successful = any(
            status[key] == "success"
            for key in ("prosody", "emotion_dimensional", "emotion_categorical")
        )
        if successful or not status["errors"]:
            _render(state)
        if not status["errors"]:
            success_count += 1
        elif successful:
            partial_count += 1
        else:
            failed_count += 1

    # Update transcript metadata
    if transcript.meta is None:
        transcript.meta = {}

    enrichment_meta: dict[str, Any] = {
        "enriched_at": datetime.now(UTC).isoformat(),
        "total_segments": len(transcript.segments),
        "max_workers": max_workers,
        "effective_workers": workers,
        "success_count": success_count,
        "partial_count": partial_count,
        "failed_count": failed_count,
        "features_enabled": {
            "prosody": enable_prosody,
            "emotion_dimensional": enable_emotion,
            "emotion_categorical": enable_categorical_emotion,
        },
        "speaker_baseline_computed": speaker_baseline is not None,
        "speaker_baseline": speaker_baseline,
    }

    if use_cache:
        enrichment_meta["cache"] = stats if stats is not None else {"bypassed": True}

    # Include baseline error if baseline computation failed
    if baseline_error is not None:
        enrichment_meta["baseline_error"] = baseline_error

    transcript.meta["audio_enrichment"] = enrichment_meta

    logger.info(
        "Audio enrichment complete: %d success, %d partial, %d failed",
        success_count,
        partial_count,
        failed_count,
    )

    return transcript


def _build_render_input(audio_state: dict[str, Any]) -> dict[str, Any]:
    """
    Build a simplified audio state dict for rendering.

    The audio_rendering module expects a different structure than our
    full audio_state schema. This function maps our schema to the
    rendering module's expected format.

    Args:
        audio_state: Full audio_state dict from enrich_segment_audio.

    Returns:
        Simplified dict for render_audio_state:
        {
            "prosody": {
                "pitch": "high",
                "volume": "loud",
                "speech_rate": "fast",
                "pauses": "moderate"
            },
            "emotion": {
                "tone": "excited"
            }
        }
    """
    render_input: dict[str, Any] = {}

    # Map prosody features
    prosody = audio_state.get("prosody")
    if prosody and isinstance(prosody, dict):
        render_prosody = {}

        # Map pitch
        if "pitch" in prosody and prosody["pitch"].get("level"):
            render_prosody["pitch"] = prosody["pitch"]["level"]

        # Map energy to volume
        if "energy" in prosody and prosody["energy"].get("level"):
            energy_level = prosody["energy"]["level"]
            # Map energy levels to volume levels
            volume_map = {
                "very_quiet": "very_quiet",
                "quiet": "quiet",
                "normal": "normal",
                "loud": "loud",
                "very_loud": "very_loud",
            }
            render_prosody["volume"] = volume_map.get(energy_level, energy_level)

        # Map rate to speech_rate
        if "rate" in prosody and prosody["rate"].get("level"):
            rate_level = prosody["rate"]["level"]
            # Map rate levels to speech_rate levels
            rate_map = {
                "very_slow": "very_slow",
                "slow": "slow",
                "normal": "normal",
                "fast": "fast",
                "very_fast": "very_fast",
            }
            render_prosody["speech_rate"] = rate_map.get(rate_level, rate_level)

        # Map pauses
        if "pauses" in prosody and prosody["pauses"].get("density"):
            render_prosody["pauses"] = prosody["pauses"]["density"]

        if render_prosody:
            render_input["prosody"] = render_prosody

    # Map emotion features
    emotion = audio_state.get("emotion")
    if emotion and isinstance(emotion, dict):
        render_emotion = {}

        # Map categorical emotion to tone
        if "categorical" in emotion:
            categorical = emotion["categorical"]
            if isinstance(categorical, dict) and "primary" in categorical:
                render_emotion["tone"] = categorical["primary"]
                if "confidence" in categorical:
                    render_emotion["confidence"] = categorical["confidence"]

        # If no categorical, try to infer tone from valence/arousal
        elif "valence" in emotion and "arousal" in emotion:
            valence = emotion["valence"].get("level", "neutral")
            arousal = emotion["arousal"].get("level", "medium")

            # Simple mapping of valence/arousal to tone
            if valence in ["positive", "very_positive"]:
                if arousal in ["high", "very_high"]:
                    render_emotion["tone"] = "excited"
                else:
                    render_emotion["tone"] = "calm"
            elif valence in ["negative", "very_negative"]:
                if arousal in ["high", "very_high"]:
                    render_emotion["tone"] = "agitated"
                else:
                    render_emotion["tone"] = "sad"
            else:
                render_emotion["tone"] = "neutral"

        if render_emotion:
            render_input["emotion"] = render_emotion

    return render_input


# Export public API
__all__ = [
    "enrich_segment_audio",
    "enrich_transcript_audio",
]
