"""Speaker identity system for cross-session speaker recognition.

This module offers experimental matching across transcription sessions
by extracting and matching speaker embeddings. It enables mapping diarization
speaker IDs (e.g., SPEAKER_00) to stable, user-defined identities.

**Status**: experimental, explicit enrollment only. The local database is unencrypted.

**Components**:
- SpeakerEmbedder: Extract speaker embeddings from audio segments
- SpeakerRegistry: SQLite-backed storage for known speakers
- Identity mapping: Map diarization IDs to stable identities

**Optional Dependencies**:
The embedding extraction requires one of:
- speechbrain (preferred): Install with `pip install speechbrain`
- resemblyzer: Install with `pip install resemblyzer`

Without these dependencies, embedding extraction will raise ImportError.
The registry and CLI commands remain functional for manual identity management.

**Usage**:
    >>> from transcription.speaker_identity import SpeakerEmbedder, SpeakerRegistry
    >>>
    >>> # Register a known speaker
    >>> embedder = SpeakerEmbedder()
    >>> embedding = embedder.extract_embedding("sample.wav", start_time=0.0, end_time=5.0)
    >>>
    >>> registry = SpeakerRegistry("speakers.db")
    >>> speaker_id = registry.register_speaker("Alice", embedding)
    >>>
    >>> # Match unknown speaker
    >>> unknown_embedding = embedder.extract_embedding("meeting.wav", start_time=10.0, end_time=15.0)
    >>> match = registry.match_speaker(unknown_embedding, threshold=0.7)
    >>> if match:
    ...     print(f"Matched: {match.speaker.name}")
"""

from __future__ import annotations

import logging
import threading
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from ._segment_ids import validate_segment_ids
from ._speaker_db import SPEAKER_REGISTRY_SCHEMA as SPEAKER_REGISTRY_SCHEMA
from ._speaker_samples import check_enrollment, clean_indices
from ._speaker_vectors import EmbeddingSpace, SpeakerVector, model_space, unit_vector
from .speaker_registry import Speaker as Speaker
from .speaker_registry import SpeakerMatch as SpeakerMatch
from .speaker_registry import SpeakerRegistry, validate_threshold

if TYPE_CHECKING:
    from transcription.models import Transcript

logger = logging.getLogger(__name__)


# =============================================================================
# Embedding Backend Detection
# =============================================================================


def _check_speechbrain_available() -> bool:
    """Check if speechbrain is available for embedding extraction."""
    try:
        from speechbrain.inference.classifiers import EncoderClassifier  # noqa: F401

        return True
    except (AttributeError, ImportError, OSError, RuntimeError):
        # SpeechBrain 1.0.3 probes list_audio_backends on import. Torchaudio
        # 2.9 removed it. Auto selection can still use another installed backend.
        return False


def _check_resemblyzer_available() -> bool:
    """Check if resemblyzer is available for embedding extraction."""
    try:
        from resemblyzer import VoiceEncoder  # noqa: F401

        return True
    except (ImportError, OSError, RuntimeError):
        return False


def get_available_backend() -> str | None:
    """Get the first available embedding backend.

    Returns:
        Backend name ('speechbrain', 'resemblyzer') or None if no backend available.
    """
    if _check_speechbrain_available():
        return "speechbrain"
    if _check_resemblyzer_available():
        return "resemblyzer"
    return None


# =============================================================================
# Data Types
# =============================================================================


@dataclass
class MappedSegment:
    """A segment with both original diarization ID and mapped identity.

    Attributes:
        segment_index: Index of the segment in the transcript.
        original_speaker_id: Original diarization speaker ID (e.g., "SPEAKER_00").
        mapped_speaker_id: Stable speaker ID from registry (e.g., UUID).
        mapped_speaker_name: Human-readable name of the matched speaker.
        confidence: Original diarization assignment confidence, not an identity score.
    """

    segment_index: int
    original_speaker_id: str | None
    mapped_speaker_id: str | None
    mapped_speaker_name: str | None
    confidence: float | None


@dataclass(frozen=True, slots=True)
class MatchEvidence:
    """A score for one representative segment, independent of diarization confidence."""

    segment_id: int
    similarity: float
    threshold: float
    space: EmbeddingSpace | None


@dataclass
class MappedTranscript:
    """Transcript with identity mapping applied.

    Attributes:
        transcript: The original transcript (unmodified).
        mappings: List of segment-to-identity mappings.
        speaker_id_map: Mapping from original speaker IDs to registry speaker IDs.
        unmapped_speakers: List of original speaker IDs that couldn't be matched.
    """

    transcript: Any  # Transcript type
    mappings: list[MappedSegment]
    speaker_id_map: dict[str, str]  # original_id -> registry_id
    unmapped_speakers: list[str]
    failed_speakers: list[str] = field(default_factory=list)
    evidence: dict[str, MatchEvidence] = field(default_factory=dict)
    _source: tuple[Any, ...] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self._source = _recording_layout(self.transcript)

    def validate_for(self, transcript: Transcript) -> None:
        """Reject cross-recording and stale mappings before any in-place edits."""
        if transcript is not self.transcript or self._source != _recording_layout(transcript):
            raise ValueError("Identity mapping does not correspond to this transcript")


def _recording_layout(transcript: Transcript) -> tuple[Any, ...]:
    from .speaker_id import get_speaker_id

    return transcript.file_name, tuple(
        (seg.id, seg.start, seg.end, get_speaker_id(seg.speaker)) for seg in transcript.segments
    )


# =============================================================================
# Speaker Embedder
# =============================================================================


class SpeakerEmbedder:
    """Extract speaker embeddings from audio segments.

    Uses either speechbrain or resemblyzer for embedding extraction, with
    automatic backend selection based on availability.

    Embedding vectors are normalized and suitable for cosine similarity comparison.

    Args:
        backend: Embedding backend to use ('speechbrain', 'resemblyzer', or 'auto').
                 'auto' selects the first available backend.
        device: Device for inference ('cpu', 'cuda', or 'auto').

    Raises:
        ImportError: If no embedding backend is available.

    Example:
        >>> embedder = SpeakerEmbedder()
        >>> embedding = embedder.extract_embedding("audio.wav", start_time=0.0, end_time=5.0)
        >>> print(f"Embedding shape: {embedding.shape}")
    """

    def __init__(
        self,
        backend: str = "auto",
        device: str = "auto",
    ) -> None:
        resolved_backend = backend if backend != "auto" else get_available_backend()
        if resolved_backend is None:
            raise ImportError(
                "No speaker embedding backend available. "
                "Install speechbrain (`pip install speechbrain`) or "
                "resemblyzer (`pip install resemblyzer`)."
            )
        if resolved_backend not in ("speechbrain", "resemblyzer"):
            raise ValueError("Unknown speaker backend")
        if device not in ("auto", "cpu", "cuda"):
            raise ValueError("Unknown speaker device")
        self._backend: str = resolved_backend

        self._device = device
        self._model: Any = None
        self._space: EmbeddingSpace | None = None
        self._model_lock = threading.Lock()

    def _ensure_model(self) -> None:
        """Lazy-load embedding model on first use."""
        if self._model is not None:
            return

        with self._model_lock:
            # Double-checked locking pattern for thread safety
            # Another thread may have initialized while we waited for the lock
            if self._model is not None:
                return  # type: ignore[unreachable]

            if self._backend == "speechbrain":
                self._model = self._load_speechbrain_model()
            elif self._backend == "resemblyzer":
                self._model = self._load_resemblyzer_model()
            else:
                raise ValueError(f"Unknown backend: {self._backend}")

    def _load_speechbrain_model(self) -> Any:
        """Pin the hparams and every pretrainer input to one public model snapshot."""
        from huggingface_hub import snapshot_download
        from speechbrain.inference.classifiers import EncoderClassifier
        from speechbrain.utils.fetching import LocalStrategy

        device = self._resolve_device()
        revision = "0f99f2d0ebe89ac095bcc5903c4dd8f72b367286"
        root = self._get_cache_dir() / "speechbrain"
        snapshot = snapshot_download(
            "speechbrain/spkrec-ecapa-voxceleb",
            revision=revision,
            cache_dir=str(root),
            allow_patterns=[
                "hyperparams.yaml",
                "embedding_model.ckpt",
                "mean_var_norm_emb.ckpt",
                "classifier.ckpt",
                "label_encoder.txt",
            ],
        )
        # The YAML otherwise resolves the weights independently from the moving default branch.
        return EncoderClassifier.from_hparams(
            source=snapshot,
            overrides={"pretrained_path": snapshot},
            savedir=str(root / revision),
            local_strategy=LocalStrategy.NO_LINK,
            run_opts={"device": device},
        )

    def _load_resemblyzer_model(self) -> Any:
        """Load resemblyzer VoiceEncoder model."""
        from resemblyzer import VoiceEncoder

        device = self._resolve_device()
        use_cuda = device == "cuda"

        encoder = VoiceEncoder(device="cuda" if use_cuda else "cpu", verbose=False)
        return encoder

    def _resolve_device(self) -> str:
        """Resolve device string for model loading."""
        if self._device != "auto":
            return self._device

        try:
            import torch

            if torch.cuda.is_available():
                return "cuda"
        except ImportError:
            pass

        return "cpu"

    def _get_cache_dir(self) -> Path:
        """Get cache directory for model files."""
        from transcription.cache import CachePaths

        try:
            paths = CachePaths.from_env().ensure_dirs()
            cache_dir = paths.root / "speaker_embeddings"
        except Exception:
            cache_dir = Path.home() / ".cache" / "slower-whisper" / "speaker_embeddings"

        cache_dir.mkdir(parents=True, exist_ok=True)
        return cache_dir

    def extract_embedding(
        self,
        audio_path: str | Path,
        start_time: float | None = None,
        end_time: float | None = None,
    ) -> np.ndarray:
        """Extract speaker embedding from audio segment.

        Args:
            audio_path: Path to audio file (WAV format recommended).
            start_time: Start time in seconds (None for beginning of file).
            end_time: End time in seconds (None for end of file).

        Returns:
            Normalized embedding vector as numpy array.

        Raises:
            FileNotFoundError: If audio file doesn't exist.
            ValueError: If time range is invalid.
            RuntimeError: If embedding extraction fails.
        """
        audio_path = Path(audio_path)
        if not audio_path.exists():
            raise FileNotFoundError(f"Audio file not found: {audio_path}")

        # Load audio segment
        waveform, sample_rate = self._load_audio_segment(audio_path, start_time, end_time)

        return self._encode(waveform, sample_rate)

    def extract_enrollment(
        self,
        audio_path: str | Path,
        start_time: float | None = None,
        end_time: float | None = None,
        *,
        transcript: Transcript | None = None,
    ) -> SpeakerVector:
        """Screen one caller-authorized sample before loading the embedding model."""
        waveform, rate = self._load_audio_segment(Path(audio_path), start_time, end_time)
        check_enrollment(waveform, rate, start_time or 0.0, transcript)
        return self._encode(waveform, rate)

    def _encode(self, waveform: np.ndarray, sample_rate: int) -> SpeakerVector:
        if not np.isfinite(waveform).all() or not np.any(waveform):
            raise ValueError("Invalid or silent speaker audio")
        self._ensure_model()

        if self._backend == "speechbrain":
            embedding = self._extract_speechbrain(waveform, sample_rate)
        elif self._backend == "resemblyzer":
            embedding = self._extract_resemblyzer(waveform, sample_rate)
        else:
            raise RuntimeError(f"Unknown backend: {self._backend}")

        return SpeakerVector(unit_vector(embedding), self.embedding_space)

    @property
    def embedding_space(self) -> EmbeddingSpace:
        """Compute model identity once, from the actual loaded weights."""
        self._ensure_model()
        with self._model_lock:
            if self._space is None:
                self._space = model_space(self.backend, self._model, self.embedding_dim)
            return self._space

    def _load_audio_segment(
        self,
        audio_path: Path,
        start_time: float | None,
        end_time: float | None,
    ) -> tuple[np.ndarray, int]:
        """Load audio segment from file."""
        import soundfile as sf

        # Get file info
        for limit in (start_time, end_time):
            if limit is not None and (not np.isfinite(limit) or limit < 0):
                raise ValueError("Time bounds must be nonnegative and finite")
        info = sf.info(str(audio_path))
        sample_rate = info.samplerate
        total_frames = info.frames

        # Calculate frame range
        start_frame = 0
        if start_time is not None:
            start_frame = int(start_time * sample_rate)

        end_frame = total_frames
        if end_time is not None:
            end_frame = min(int(end_time * sample_rate), total_frames)

        if start_frame >= end_frame:
            raise ValueError(f"Invalid time range: start={start_time}, end={end_time}")

        # Load audio segment
        with sf.SoundFile(str(audio_path)) as f:
            f.seek(start_frame)
            frames_to_read = end_frame - start_frame
            waveform = f.read(frames_to_read, dtype="float32")

        # Convert stereo to mono if needed
        if len(waveform.shape) > 1:
            waveform = np.mean(waveform, axis=1)

        return waveform, sample_rate

    def _extract_speechbrain(
        self,
        waveform: np.ndarray,
        sample_rate: int,
    ) -> np.ndarray:
        """Extract embedding using speechbrain."""
        import torch

        # Speechbrain expects torch tensor
        waveform_tensor = torch.from_numpy(waveform).unsqueeze(0)

        # Resample to 16kHz if needed (speechbrain expects 16kHz)
        if sample_rate != 16000:
            import torchaudio

            resampler = torchaudio.transforms.Resample(sample_rate, 16000)
            waveform_tensor = resampler(waveform_tensor)

        # Extract embedding
        with torch.inference_mode():
            embedding = self._model.encode_batch(waveform_tensor)
        result: np.ndarray = embedding.squeeze().cpu().numpy()

        return result

    def _extract_resemblyzer(
        self,
        waveform: np.ndarray,
        sample_rate: int,
    ) -> np.ndarray:
        """Extract embedding using resemblyzer."""
        from resemblyzer import preprocess_wav

        # Preprocess (resample to 16kHz, normalize)
        wav = preprocess_wav(waveform, source_sr=sample_rate)

        # Extract embedding
        result: np.ndarray = self._model.embed_utterance(wav)

        return result

    @property
    def backend(self) -> str:
        """Return the active backend name."""
        return self._backend

    @property
    def embedding_dim(self) -> int:
        """Return embedding dimensionality.

        Returns 192 for speechbrain (ECAPA-TDNN) or 256 for resemblyzer.
        """
        if self._backend == "speechbrain":
            return 192
        elif self._backend == "resemblyzer":
            return 256
        else:
            return 192  # Default


# =============================================================================
# Identity Mapping
# =============================================================================


def map_diarization_to_identity(
    transcript: Transcript,
    registry: SpeakerRegistry,
    embedder: SpeakerEmbedder | None = None,
    audio_path: str | Path | None = None,
    threshold: float = 0.7,
) -> MappedTranscript:
    """Map diarization speaker IDs to stable identities from the registry.

    This function takes a transcript with diarization results and maps the
    transient speaker IDs (e.g., SPEAKER_00, SPEAKER_01) to stable identities
    from the speaker registry.

    There are two modes of operation:

    1. **Without embeddings** (embedder=None): Leaves all identities unmapped.
       Transcript labels alone are not evidence of who spoke.

    2. **With embeddings** (embedder and audio_path provided): Extracts voice
       embeddings from representative segments and matches against the registry.

    Args:
        transcript: Transcript with diarization results.
        registry: Speaker registry with known speakers.
        embedder: Optional SpeakerEmbedder for automatic matching.
        audio_path: Path to audio file (required if embedder is provided).
        threshold: Minimum similarity threshold for matching (0.0-1.0).

    Returns:
        MappedTranscript with identity mappings.

    Example:
        >>> embedder = SpeakerEmbedder()
        >>> registry = SpeakerRegistry("speakers.db")
        >>> result = map_diarization_to_identity(
        ...     transcript, registry, embedder, "meeting.wav"
        ... )
        >>> for orig_id, reg_id in result.speaker_id_map.items():
        ...     print(f"{orig_id} -> {reg_id}")
    """
    from transcription.speaker_id import get_speaker_id

    validate_threshold(threshold)

    # Collect unique speaker IDs from transcript
    unique_speakers: dict[str, list[int]] = {}  # speaker_id -> segment indices
    for i, seg in enumerate(transcript.segments):
        speaker = getattr(seg, "speaker", None)
        if speaker is not None:
            speaker_id = get_speaker_id(speaker)
            if speaker_id:
                if speaker_id not in unique_speakers:
                    unique_speakers[speaker_id] = []
                unique_speakers[speaker_id].append(i)

    # Match speakers
    speaker_id_map: dict[str, str] = {}  # original -> registry
    speaker_name_map: dict[str, str] = {}  # original -> name
    unmapped_speakers: list[str] = []
    failures: list[str] = []
    evidence: dict[str, MatchEvidence] = {}

    if embedder is not None and audio_path is not None:
        # Match evidence cites the persisted segment ID, not its list index.
        validate_segment_ids(seg.id for seg in transcript.segments)
        audio_path = Path(audio_path)
        eligible = clean_indices(transcript)

        for orig_speaker_id, segment_indices in unique_speakers.items():
            # Get representative segment for this speaker
            # Use the longest segment for better embedding quality
            best_segment = None
            best_duration = 0.0

            for seg_idx in segment_indices:
                if seg_idx not in eligible:
                    continue
                seg = transcript.segments[seg_idx]
                duration = seg.end - seg.start
                if duration > best_duration:
                    best_duration = duration
                    best_segment = seg

            if best_segment is None or best_duration < 1.0:
                # Not enough audio for reliable embedding
                unmapped_speakers.append(orig_speaker_id)
                continue

            try:
                # Extract embedding from representative segment
                embedding = embedder.extract_embedding(
                    audio_path,
                    start_time=best_segment.start,
                    end_time=best_segment.end,
                )

                # Match against registry
                match = registry.match_speaker(embedding, threshold=threshold)

                if match is not None:
                    speaker_id_map[orig_speaker_id] = match.speaker.id
                    speaker_name_map[orig_speaker_id] = match.speaker.name
                    evidence[orig_speaker_id] = MatchEvidence(
                        best_segment.id, match.similarity, threshold, match.speaker.space
                    )
                else:
                    unmapped_speakers.append(orig_speaker_id)

            except Exception as e:
                logger.warning("Speaker embedding unavailable (%s)", type(e).__name__)
                unmapped_speakers.append(orig_speaker_id)
                failures.append(orig_speaker_id)
    else:
        # No embedder - all speakers are unmapped
        unmapped_speakers = list(unique_speakers.keys())

    # Build segment mappings
    mappings: list[MappedSegment] = []
    for i, seg in enumerate(transcript.segments):
        speaker = getattr(seg, "speaker", None)
        segment_speaker_id = get_speaker_id(speaker) if speaker else None

        mapped_id = speaker_id_map.get(segment_speaker_id) if segment_speaker_id else None
        mapped_name = speaker_name_map.get(segment_speaker_id) if segment_speaker_id else None

        # Get confidence from original speaker assignment
        confidence = None
        if isinstance(speaker, dict):
            confidence = speaker.get("confidence")

        mappings.append(
            MappedSegment(
                segment_index=i,
                original_speaker_id=segment_speaker_id,
                mapped_speaker_id=mapped_id,
                mapped_speaker_name=mapped_name,
                confidence=confidence,
            )
        )

    return MappedTranscript(
        transcript=transcript,
        mappings=mappings,
        speaker_id_map=speaker_id_map,
        unmapped_speakers=unmapped_speakers,
        failed_speakers=failures,
        evidence=evidence,
    )


def clear_identity_mapping(transcript: Transcript) -> Transcript:
    """Remove only registry annotations. Local IDs, speaker labels and times stay intact."""
    if transcript.annotations:
        transcript.annotations.pop("speaker_identity", None)
    for speaker in transcript.speakers or []:
        speaker.pop("registry_id", None)
        speaker.pop("registry_name", None)
    return transcript


def apply_identity_mapping(
    transcript: Transcript,
    mapping: MappedTranscript,
    update_segments: bool = True,
    update_speakers: bool = True,
) -> Transcript:
    """Attach matches in place without breaking diarization references.

    The v2 segment speaker object permits only the recording-local ID and
    overlap confidence. With update_segments, the ID now resolves through
    annotations.speaker_identity. With update_speakers, per-speaker
    summaries also gain a registry_id and registry_name. This does not
    replace a speaker's original label.
    """
    from .speaker_id import get_speaker_id

    mapping.validate_for(transcript)
    if mapping.evidence:
        validate_segment_ids(seg.id for seg in transcript.segments)
    verified: set[str] = set()
    matches: dict[str, dict[str, Any]] = {}
    for m in mapping.mappings:
        if not m.mapped_speaker_id or not m.original_speaker_id:
            continue
        if (
            not 0 <= m.segment_index < len(transcript.segments)
            or get_speaker_id(transcript.segments[m.segment_index].speaker) != m.original_speaker_id
            or mapping.speaker_id_map.get(m.original_speaker_id) != m.mapped_speaker_id
        ):
            raise ValueError("Identity mapping does not correspond to this transcript")
        # The longest passage may occur after the first turn by this speaker.
        evidence = mapping.evidence.get(m.original_speaker_id)
        if (
            evidence is not None
            and type(evidence.segment_id) is int
            and evidence.segment_id == transcript.segments[m.segment_index].id
        ):
            verified.add(m.original_speaker_id)
        if m.original_speaker_id in matches:
            continue
        entry: dict[str, Any] = {
            "registry_id": m.mapped_speaker_id,
            "name": m.mapped_speaker_name,
        }
        if evidence is not None:
            entry["evidence"] = asdict(evidence)
        matches[m.original_speaker_id] = entry
    if verified != mapping.evidence.keys():
        raise ValueError("Match evidence does not cite a segment by the corresponding speaker")
    if matches.keys() != mapping.speaker_id_map.keys():
        raise ValueError("Identity mapping does not correspond to this transcript")
    if update_segments and matches:
        transcript.annotations = {**(transcript.annotations or {}), "speaker_identity": matches}
    if update_speakers and transcript.speakers and matches:
        for speaker in transcript.speakers:
            local_id = get_speaker_id(speaker)
            speaker.pop("registry_id", None)
            speaker.pop("registry_name", None)
            if local_id and local_id in matches:
                speaker["registry_id"] = matches[local_id]["registry_id"]
                if matches[local_id]["name"]:
                    speaker["registry_name"] = matches[local_id]["name"]
    return transcript


def build_speakers_parser(subparsers: Any) -> None:
    """Compatibility entry point for the CLI."""
    from .cli_commands.speakers import build_speakers_parser as build

    build(subparsers)


def handle_speakers_command(args: Any) -> int:
    """Compatibility entry point for the CLI."""
    from .cli_commands.speakers import handle_speakers_command as handle

    return handle(args)


__all__ = [
    # Data types
    "EmbeddingSpace",
    "SpeakerVector",
    "Speaker",
    "SpeakerMatch",
    "MappedSegment",
    "MatchEvidence",
    "MappedTranscript",
    # Embedder
    "SpeakerEmbedder",
    "get_available_backend",
    # Registry
    "SpeakerRegistry",
    # Mapping functions
    "map_diarization_to_identity",
    "apply_identity_mapping",
    "clear_identity_mapping",
    # CLI
    "build_speakers_parser",
    "handle_speakers_command",
]
