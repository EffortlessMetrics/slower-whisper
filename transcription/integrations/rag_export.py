"""RAG bundle export for transcript data.

Provides structured export of transcripts for RAG (Retrieval-Augmented Generation)
ingestion. Supports multiple chunking strategies and optional embedding generation.

Chunking strategies:
- by_segment: One chunk per segment (finest granularity)
- by_speaker_turn: Group consecutive same-speaker segments
- by_time: Fixed time windows (e.g., 30 seconds)
- by_topic: Semantic boundaries (if topic annotations available)

Example usage:
    >>> config = RAGExporterConfig(
    ...     chunking_strategy=ChunkingStrategy.BY_SPEAKER_TURN,
    ...     include_embeddings=True,
    ... )
    >>> exporter = RAGExporter(config)
    >>> bundle = exporter.export(transcript)
    >>> bundle.save("output.json")
"""

from __future__ import annotations

import json
import logging
import math
import time
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from decimal import Decimal
from enum import Enum
from itertools import groupby
from pathlib import Path
from typing import TYPE_CHECKING, Any

from .._file_io import atomic_text
from .._segment_ids import validate_segment_ids
from ..chunking import _estimate_tokens, _estimate_tokens_for_words
from ._embedding_window import embedding_batches, joined_text
from ._rag_topics import topic_groups, topic_ranges

if TYPE_CHECKING:
    from ..models import Segment, Transcript

logger = logging.getLogger(__name__)


class ChunkingStrategy(str, Enum):
    """Chunking strategies for RAG export."""

    BY_SEGMENT = "by_segment"
    BY_SPEAKER_TURN = "by_speaker_turn"
    BY_TIME = "by_time"
    BY_TOPIC = "by_topic"


@dataclass(slots=True)
class RAGChunk:
    """
    A single chunk for RAG ingestion.

    Attributes:
        id: Unique chunk identifier.
        text: Chunk text content.
        metadata: Chunk metadata for filtering/retrieval.
        embedding: Optional embedding vector.
    """

    id: str
    text: str
    metadata: dict[str, Any]
    embedding: list[float] | None = None

    def to_dict(self) -> dict[str, Any]:
        """Convert to JSON-serializable dictionary."""
        result: dict[str, Any] = {
            "id": self.id,
            "text": self.text,
            "metadata": self.metadata,
        }
        if self.embedding is not None:
            result["embedding"] = self.embedding
        return result

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> RAGChunk:
        """Create from dictionary."""
        return cls(
            id=data["id"],
            text=data["text"],
            metadata=data.get("metadata", {}),
            embedding=data.get("embedding"),
        )


@dataclass
class RAGBundle:
    """
    Complete RAG bundle with chunks and metadata.

    Attributes:
        chunks: List of RAG chunks.
        metadata: Bundle-level metadata.
    """

    chunks: list[RAGChunk]
    metadata: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        """Convert to JSON-serializable dictionary."""
        return {
            "chunks": [c.to_dict() for c in self.chunks],
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> RAGBundle:
        """Create from dictionary."""
        return cls(
            chunks=[RAGChunk.from_dict(c) for c in data.get("chunks", [])],
            metadata=data.get("metadata", {}),
        )

    def save(self, path: Path | str) -> None:
        """Save bundle to JSON file."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with atomic_text(path) as stream:
            json.dump(self.to_dict(), stream, indent=2, ensure_ascii=False, allow_nan=False)
        logger.info("Saved RAG bundle to %s (%d chunks)", path, len(self.chunks))

    @classmethod
    def load(cls, path: Path | str) -> RAGBundle:
        """Load bundle from JSON file."""
        path = Path(path)
        data = json.loads(path.read_text(encoding="utf-8"))
        return cls.from_dict(data)


@dataclass
class RAGExporterConfig:
    """
    Configuration for RAG export.

    Attributes:
        chunking_strategy: How to split transcript into chunks.
        time_window_seconds: Window size for BY_TIME strategy.
        include_embeddings: Whether to generate embeddings.
        embedding_model: Sentence-transformers model name.
        include_audio_state: Include audio state summaries in metadata.
        include_outcomes: Include semantic outcomes in metadata.
        max_chunk_tokens: Soft limit on estimated tokens. Never split a source segment.
    """

    chunking_strategy: ChunkingStrategy = ChunkingStrategy.BY_SPEAKER_TURN
    time_window_seconds: float = 30.0
    include_embeddings: bool = False
    embedding_model: str = "all-MiniLM-L6-v2"
    include_audio_state: bool = True
    include_outcomes: bool = True
    max_chunk_tokens: int = 512

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> RAGExporterConfig:
        """Create config from dictionary."""
        strategy = data.get("chunking_strategy", "by_speaker_turn")
        if isinstance(strategy, str):
            strategy = ChunkingStrategy(strategy)
        return cls(
            chunking_strategy=strategy,
            time_window_seconds=data.get("time_window_seconds", 30.0),
            include_embeddings=data.get("include_embeddings", False),
            embedding_model=data.get("embedding_model", "all-MiniLM-L6-v2"),
            include_audio_state=data.get("include_audio_state", True),
            include_outcomes=data.get("include_outcomes", True),
            max_chunk_tokens=data.get("max_chunk_tokens", 512),
        )


class RAGExporter:
    """
    Export transcripts as RAG-ready bundles.

    Supports multiple chunking strategies and optional embedding generation.

    Example:
        >>> exporter = RAGExporter(RAGExporterConfig())
        >>> bundle = exporter.export(transcript)
        >>> bundle.save("output.json")
    """

    def __init__(self, config: RAGExporterConfig | None = None) -> None:
        """
        Initialize RAG exporter.

        Args:
            config: Export configuration (uses defaults if not provided).
        """
        self.config = config or RAGExporterConfig()
        self._embedding_model: Any = None

    def _get_embedding_model(self) -> Any:
        """Lazy-load embedding model."""
        if self._embedding_model is not None:
            return self._embedding_model

        try:
            from sentence_transformers import SentenceTransformer

            self._embedding_model = SentenceTransformer(self.config.embedding_model)
            return self._embedding_model
        except ImportError as e:
            raise ImportError(
                "sentence-transformers is required for embeddings. "
                "Install with: pip install sentence-transformers"
            ) from e

    def _generate_embeddings(self, texts: list[str]) -> list[list[float]]:
        """Require a finite, nonempty vector for each text in the batch."""
        import numpy as np

        model = self._get_embedding_model()
        embeddings = np.asarray(model.encode(texts, convert_to_numpy=True))
        if (
            embeddings.ndim != 2
            or embeddings.shape[0] != len(texts)
            or embeddings.shape[1] == 0
            or embeddings.dtype.kind not in "fiu"
            or not np.isfinite(embeddings).all()
        ):
            raise ValueError("Expected one finite, nonempty embedding vector per chunk")
        return [row.tolist() for row in embeddings]

    def _get_speaker_id(self, segment: Segment) -> str:
        """Extract speaker ID from segment."""
        speaker = getattr(segment, "speaker", None)
        if speaker is None:
            return "unknown"
        if isinstance(speaker, dict):
            speaker_id = speaker.get("id", "unknown")
            return str(speaker_id) if speaker_id is not None else "unknown"
        return str(speaker)

    def _make_chunk(
        self, source: str, index: int, segments: list[Segment], estimated_tokens: int
    ) -> RAGChunk:
        """Render a nonempty group once, regardless of how it was selected."""
        speakers = sorted({self._get_speaker_id(seg) for seg in segments})
        start = min(seg.start for seg in segments)
        end = max(seg.end for seg in segments)
        metadata: dict[str, Any] = {
            "source": source,
            "segment_ids": [seg.id for seg in segments],
            "token_count_estimate": estimated_tokens,
            "start_time": start,
            "end_time": end,
            "duration": end - start,
        }
        if len(speakers) == 1:
            metadata["speaker"] = speakers[0]
        else:
            metadata["speakers"] = speakers

        if self.config.include_audio_state:
            summary = self._summarize_audio_state(segments)
            if summary:
                metadata["audio_state"] = summary
        if self.config.include_outcomes:
            outcomes = self._extract_outcomes(segments)
            if outcomes:
                metadata["outcomes"] = outcomes

        return RAGChunk(
            id=f"chunk_{index:03d}",
            text=joined_text(segments),
            metadata=metadata,
        )

    def _chunk_by_segment(self, transcript: Transcript) -> list[RAGChunk]:
        """Preserve source IDs, including nonconsecutive ones."""
        return [
            self._make_chunk(transcript.file_name, seg.id, batch, tokens)
            for seg in transcript.segments
            for batch, tokens in self._fit_batch([seg], _estimate_tokens(seg.text))
        ]

    def _fit_batch(self, batch: list[Segment], tokens: int) -> Iterator[tuple[list[Segment], int]]:
        if self.config.include_embeddings:
            yield from embedding_batches(self._get_embedding_model(), batch, tokens)
        else:
            yield batch, tokens

    def _split_group(self, group: Iterable[Segment]) -> Iterator[tuple[list[Segment], int]]:
        """Keep complete segments and count each text once, even for very long turns."""
        batch: list[Segment] = []
        words = 0
        for segment in group:
            count = len(segment.text.split())
            if batch and _estimate_tokens_for_words(words + count) > self.config.max_chunk_tokens:
                yield from self._fit_batch(batch, _estimate_tokens_for_words(words))
                batch = []
                words = 0
            batch.append(segment)
            words += count
        if batch:
            yield from self._fit_batch(batch, _estimate_tokens_for_words(words))

    def _chunk_groups(self, source: str, groups: Iterable[Iterable[Segment]]) -> list[RAGChunk]:
        chunks: list[RAGChunk] = []
        for group in groups:
            for batch, tokens in self._split_group(group):
                chunks.append(self._make_chunk(source, len(chunks), batch, tokens))
        return chunks

    def _chunk_by_speaker_turn(self, transcript: Transcript) -> list[RAGChunk]:
        """Group consecutive segments with the same speaker."""
        groups = groupby(transcript.segments, key=self._get_speaker_id)
        return self._chunk_groups(transcript.file_name, (group for _, group in groups))

    def _chunk_by_time(self, transcript: Transcript) -> list[RAGChunk]:
        """Group starts into half-open windows without visiting silent intervals."""
        window = self.config.time_window_seconds
        if (
            isinstance(window, bool)
            or not isinstance(window, (int, float))
            or not math.isfinite(window)
            or window <= 0
        ):
            raise ValueError("Time window must be a finite positive number of seconds")

        # Use the decimal timestamps as written. In binary floating point,
        # 0.3 / 0.1 falls just below 3, while an epsilon would move real
        # pre-boundary starts into the next window.
        width, scale = Decimal(str(window)).as_integer_ratio()

        def window_index(segment: Segment) -> int:
            if not math.isfinite(segment.start / window):
                raise ValueError("Segment start and time window must give a finite window index")
            start, precision = Decimal(str(segment.start)).as_integer_ratio()
            return (start * scale) // (precision * width)

        ordered = sorted(transcript.segments, key=lambda segment: segment.start)
        groups = groupby(ordered, key=window_index)
        return self._chunk_groups(transcript.file_name, (group for _, group in groups))

    def _chunk_by_topic(self, transcript: Transcript, topics: list[object]) -> list[RAGChunk]:
        """Group segments contained in each annotated topic."""
        chunks: list[RAGChunk] = []
        for metadata, segments in topic_groups(transcript, topics):
            for batch, tokens in self._split_group(segments):
                chunk = self._make_chunk(transcript.file_name, len(chunks), batch, tokens)
                chunk.metadata.update(metadata)
                chunks.append(chunk)
        return chunks

    def _summarize_audio_state(self, segments: list[Segment]) -> dict[str, Any] | None:
        """Summarize audio state across segments."""

        def measurement(prosody: dict[str, Any], key: str, field: str, legacy: str) -> float | None:
            section = prosody.get(key)
            value = section.get(field) if isinstance(section, dict) else None
            if value is None:
                value = prosody.get(legacy)
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                return None
            return value if math.isfinite(value) else None

        summary: dict[str, Any] = {}
        pitch_values = []
        energy_values = []
        emotions = []
        for segment in segments:
            state = segment.audio_state or {}
            prosody = state.get("prosody")
            if isinstance(prosody, dict):
                pitch = measurement(prosody, "pitch", "mean_hz", "pitch_median_hz")
                energy = measurement(prosody, "energy", "db_rms", "energy_median_db")
                if pitch is not None:
                    pitch_values.append(pitch)
                if energy is not None:
                    energy_values.append(energy)
            if state.get("emotion") is not None:
                emotions.append(state["emotion"])

        if pitch_values:
            summary["avg_pitch_hz"] = sum(pitch_values) / len(pitch_values)
        if energy_values:
            summary["avg_energy_db"] = sum(energy_values) / len(energy_values)
        if emotions:
            summary["emotions"] = emotions
        return summary or None

    def _extract_outcomes(self, segments: list[Segment]) -> list[dict[str, Any]]:
        """Extract outcomes from segments (if annotated)."""
        outcomes = []
        for seg in segments:
            audio_state = seg.audio_state or {}
            seg_outcomes = audio_state.get("outcomes") or []
            for outcome in seg_outcomes:
                outcomes.append(
                    {
                        **outcome,
                        "segment_id": seg.id,
                    }
                )
        return outcomes

    def export(self, transcript: Transcript) -> RAGBundle:
        """
        Export transcript to RAG bundle.

        Args:
            transcript: Transcript to export.

        Returns:
            RAGBundle ready for ingestion.
        """
        # Generate chunks based on strategy
        limit = self.config.max_chunk_tokens
        if type(limit) is not int or limit < 1:
            raise ValueError("max_chunk_tokens must be a positive integer")
        validate_segment_ids(segment.id for segment in transcript.segments)
        requested = ChunkingStrategy(self.config.chunking_strategy)
        strategy = requested
        topics = topic_ranges(transcript) if requested == ChunkingStrategy.BY_TOPIC else []
        if strategy == ChunkingStrategy.BY_TOPIC and not topics:
            logger.warning("No topic annotations found, falling back to speaker turn chunking")
            strategy = ChunkingStrategy.BY_SPEAKER_TURN
        if strategy == ChunkingStrategy.BY_SEGMENT:
            chunks = self._chunk_by_segment(transcript)
        elif strategy == ChunkingStrategy.BY_SPEAKER_TURN:
            chunks = self._chunk_by_speaker_turn(transcript)
        elif strategy == ChunkingStrategy.BY_TIME:
            chunks = self._chunk_by_time(transcript)
        else:
            chunks = self._chunk_by_topic(transcript, topics)

        # Generate embeddings if requested
        if self.config.include_embeddings and chunks:
            texts = [c.text for c in chunks]
            embeddings = self._generate_embeddings(texts)
            for chunk, embedding in zip(chunks, embeddings, strict=True):
                chunk.embedding = embedding

        # Build bundle metadata
        bundle_metadata: dict[str, Any] = {
            "total_chunks": len(chunks),
            "total_duration": transcript.duration,
            "source_file": transcript.file_name,
            "language": transcript.language,
            "speakers": transcript.speaker_ids(),
            "chunking_strategy": strategy.value,
            "max_chunk_tokens": limit,
            "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "export_version": "1.0.0",
        }

        if requested != strategy:
            bundle_metadata["requested_chunking_strategy"] = requested.value

        if self.config.include_embeddings:
            bundle_metadata["embedding_model"] = self.config.embedding_model

        return RAGBundle(chunks=chunks, metadata=bundle_metadata)

    def export_many(self, transcripts: list[Transcript]) -> list[RAGBundle]:
        """
        Export multiple transcripts to RAG bundles.

        Args:
            transcripts: List of transcripts to export.

        Returns:
            List of RAGBundle objects.
        """
        return [self.export(t) for t in transcripts]


def export_transcript_to_rag(
    transcript: Transcript,
    output_path: Path | str,
    strategy: ChunkingStrategy | str = ChunkingStrategy.BY_SPEAKER_TURN,
    include_embeddings: bool = False,
    embedding_model: str = "all-MiniLM-L6-v2",
    *,
    max_chunk_tokens: int = 512,
) -> RAGBundle:
    """
    Convenience function to export transcript to RAG bundle.

    Args:
        transcript: Transcript to export.
        output_path: Path to save the bundle.
        strategy: Chunking strategy.
        include_embeddings: Whether to generate embeddings.
        embedding_model: Sentence-transformers model name.
        max_chunk_tokens: Soft token limit for groups of whole segments.

    Returns:
        The exported RAGBundle.
    """
    if isinstance(strategy, str):
        strategy = ChunkingStrategy(strategy)

    config = RAGExporterConfig(
        chunking_strategy=strategy,
        include_embeddings=include_embeddings,
        embedding_model=embedding_model,
        max_chunk_tokens=max_chunk_tokens,
    )
    exporter = RAGExporter(config)
    bundle = exporter.export(transcript)
    bundle.save(output_path)
    return bundle
