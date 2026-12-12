"""Topic segmentation for conversation analysis.

This module provides vocabulary-based topic boundary detection using
rolling window TF-IDF similarity to identify when conversation topics
change.

Features:
- Rolling window TF-IDF similarity calculation
- Configurable window sizes and thresholds
- Topic boundary events for streaming
- Topic chunks for transcript storage
"""

from __future__ import annotations

import re
from collections import Counter, deque
from dataclasses import dataclass, field, replace
from heapq import nlargest
from itertools import chain, islice
from typing import Any

from ._topic_statistics import (
    StreamingIDF,
    compute_idf,
    compute_tf,
    compute_tfidf,
    cosine_similarity,
    weight_counts,
)

# Common English stopwords to exclude from TF-IDF
STOPWORDS = frozenset(
    [
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "been",
        "being",
        "but",
        "by",
        "can",
        "could",
        "did",
        "do",
        "does",
        "doing",
        "done",
        "for",
        "from",
        "had",
        "has",
        "have",
        "having",
        "he",
        "her",
        "here",
        "hers",
        "herself",
        "him",
        "himself",
        "his",
        "how",
        "i",
        "if",
        "in",
        "into",
        "is",
        "it",
        "its",
        "itself",
        "just",
        "ll",
        "m",
        "me",
        "might",
        "more",
        "most",
        "must",
        "my",
        "myself",
        "no",
        "nor",
        "not",
        "now",
        "of",
        "off",
        "ok",
        "okay",
        "on",
        "once",
        "only",
        "or",
        "other",
        "our",
        "ours",
        "ourselves",
        "out",
        "over",
        "own",
        "re",
        "s",
        "same",
        "shall",
        "she",
        "should",
        "so",
        "some",
        "such",
        "t",
        "than",
        "that",
        "the",
        "their",
        "theirs",
        "them",
        "themselves",
        "then",
        "there",
        "these",
        "they",
        "this",
        "those",
        "through",
        "to",
        "too",
        "um",
        "uh",
        "under",
        "until",
        "up",
        "ve",
        "very",
        "was",
        "we",
        "well",
        "were",
        "what",
        "when",
        "where",
        "which",
        "while",
        "who",
        "whom",
        "why",
        "will",
        "with",
        "would",
        "yeah",
        "yes",
        "you",
        "your",
        "yours",
        "yourself",
        "yourselves",
    ]
)


@dataclass(slots=True)
class TopicSegmentationConfig:
    """Configuration for topic segmentation.

    Attributes:
        enabled: Whether topic segmentation is enabled.
        window_size_turns: Number of turns in each comparison window.
        similarity_threshold: Below this threshold, a boundary is detected.
        min_topic_duration_sec: Minimum duration before a new topic can start.
        max_topic_duration_sec: Maximum duration before forcing topic boundary.
        min_turns_for_topic: Minimum turns before considering a topic change.
        use_stemming: Whether to apply basic stemming.
        custom_stopwords: Additional stopwords to exclude.
    """

    enabled: bool = True
    window_size_turns: int = 5
    similarity_threshold: float = 0.35
    min_topic_duration_sec: float = 30.0
    max_topic_duration_sec: float = 300.0
    min_turns_for_topic: int = 3
    use_stemming: bool = False  # Basic stemming can be enabled
    custom_stopwords: set[str] = field(default_factory=set)

    def get_stopwords(self) -> frozenset[str]:
        """Get combined stopwords set."""
        return STOPWORDS | frozenset(self.custom_stopwords)


@dataclass(slots=True)
class TopicChunk:
    """A topic segment within a conversation.

    Attributes:
        id: Topic chunk identifier (e.g., "topic_0").
        start: Start time in seconds.
        end: End time in seconds.
        turn_ids: IDs of turns in this topic.
        turn_range: Tuple of (first_turn_index, last_turn_index).
        summary_text: Concatenated text from the topic (for analysis).
        keywords: Top keywords identified in this topic.
        speaker_ids: Speakers participating in this topic.
    """

    id: str
    start: float
    end: float
    turn_ids: list[str] = field(default_factory=list)
    turn_range: tuple[int, int] = (0, 0)
    summary_text: str = ""
    keywords: list[str] = field(default_factory=list)
    speaker_ids: list[str] = field(default_factory=list)

    def duration(self) -> float:
        """Get topic duration in seconds."""
        return self.end - self.start

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary for serialization."""
        return {
            "id": self.id,
            "start": self.start,
            "end": self.end,
            "turn_ids": list(self.turn_ids),
            "turn_range": list(self.turn_range),
            "summary_text": self.summary_text,
            "keywords": list(self.keywords),
            "speaker_ids": list(self.speaker_ids),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TopicChunk:
        """Create from dictionary."""
        turn_range = data.get("turn_range", [0, 0])
        return cls(
            id=data.get("id", ""),
            start=data.get("start", 0.0),
            end=data.get("end", 0.0),
            turn_ids=list(data.get("turn_ids", [])),
            turn_range=tuple(turn_range) if len(turn_range) == 2 else (0, 0),
            summary_text=data.get("summary_text", ""),
            keywords=list(data.get("keywords", [])),
            speaker_ids=list(data.get("speaker_ids", [])),
        )


@dataclass(slots=True)
class TopicBoundaryPayload:
    """Payload for topic boundary events.

    Attributes:
        previous_topic_id: ID of the topic that ended.
        new_topic_id: ID of the new topic starting.
        boundary_turn_id: Turn ID where boundary was detected.
        boundary_time: Time of the boundary in seconds.
        similarity_score: Similarity score that triggered boundary.
        keywords_previous: Keywords from previous topic.
        keywords_new: Keywords from new topic (preliminary).
    """

    previous_topic_id: str
    new_topic_id: str
    boundary_turn_id: str
    boundary_time: float
    similarity_score: float
    keywords_previous: list[str] = field(default_factory=list)
    keywords_new: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary for serialization."""
        return {
            "previous_topic_id": self.previous_topic_id,
            "new_topic_id": self.new_topic_id,
            "boundary_turn_id": self.boundary_turn_id,
            "boundary_time": self.boundary_time,
            "similarity_score": self.similarity_score,
            "keywords_previous": list(self.keywords_previous),
            "keywords_new": list(self.keywords_new),
        }


def tokenize(text: str, stopwords: frozenset[str] | None = None) -> list[str]:
    """Tokenize text into words, removing stopwords.

    Args:
        text: Text to tokenize.
        stopwords: Set of words to exclude.

    Returns:
        List of tokens.
    """
    if stopwords is None:
        stopwords = STOPWORDS

    # Simple tokenization: lowercase and split on non-alphanumeric
    tokens = re.findall(r"\b[a-z]+\b", text.lower())

    # Remove stopwords and very short tokens
    return [t for t in tokens if t not in stopwords and len(t) > 2]


class TopicSegmenter:
    """Topic segmentation engine using TF-IDF similarity.

    Analyzes conversation turns to detect topic boundaries based on
    vocabulary changes between rolling windows.

    Example:
        >>> config = TopicSegmentationConfig()
        >>> segmenter = TopicSegmenter(config)
        >>> turns = [
        ...     {"id": "t0", "text": "Let's discuss the budget", "start": 0, "end": 5},
        ...     {"id": "t1", "text": "The budget needs review", "start": 5, "end": 10},
        ...     ...
        ... ]
        >>> topics = segmenter.segment(turns)
    """

    def __init__(self, config: TopicSegmentationConfig | None = None):
        """Initialize segmenter with configuration.

        Args:
            config: Segmentation configuration.
        """
        self.config = config or TopicSegmentationConfig()
        self._stopwords = self.config.get_stopwords()

    def segment(self, turns: list[dict[str, Any]]) -> list[TopicChunk]:
        """Segment turns into topics.

        Args:
            turns: List of turn dictionaries with id, text, start, end.

        Returns:
            List of TopicChunk objects.
        """
        if not self.config.enabled or not turns:
            return []

        topics: list[TopicChunk] = []

        # Tokenize all turns
        turn_tokens = [tokenize(t.get("text", ""), self._stopwords) for t in turns]

        # Compute global IDF
        idf = compute_idf(turn_tokens)

        # Track current topic
        current_topic_start_idx = 0
        current_topic_start_time = turns[0].get("start", 0.0)
        window_size = self.config.window_size_turns

        for i in range(len(turns)):
            # Skip until we have enough turns for comparison
            if i < window_size * 2:
                continue

            # Check if we've reached minimum turns for a topic
            turns_in_topic = i - current_topic_start_idx
            if turns_in_topic < self.config.min_turns_for_topic:
                continue

            # Get current time
            current_time = turns[i].get("start", 0.0)
            topic_duration = current_time - current_topic_start_time

            # Check minimum topic duration
            if topic_duration < self.config.min_topic_duration_sec:
                continue

            # Feed token iterators directly into the frequency counters.
            previous = turn_tokens[i - 2 * window_size : i - window_size]
            current = turn_tokens[i - window_size : i]
            prev_tfidf = compute_tfidf(chain.from_iterable(previous), idf)
            curr_tfidf = compute_tfidf(chain.from_iterable(current), idf)

            # Compute similarity
            similarity = cosine_similarity(prev_tfidf, curr_tfidf)

            # Check for topic boundary
            should_split = (
                similarity < self.config.similarity_threshold
                or topic_duration >= self.config.max_topic_duration_sec
            )

            if should_split:
                # Create topic chunk for the segment that just ended
                topic_turns = turns[current_topic_start_idx:i]
                topic = self._create_topic_chunk(
                    topic_idx=len(topics),
                    turns=topic_turns,
                    start_idx=current_topic_start_idx,
                    end_idx=i - 1,
                    turn_tokens=turn_tokens[current_topic_start_idx:i],
                    idf=idf,
                )
                topics.append(topic)

                # Start new topic
                current_topic_start_idx = i
                current_topic_start_time = current_time

        # Create final topic for remaining turns
        if current_topic_start_idx < len(turns):
            topic_turns = turns[current_topic_start_idx:]
            topic = self._create_topic_chunk(
                topic_idx=len(topics),
                turns=topic_turns,
                start_idx=current_topic_start_idx,
                end_idx=len(turns) - 1,
                turn_tokens=turn_tokens[current_topic_start_idx:],
                idf=idf,
            )
            topics.append(topic)

        return topics

    def _create_topic_chunk(
        self,
        topic_idx: int,
        turns: list[dict[str, Any]],
        start_idx: int,
        end_idx: int,
        turn_tokens: list[list[str]],
        idf: dict[str, float],
    ) -> TopicChunk:
        """Create a topic chunk from turns.

        Args:
            topic_idx: Topic index.
            turns: Turns in this topic.
            start_idx: Start turn index.
            end_idx: End turn index.
            turn_tokens: Tokenized turns.
            idf: IDF dictionary.

        Returns:
            TopicChunk instance.
        """
        if not turns:
            return TopicChunk(
                id=f"topic_{topic_idx}",
                start=0.0,
                end=0.0,
            )

        tfidf = compute_tfidf(chain.from_iterable(turn_tokens), idf)
        keywords = nlargest(10, tfidf, key=tfidf.__getitem__)

        # Collect turn IDs and speaker IDs
        turn_ids = [t.get("id", f"turn_{i}") for i, t in enumerate(turns, start_idx)]
        speaker_ids = list(dict.fromkeys(t["speaker_id"] for t in turns if t.get("speaker_id")))

        # Concatenate text
        summary_text = " ".join(t.get("text", "") for t in turns)
        if len(summary_text) > 500:
            summary_text = summary_text[:497] + "..."

        return TopicChunk(
            id=f"topic_{topic_idx}",
            start=turns[0].get("start", 0.0),
            end=turns[-1].get("end", 0.0),
            turn_ids=turn_ids,
            turn_range=(start_idx, end_idx),
            summary_text=summary_text,
            keywords=keywords,
            speaker_ids=speaker_ids,
        )

    def get_keywords(
        self,
        text: str,
        top_k: int = 10,
        idf: dict[str, float] | None = None,
    ) -> list[str]:
        """Extract top keywords from text.

        Args:
            text: Text to analyze.
            top_k: Number of keywords to return.
            idf: Optional pre-computed IDF dictionary.

        Returns:
            List of top keywords.
        """
        tokens = tokenize(text, self._stopwords)

        if idf is None:
            # Use TF only if no IDF provided
            tf = compute_tf(tokens)
            sorted_terms = sorted(tf.items(), key=lambda x: x[1], reverse=True)
        else:
            tfidf = compute_tfidf(tokens, idf)
            sorted_terms = sorted(tfidf.items(), key=lambda x: x[1], reverse=True)

        return [term for term, _ in sorted_terms[:top_k]]


class StreamingTopicSegmenter:
    """Segment completed turns using two lexical windows and incremental IDF.

    The rolling history contains only the last two windows of tokenized turns.
    Vocabulary counts, the open topic and the requested topic output survive
    until reset. The segmenter never needs the original turn dictionaries.
    """

    def __init__(
        self,
        config: TopicSegmentationConfig | None = None,
        on_boundary: Any | None = None,
    ):
        self.config = config or TopicSegmentationConfig()
        self._on_boundary = on_boundary
        self._stopwords = self.config.get_stopwords()
        self.reset()

    def reset(self) -> None:
        """Start a new conversation without modifying previously returned topics."""
        self._width = self.config.window_size_turns
        self._history: deque[list[str]] = deque(maxlen=2 * self._width)
        self._idf = StreamingIDF()
        self._topics: list[TopicChunk] = []
        self._open: TopicChunk | None = None
        self._counts: Counter[str] = Counter()
        self._speakers: set[str] = set()

    def add_turn(self, turn: dict[str, Any]) -> TopicBoundaryPayload | None:
        """Incorporate one turn and report the boundary immediately before it, if any."""
        if not self.config.enabled:
            return None

        text = turn.get("text", "")
        tokens = tokenize(text, self._stopwords)
        index = self._idf.seen
        # The tenth turn contributes to IDF before this decision. Both
        # comparison windows still end immediately before the arriving turn.
        self._idf.add(tokens)
        start = turn.get("start", 0.0)
        turn_id = turn.get("id", f"turn_{index}")
        payload = self._check_boundary(turn_id, start)
        self._history.append(tokens)
        self._counts.update(tokens)
        if self._open is None:
            self._open = TopicChunk(
                id=f"topic_{len(self._topics)}",
                start=start,
                end=start,
                turn_range=(index, index),
            )
        topic = self._open
        topic.end = turn.get("end", 0.0)
        topic.turn_range = (topic.turn_range[0], index)
        remaining = 500 - len(topic.summary_text)
        if remaining:
            separator = " " if topic.turn_ids else ""
            topic.summary_text += (separator + text[:remaining])[:remaining]
        topic.turn_ids.append(turn_id)
        speaker = turn.get("speaker_id")
        if speaker and speaker not in self._speakers:
            self._speakers.add(speaker)
            topic.speaker_ids.append(speaker)

        if payload is not None and self._on_boundary is not None:
            try:
                self._on_boundary(payload)
            except Exception:
                pass  # An observer cannot cancel an accepted turn.
        return payload

    def _check_boundary(self, turn_id: str, start: float) -> TopicBoundaryPayload | None:
        topic = self._open
        if (
            topic is None
            or len(self._history) < 2 * self._width
            or len(topic.turn_ids) < self.config.min_turns_for_topic
        ):
            return None
        duration = start - topic.start
        if duration < self.config.min_topic_duration_sec:
            return None

        left = islice(self._history, self._width)
        right = islice(self._history, self._width, None)
        previous = compute_tfidf(chain.from_iterable(left), self._idf)
        current = compute_tfidf(chain.from_iterable(right), self._idf)
        similarity = cosine_similarity(previous, current)
        if (
            similarity >= self.config.similarity_threshold
            and duration < self.config.max_topic_duration_sec
        ):
            return None

        self.close_current_topic()
        return TopicBoundaryPayload(
            previous_topic_id=topic.id,
            new_topic_id=f"topic_{len(self._topics)}",
            boundary_turn_id=turn_id,
            boundary_time=start,
            similarity_score=similarity,
            keywords_previous=nlargest(5, previous, key=previous.__getitem__),
            keywords_new=nlargest(5, current, key=current.__getitem__),
        )

    @property
    def topic_count(self) -> int:
        """Count completed topics and the current topic without copying their contents."""
        return len(self._topics) + int(self._open is not None)

    def _current_keywords(self) -> list[str]:
        weights = weight_counts(self._counts, self._idf)
        return nlargest(10, weights, key=weights.__getitem__)

    def snapshot(self) -> list[TopicChunk]:
        """Return independent copies, including the open topic, without closing it."""
        topics = [self._copy_topic(topic) for topic in self._topics]
        if self._open is not None:
            topics.append(self._copy_topic(self._open, self._current_keywords()))
        return topics

    @staticmethod
    def _copy_topic(topic: TopicChunk, keywords: list[str] | None = None) -> TopicChunk:
        return replace(
            topic,
            turn_ids=list(topic.turn_ids),
            speaker_ids=list(topic.speaker_ids),
            keywords=list(topic.keywords) if keywords is None else keywords,
        )

    def close_current_topic(self, end_time: float | None = None) -> TopicChunk | None:
        """Close the open topic once, optionally overriding its last turn's end time."""
        topic = self._open
        if topic is None:
            return None
        if end_time is not None:
            topic.end = end_time
        topic.keywords = self._current_keywords()
        self._topics.append(topic)
        self._open = None
        self._counts.clear()
        self._speakers.clear()
        return topic

    def finalize(self) -> list[TopicChunk]:
        """Close any outstanding topic and return the topics in conversation order."""
        self.close_current_topic()
        return list(self._topics)


__all__ = [
    "TopicSegmenter",
    "StreamingTopicSegmenter",
    "TopicSegmentationConfig",
    "TopicChunk",
    "TopicBoundaryPayload",
    "tokenize",
    "compute_tf",
    "compute_idf",
    "compute_tfidf",
    "cosine_similarity",
]
