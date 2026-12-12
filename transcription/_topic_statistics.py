"""Sparse TF-IDF statistics for batch and incremental topic decisions."""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Iterable, Iterator, Mapping


def _weight(documents: int, frequency: int) -> float:
    return math.log((documents + 1) / (frequency + 1)) + 1


class StreamingIDF(Mapping[str, float]):
    """Expose the same weights as a full rebuild after each group of ten turns."""

    def __init__(self) -> None:
        self.seen = 0
        self._published = 0
        self._counts: Counter[str] = Counter()
        self._pending: Counter[str] = Counter()
        self._cache: dict[str, float] = {}

    def add(self, tokens: list[str]) -> None:
        self.seen += 1
        self._pending.update(set(tokens))
        if self.seen % 10 == 0:
            self._counts.update(self._pending)
            self._pending.clear()
            self._published = self.seen
            self._cache.clear()

    def __getitem__(self, term: str) -> float:
        if term not in self._cache:
            frequency = self._counts[term]
            if not frequency:
                raise KeyError(term)
            self._cache[term] = _weight(self._published, frequency)
        return self._cache[term]

    def __iter__(self) -> Iterator[str]:
        return iter(self._counts)

    def __len__(self) -> int:
        return len(self._counts)


def weight_counts(counts: Counter[str], idf: Mapping[str, float]) -> dict[str, float]:
    """Use first-appearance order for ties in the top terms."""
    total = counts.total()
    return {term: count / total * idf.get(term, 1.0) for term, count in counts.items()}


def compute_tf(tokens: list[str]) -> dict[str, float]:
    """Compute term frequency for tokens.

    Args:
        tokens: List of tokens.

    Returns:
        Dictionary mapping token to TF score.
    """
    if not tokens:
        return {}

    counts = Counter(tokens)
    total = len(tokens)
    return {term: count / total for term, count in counts.items()}


def compute_idf(documents: list[list[str]]) -> dict[str, float]:
    """Compute inverse document frequency across documents.

    Args:
        documents: List of tokenized documents.

    Returns:
        Dictionary mapping token to IDF score.
    """
    if not documents:
        return {}

    n_docs = len(documents)
    doc_freq: Counter[str] = Counter()

    for doc in documents:
        doc_freq.update(set(doc))

    # IDF with smoothing: log((N + 1) / (df + 1)) + 1
    return {term: _weight(n_docs, freq) for term, freq in doc_freq.items()}


def compute_tfidf(tokens: Iterable[str], idf: Mapping[str, float]) -> dict[str, float]:
    """Compute TF-IDF scores for tokens.

    Args:
        tokens: Iterable of tokens.
        idf: Pre-computed IDF dictionary.

    Returns:
        Dictionary mapping token to TF-IDF score.
    """
    return weight_counts(Counter(tokens), idf)


def cosine_similarity(vec1: dict[str, float], vec2: dict[str, float]) -> float:
    """Compute cosine similarity between two sparse vectors.

    Args:
        vec1: First vector as {term: weight}.
        vec2: Second vector as {term: weight}.

    Returns:
        Cosine similarity (0.0 to 1.0).
    """
    if not vec1 or not vec2:
        return 0.0

    # Probe the larger vector without copying either key set. Sum the shared
    # terms accurately regardless of hash randomization or operand order.
    if len(vec1) > len(vec2):
        vec1, vec2 = vec2, vec1
    dot_product = math.fsum(value * vec2[key] for key, value in vec1.items() if key in vec2)
    if not dot_product:
        return 0.0

    # Compute magnitudes
    mag1 = math.sqrt(sum(v**2 for v in vec1.values()))
    mag2 = math.sqrt(sum(v**2 for v in vec2.values()))

    if mag1 == 0 or mag2 == 0:
        return 0.0

    return dot_product / (mag1 * mag2)
