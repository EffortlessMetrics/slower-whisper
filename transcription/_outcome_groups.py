"""First matching summary by word-set similarity, in encounter order."""

from __future__ import annotations


def jaccard(left: set[str], right: set[str]) -> float:
    """Preserve the outcome processor's zero score for two empty summaries."""
    if not left or not right:
        return 0.0
    common = len(left & right)
    return common / (len(left) + len(right) - common)


class SummaryIndex:
    """Index the first summary of each group, even if a later display title wins."""

    def __init__(self, threshold: float) -> None:
        self.threshold = threshold
        self._groups: list[set[str]] = []
        self._postings: dict[str, list[int]] = {}

    def group(self, summary: str) -> int:
        """Return the earliest matching group or register a new one."""
        words = set(summary.lower().split())
        if self._groups and self.threshold <= 0:
            return 0

        # Start with rare words. A group sharing none of the visited words
        # can have at most the remaining words in its intersection, and at
        # least all of this summary's words in its union.
        candidates: set[int] = set()
        ordered = sorted(words, key=lambda token: len(self._postings.get(token, ())))
        for seen, word in enumerate(ordered, 1):
            candidates.update(self._postings.get(word, ()))
            if (len(words) - seen) / len(words) < self.threshold:
                break

        for index in sorted(candidates):
            if jaccard(self._groups[index], words) >= self.threshold:
                return index

        index = len(self._groups)
        self._groups.append(words)
        for word in words:
            self._postings.setdefault(word, []).append(index)
        return index
