"""Compare indexed outcome groups to the original ordered, greedy merge."""

from __future__ import annotations

import random

import pytest

from transcription import _outcome_groups
from transcription.outcomes import Citation, Outcome, OutcomeProcessor


def item(i, title, *, kind="decision", score=0.5, source=None):
    quote = Citation(str(i if source is None else source), i, i + 1, None, title)
    return Outcome(kind, title, [quote], score, {"index": i})


def reference(items, threshold):
    """Small quadratic oracle. Keep comparisons independent of the index."""
    result = []
    for kind in dict.fromkeys(row.outcome_type for row in items):
        pending = [row for row in items if row.outcome_type == kind]
        while pending:
            first, *others = pending
            left = set(first.summary.lower().split())
            citations = list(first.citations)
            best = first
            pending = []
            for other in others:
                right = set(other.summary.lower().split())
                similarity = len(left & right) / (len(left | right) or 1)
                if similarity < threshold:
                    pending.append(other)
                    continue
                for quote in other.citations:
                    if not any(q.segment_id == quote.segment_id for q in citations):
                        citations.append(quote)
                if other.confidence > best.confidence:
                    best = other
            result.append(Outcome(kind, best.summary, citations, best.confidence, best.metadata))
    return result


@pytest.mark.parametrize("threshold", [0, 0.1, 1 / 3, 0.5, 2 / 3, 0.8, 1])
def test_group_order_titles_metadata_and_evidence_match_reference(threshold):
    rng = random.Random(8052)
    processor = OutcomeProcessor(similarity_threshold=threshold)
    words = ["Send", "send", "plan", "NOW", "now.", "café", "à"]
    for _ in range(50):
        rows = []
        for i in range(rng.randrange(40)):
            tokens = rng.choices(words, k=rng.randrange(8))
            row = item(
                i,
                "  ".join(tokens),
                kind=rng.choice(["question", "risk", "question"]),
                score=rng.choice([0.1, 0.4, 0.8]),
                source=rng.randrange(12),
            )
            rows.append(row)
        before = [row.to_dict() for row in rows]
        assert processor._deduplicate_outcomes(rows) == reference(rows, threshold)
        assert [row.to_dict() for row in rows] == before


def test_better_display_title_does_not_replace_the_original_match_key():
    rows = [
        item(0, "A B"),
        item(1, "A B C", score=0.9),
        item(2, "B C"),
        item(3, "B A C", score=0.9, source=0),
    ]
    a, b = OutcomeProcessor(similarity_threshold=0.5)._deduplicate_outcomes(rows)
    assert a.summary == "A B C" and a.metadata == {"index": 1}
    assert [c.segment_id for c in a.citations] == ["0", "1"]
    assert b.summary == "B C" and b.metadata == {"index": 2}


def test_sparse_records_need_no_full_comparisons(monkeypatch):
    def unexpected(*args):
        pytest.fail("A summary with one unique word out of three cannot reach 0.8")

    rows = [item(i, f"decision key{i} area{i % 4}") for i in range(1000)]
    monkeypatch.setattr(_outcome_groups, "jaccard", unexpected)
    assert OutcomeProcessor()._deduplicate_outcomes(rows) == rows


def test_long_citation_list_is_indexed_by_id():
    class CountedID(str):
        comparisons = 0
        __hash__ = str.__hash__

        def __eq__(self, other):
            CountedID.comparisons += 1
            return super().__eq__(other)

    rows = [item(i, "same decision") for i in range(1000)]
    for row in rows:
        row.citations[0].segment_id = CountedID(row.citations[0].segment_id)
    (group,) = OutcomeProcessor()._deduplicate_outcomes(rows)
    assert CountedID.comparisons < len(rows)
    assert [c.start_time for c in group.citations] == list(range(len(rows)))


def test_empty_tie_and_boundary_behavior():
    assert _outcome_groups.jaccard(set(), set()) == 0.0
    rows = [item(0, "A B"), item(1, "C D"), item(2, "C A")]
    first, second = OutcomeProcessor(similarity_threshold=1 / 3)._deduplicate_outcomes(rows)
    assert [c.segment_id for c in first.citations] == ["0", "2"]
    assert len(second.citations) == 1
