"""Compare incremental topic decisions with a full-history calculation."""

from __future__ import annotations

import gc
import math
import random
import weakref
from collections import Counter

import pytest

from transcription._topic_statistics import StreamingIDF
from transcription.topic_segmentation import (
    StreamingTopicSegmenter,
    TopicSegmentationConfig,
    TopicSegmenter,
    cosine_similarity,
    tokenize,
)


def _idf(documents):
    doc_counts = Counter(token for row in documents for token in set(row))
    n = len(documents)
    return {term: math.log((n + 1) / (count + 1)) + 1 for term, count in doc_counts.items()}


def _weights(rows, idf):
    tokens = [token for row in rows for token in row]
    return {k: n / len(tokens) * idf.get(k, 1) for k, n in Counter(tokens).items()}


def _similarity(left, right):
    shared = left.keys() & right.keys()
    if not shared:
        return 0.0
    top = sum(left[k] * right[k] for k in shared)
    return top / (math.hypot(*left.values()) * math.hypot(*right.values()))


def _top(weights, limit):
    return sorted(weights, key=weights.__getitem__, reverse=True)[:limit]


def test_idf_reads_each_turn_once_and_keeps_the_ten_turn_schedule():
    visits = 0

    class Tokens(list):
        def __iter__(self):
            nonlocal visits
            visits += 1
            return super().__iter__()

    stream = StreamingIDF()
    documents = []
    for i in range(1, 1001):
        terms = [] if i % 7 == 0 else ["common", "common", f"rare-{i % 13}"]
        documents.append(terms)
        stream.add(Tokens(terms))
        if i < 30 or i % 100 == 0:
            expected = _idf(documents[: i // 10 * 10])
            assert len(stream) == len(expected)
            assert dict(stream) == expected
            assert stream.get("unseen", 1.0) == 1.0
    assert visits == 1000


@pytest.mark.parametrize("width", [1, 3, 5, 11])
def test_streaming_boundaries_and_closed_topics_match_document_history(width):
    rng = random.Random(4042)
    vocabulary = "asset manager cloud budget project money support problem invoice payment".split()
    config = TopicSegmentationConfig(
        window_size_turns=width,
        min_turns_for_topic=3,
        min_topic_duration_sec=3,
        max_topic_duration_sec=33,
        similarity_threshold=0.47,
    )
    events = []
    segmenter = StreamingTopicSegmenter(config, on_boundary=events.append)
    turns, documents, expected = [], [], []
    first = 0

    def close(end, weights):
        group = turns[first:end]
        expected.append(
            {
                "id": f"topic_{len(expected)}",
                "start": group[0]["start"],
                "end": group[-1]["end"],
                "turn_ids": [item["id"] for item in group],
                "turn_range": [first, end - 1],
                "summary_text": " ".join(item["text"] for item in group)[:500],
                "keywords": _top(_weights(documents[first:end], weights), 10),
                "speaker_ids": list(dict.fromkeys(item["speaker_id"] for item in group)),
            }
        )

    idf = {}
    for i in range(300):
        turn = {
            "id": f"t{i}",
            "speaker_id": f"s{(i * 7) % 4}",
            "start": i * 1.5,
            "end": i * 1.5 + 1,
            "text": " ".join(rng.choices(vocabulary, k=rng.randrange(12))),
        }
        turns.append(turn)
        documents.append(tokenize(turn["text"]))
        if len(documents) % 10 == 0:
            idf = _idf(documents)
        event = segmenter.add_turn(turn)
        duration = turn["start"] - turns[first]["start"]
        if i < width * 2 or i - first < 3 or duration < 3:
            assert event is None
            continue
        left = _weights(documents[i - width * 2 : i - width], idf)
        right = _weights(documents[i - width : i], idf)
        score = _similarity(left, right)
        if score >= config.similarity_threshold and duration < config.max_topic_duration_sec:
            assert event is None
            continue
        assert event is events[-1]
        assert event.previous_topic_id == f"topic_{len(expected)}"
        assert event.new_topic_id == f"topic_{len(expected) + 1}"
        assert event.boundary_turn_id == turn["id"]
        assert event.boundary_time == turn["start"]
        assert event.similarity_score == pytest.approx(score, abs=1e-14)
        assert event.keywords_previous == _top(left, 5)
        assert event.keywords_new == _top(right, 5)
        close(i, idf)
        first = i
    close(len(turns), idf)
    assert len(events) == len(expected) - 1
    assert [topic.to_dict() for topic in segmenter.finalize()] == expected
    assert [topic.to_dict() for topic in segmenter.finalize()] == expected


def test_long_open_topic_releases_turns_and_bounds_token_history():
    class Turn(dict):
        pass

    segmenter = StreamingTopicSegmenter(TopicSegmentationConfig(window_size_turns=3))
    refs = []
    text = "red blue suitcase " * 50
    for i in range(1200):
        turn = Turn(id=f"t{i}", start=0.0, end=1.0, text=text)
        refs.append(weakref.ref(turn))
        segmenter.add_turn(turn)
        del turn
    gc.collect()
    assert all(ref() is None for ref in refs)
    assert len(segmenter._history) == 6
    (topic,) = segmenter.finalize()
    assert topic.turn_range == (0, 1199)
    assert topic.summary_text == text[:500]
    assert topic.keywords == ["red", "blue", "suitcase"]
    assert len(topic.turn_ids) == 1200
    segmenter.reset()
    assert not segmenter._history and not segmenter._idf
    assert segmenter.finalize() == []
    assert len(topic.turn_ids) == 1200


def test_explicit_close_resets_duration_and_callback_failure_keeps_the_turn():
    events = []

    def observer(payload):
        events.append(payload)
        raise RuntimeError("observer unavailable")

    config = TopicSegmentationConfig(
        window_size_turns=1,
        min_topic_duration_sec=5,
        max_topic_duration_sec=10,
        min_turns_for_topic=1,
    )
    segmenter = StreamingTopicSegmenter(config, on_boundary=observer)
    for start in (0, 1):
        segmenter.add_turn({"start": start, "text": "music"})
    assert segmenter.close_current_topic(end_time=2).end == 2
    assert segmenter.close_current_topic() is None
    for start in (100, 101, 102):
        assert segmenter.add_turn({"start": start, "text": "budget"}) is None
    event = segmenter.add_turn({"start": 110, "text": "budget"})
    assert events == [event] and event.boundary_turn_id == "turn_5"
    topics = segmenter.finalize()
    assert [topic.turn_range for topic in topics] == [(0, 1), (2, 4), (5, 5)]
    assert [topic.start for topic in topics] == [0, 100, 110]


def test_speakers_follow_first_appearance_in_both_modes():
    turns = [{"speaker_id": s} for s in ("C", "A", "C", "", "B")]
    stream = StreamingTopicSegmenter()
    for turn in turns:
        stream.add_turn(turn)
    assert stream.finalize()[0].speaker_ids == ["C", "A", "B"]
    assert TopicSegmenter().segment(turns)[0].speaker_ids == ["C", "A", "B"]


def test_sparse_dot_product_probes_the_larger_vector_without_key_copies():
    class Sparse(dict):
        def keys(self):
            raise AssertionError("copied the vocabulary")

        def items(self):
            raise AssertionError("iterated the larger vector for shared terms")

    small = {"red": 0.25, "blue": 0.5}
    large = Sparse({f"term{i}": i / 1000 for i in range(1000)}, red=0.5)
    expected = 0.125 / (math.hypot(*small.values()) * math.hypot(*large.values()))
    assert cosine_similarity(small, large) == pytest.approx(expected)
    assert cosine_similarity(large, small) == pytest.approx(expected)
    assert cosine_similarity({"missing": 1}, large) == 0


def test_generated_turn_ids_match_boundaries_across_multiple_topics():
    config = TopicSegmentationConfig(
        window_size_turns=1,
        min_turns_for_topic=1,
        min_topic_duration_sec=0,
        max_topic_duration_sec=2,
    )
    turns = [{"start": i, "end": i + 1, "text": "billing"} for i in range(7)]
    turns[3]["id"] = "provided"
    expected = [["turn_0", "turn_1"], ["turn_2", "provided"], ["turn_4", "turn_5"], ["turn_6"]]
    stream = StreamingTopicSegmenter(config)
    events = [boundary for turn in turns if (boundary := stream.add_turn(turn))]
    assert [event.boundary_turn_id for event in events] == ["turn_2", "turn_4", "turn_6"]
    assert [topic.turn_ids for topic in stream.finalize()] == expected
    assert [topic.turn_ids for topic in TopicSegmenter(config).segment(turns)] == expected
