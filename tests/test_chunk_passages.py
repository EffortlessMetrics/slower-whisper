"""Generated retrieval chunks should include each original passage once."""

import json

import pytest

from transcription import TranscriptionConfig, load_transcript, save_transcript
from transcription.chunking import ChunkingConfig, build_chunks
from transcription.models import Segment, Transcript, Turn
from transcription.transcription_helpers import _maybe_build_chunks


def source():
    return Transcript(
        "meeting.wav",
        "en",
        [
            Segment(21, 0, 1, " First ", speaker={"id": "spk_0", "confidence": 1.0}),
            Segment(3, 1, 2, " two words ", speaker={"id": "spk_1", "confidence": 0.8}),
            Segment(1, 2, 3, " three. ", speaker={"id": "spk_1", "confidence": 0.8}),
        ],
        turns=[
            Turn("a", "spk_0", [21], 0, 1, "Edited"),
            {"id": "b", "speaker_id": "spk_1", "start": 1, "end": 3, "segment_ids": [3, 1]},
        ],
    )


def test_optional_turn_text_is_restored_before_joining_and_scoring(tmp_path):
    path = tmp_path / "meeting.json"
    save_transcript(source(), path)
    original = path.read_bytes()
    transcript = load_transcript(path, strict=True)
    (chunk,) = build_chunks(transcript, ChunkingConfig())
    assert chunk.text == "Edited two words three."
    assert chunk.segment_ids == [21, 3, 1]
    assert chunk.token_count_estimate == 5
    assert chunk.turn_ids == ["a", "b"]
    assert transcript.turns == json.loads(original)["turns"]
    assert path.read_bytes() == original


@pytest.mark.parametrize("text", [None, "", "   "])
def test_recovered_turn_size_drives_splits(text):
    transcript = source()
    transcript.turns[0].text = "a short sentence"
    transcript.turns[1]["text"] = text
    transcript.segments.append(Segment(0, 6, 7, "last"))
    transcript.turns.append(Turn("c", "spk_0", [0], 6, 7, "last"))
    chunks = build_chunks(transcript, ChunkingConfig(target_tokens=7))
    assert [(c.text, c.segment_ids) for c in chunks] == [
        ("a short sentence two words three.", [21, 3, 1]),
        ("last", [0]),
    ]


@pytest.mark.parametrize("position", [0, 1, 2])
def test_unlabelled_passages_survive_partial_diarization(position):
    transcript = source()
    transcript.turns = None
    for segment in transcript.segments:
        segment.speaker = {"id": "spk_0"}
    transcript.segments[position].speaker = None
    for _ in range(2):
        (chunk,) = build_chunks(transcript, ChunkingConfig())
        assert chunk.text == "First two words three."
        assert chunk.segment_ids == [21, 3, 1]
        assert chunk.speaker_ids == ["spk_0"]
        assert (chunk.start, chunk.end) == (0, 3)
        assert transcript.segments[position].speaker is None


@pytest.mark.parametrize("ids", [[3], [3, 3], [1, 3], [3, True], [3, 1.0], [3, 200]])
def test_incomplete_or_stale_turns_fall_back_to_passages_in_file_order(ids):
    transcript = source()
    transcript.turns[1]["segment_ids"] = ids
    (chunk,) = build_chunks(transcript, ChunkingConfig())
    assert chunk.segment_ids == [21, 3, 1]
    assert chunk.text == "First two words three."
    assert chunk.turn_ids == ["seg_21", "seg_3", "seg_1"]


@pytest.mark.parametrize("count,limit", [(4, 4), (14, 10), (25, 17)])
def test_the_token_budget_uses_the_same_rounding_as_the_written_estimate(count, limit):
    transcript = Transcript("meeting.wav", "en", [Segment(i, i, i + 1, "ok") for i in range(count)])
    chunks = build_chunks(transcript, ChunkingConfig(target_tokens=limit))
    assert [key for chunk in chunks for key in chunk.segment_ids] == list(range(count))
    for chunk in chunks:
        assert chunk.token_count_estimate == int(1.3 * len(chunk.text.split()))
        assert chunk.token_count_estimate <= limit


def test_cannot_build_chunks_with_ambiguous_passages():
    transcript = source()
    transcript.segments[2].id = 21
    with pytest.raises(ValueError, match="duplicate segment ID"):
        build_chunks(transcript, ChunkingConfig())
    assert transcript.chunks is None


def test_zero_pause_threshold_is_valid_through_the_transcription_pipeline():
    transcript = source()
    config = TranscriptionConfig(
        enable_chunking=True, chunk_target_duration_s=1, chunk_pause_split_threshold_s=0
    )
    _maybe_build_chunks(transcript, config)
    assert [(c.text, c.segment_ids) for c in transcript.chunks] == [
        ("Edited", [21]),
        ("two words three.", [3, 1]),
    ]


@pytest.mark.parametrize(
    "field,value",
    [
        ("target_tokens", 0),
        ("target_tokens", True),
        ("target_tokens", 2.5),
        ("target_duration_s", 0),
        ("target_duration_s", float("nan")),
        ("max_duration_s", -1),
        ("max_duration_s", float("inf")),
        ("pause_split_threshold_s", -1),
        ("pause_split_threshold_s", False),
        ("min_turn_gap_s", float("nan")),
    ],
)
def test_bad_chunk_limits_fail_before_processing(field, value):
    with pytest.raises(ValueError, match=field):
        ChunkingConfig(**{field: value})


def test_each_candidate_boundary_is_scored_at_most_once(monkeypatch):
    from transcription import chunking

    calls = 0
    score = chunking._compute_split_score

    def counted(*args):
        nonlocal calls
        calls += 1
        return score(*args)

    monkeypatch.setattr(chunking, "_compute_split_score", counted)
    segments = [Segment(i * 3, i, i + 1, f"part {i}") for i in range(30)]
    transcript = Transcript("meeting.wav", "en", segments, turns=[])
    config = ChunkingConfig(target_duration_s=3, max_duration_s=10, pause_split_threshold_s=1)
    chunks = build_chunks(transcript, config)
    assert [(c.start, c.end) for c in chunks] == [(0, 10), (10, 20), (20, 30)]
    assert 0 < calls <= len(segments) - 1
