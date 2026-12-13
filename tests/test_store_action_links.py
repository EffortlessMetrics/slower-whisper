"""Action listings, legacy JSON, segment search and exports must cite the same passages."""

import json

import pytest

from transcription import cli
from transcription.models import Segment, Transcript
from transcription.store import (
    ConversationStore,
    DateRangeQuery,
    SemanticQuery,
    SpeakerQuery,
    StoreQuery,
    TextQuery,
    TimeRangeQuery,
    TranscriptQuery,
)


def recording(name="clip.wav", links=None):
    action = {"text": "Call back"}
    if links is not None:
        action["segment_ids"] = links
    return Transcript(
        name,
        "en",
        [Segment(key, i, i + 1, f"passage {key}") for i, key in enumerate((0, 1, 12))],
        annotations={"semantic": {"actions": [action]}},
    )


def query(present=True, **kwargs):
    return StoreQuery(semantic=SemanticQuery(has_action_items=present), **kwargs)


@pytest.mark.parametrize("links", [None, [], [0], [12, 0], [12, 1, 12]])
def test_cli_never_invents_a_link_to_zero(tmp_path, capsys, links):
    path = tmp_path / "store.db"
    with ConversationStore(path) as store:
        result = store.ingest_transcript(recording(links=links))
        (row,) = store.get_action_items()
        (action,) = store.list_actions()
        expected = f"{result.transcript_id}:{links[0]}" if links else ""
        assert row["segment_ids"] == (links or [])
        assert action.source_entry_id == expected
        assert action.source_file == "clip.wav"
    assert cli.main(["store", "actions", "list", "--store", str(path), "--format", "json"]) == 0
    (saved,) = json.loads(capsys.readouterr().out)
    assert saved["source_entry_id"] == expected
    assert saved["source_file"] == "clip.wav"


@pytest.mark.parametrize(
    "bad", ["[true]", "[false]", '["1"]', "[1.0]", "[99]", "[[]]", '{"a":1}', "1", "broken"]
)
def test_legacy_values_cannot_claim_a_passage(tmp_path, bad):
    with ConversationStore(tmp_path / "store.db") as store:
        store.ingest_transcript(recording())
        connection = store._get_conn()
        connection.execute("UPDATE action_items SET segment_ids_json=?", (bad,))
        assert store.search(query()) == []
        assert len(store.search(query(False))) == 3
        assert store.get_action_items()[0]["segment_ids"] == []
        assert store.list_actions()[0].source_entry_id == ""
        assert connection.execute("SELECT segment_ids_json FROM action_items").fetchone()[0] == bad


def test_mixed_links_keep_order_and_match_only_their_own_recording(tmp_path):
    with ConversationStore(tmp_path / "store.db") as store:
        first = store.ingest_transcript(recording("one.wav", [1]))
        second = store.ingest_transcript(recording("two.wav", [12]))
        db = store._get_conn()
        db.execute(
            "UPDATE action_items SET segment_ids_json=? WHERE transcript_id=?",
            ('[91, "1", true, 12, 0, 12]', first.transcript_id),
        )
        (row,) = store.get_action_items(transcript_id=first.transcript_id)
        assert row["segment_ids"] == [12, 0, 12]
        actions = {a.source_file: a.source_entry_id for a in store.list_actions()}
        assert actions == {
            "one.wav": f"{first.transcript_id}:12",
            "two.wav": f"{second.transcript_id}:12",
        }
        expected = {("one.wav", "passage 0"), ("one.wav", "passage 12"), ("two.wav", "passage 12")}
        for text in (None, TextQuery("passage")):
            matches = store.search(query(text=text))
            assert len(matches) == 3
            assert {(hit["file_name"], hit["text"]) for hit in matches} == expected
        subset = TranscriptQuery(transcript_ids=[first.transcript_id])
        output = tmp_path / "out.jsonl"
        selection = query(transcripts=subset, order_by="segment_index", limit=1, offset=1)
        store.export_jsonl(str(output), selection)
        (hit,) = [json.loads(line) for line in output.read_text().splitlines()]
        assert hit["transcript_id"] == first.transcript_id
        assert hit["segment_index"] == 12
        remaining = store.search(query(False))
        assert {(hit["file_name"], hit["text"]) for hit in remaining} == {
            ("one.wav", "passage 1"),
            ("two.wav", "passage 1"),
            ("two.wav", "passage 0"),
        }


def test_same_second_actions_page_newest_first_and_keep_their_links(tmp_path):
    with ConversationStore(tmp_path / "store.db") as store:
        transcript = recording()
        transcript.annotations["semantic"]["actions"] = [
            {"text": str(i), "segment_ids": [i]} for i in (0, 1, 12)
        ]
        store.ingest_transcript(transcript)
        store._get_conn().execute("UPDATE action_items SET created_at='2026-01-01 12:00:01'")
        page = store.get_action_items(limit=2, status="open")
        assert [item["segment_ids"] for item in page] == [[12], [1]]
        assert store.get_action_items(limit=2, offset=2)[0]["segment_ids"] == [0]
        assert store.complete_action(str(page[0]["action_id"]))
        assert store.get_action_items(status="completed")[0]["segment_ids"] == [12]


def measure_steps(store, read):
    steps = 0

    def count():
        nonlocal steps
        steps += 1
        return 0

    connection = store._get_conn()
    connection.set_progress_handler(count, 50)
    try:
        result = read()
    finally:
        connection.set_progress_handler(None, 0)
    return result, steps


def search_steps(store, selection, expected):
    rows, steps = measure_steps(store, lambda: store.search(selection))
    assert len(rows) == expected
    return steps


def test_action_page_does_not_resolve_references_for_discarded_rows(tmp_path):
    with ConversationStore(tmp_path / "store.db") as store:
        transcript = recording()
        transcript.annotations["semantic"]["actions"] = [
            {"text": str(i), "segment_ids": [1]} for i in range(100)
        ]
        store.ingest_transcript(transcript)
        db = store._get_conn()
        db.execute("UPDATE action_items SET created_at='2026-01-01 12:00:01'")

        def page():
            return store.get_action_items(limit=3, offset=2)

        expected, before = measure_steps(store, page)
        assert [item["text"] for item in expected] == ["97", "96", "95"]
        # Expand the citations of both the skipped newer rows and all older rows.
        db.execute(
            "UPDATE action_items SET segment_ids_json=? WHERE text NOT IN ('97','96','95')",
            (json.dumps([12, 1, 0] * 100),),
        )
        result, after = measure_steps(store, page)
        assert result == expected
        assert 0 < after < 2 * before


@pytest.mark.parametrize("present", [True, False])
def test_action_filter_does_not_walk_every_action_for_each_segment(tmp_path, present):
    def measure(size):
        with ConversationStore(tmp_path / f"{size}.db") as store:
            transcript = recording()
            transcript.segments = [Segment(i, i, i + 1, "voice") for i in range(size)]
            transcript.annotations["semantic"]["actions"] = [
                {"text": "call", "segment_ids": [i]} for i in range(0, size, 2)
            ]
            store.ingest_transcript(transcript)
            return search_steps(store, query(present, limit=size), size // 2)

    # Count SQLite instructions. The dataset grows fourfold in both dimensions.
    small = measure(128)
    assert 0 < small < measure(512) < 8 * small


@pytest.mark.parametrize("present", [True, False])
def test_scoped_search_skips_actions_from_unrelated_recordings(tmp_path, present):
    with ConversationStore(tmp_path / "store.db") as store:
        transcript = recording(links=[1])
        for segment in transcript.segments[1:]:
            segment.text = "Exact phrase"
            segment.speaker = {"id": "spk_1"}
            segment.start += 100
            segment.end += 100
        store.ingest_transcript(transcript)
        by_name = TranscriptQuery(file_names=["clip.wav"])
        words = TextQuery("Exact phrase", case_sensitive=True)
        selections = [
            (query(present, transcripts=by_name), 1 if present else 2),
            (query(present, text=words), 1),
            (query(present, speakers=SpeakerQuery(speaker_ids=["spk_1"])), 1),
            (query(present, time_range=TimeRangeQuery(start=100, end=104)), 1),
        ]
        before = [search_steps(store, selection, n) for selection, n in selections]
        for i in range(20):
            other = recording(f"other-{i}.wav")
            other.annotations["semantic"]["actions"] = [
                {"text": "call", "segment_ids": [0, 1, 12]} for _ in range(20)
            ]
            store.ingest_transcript(other)
        for (selection, n), steps in zip(selections, before, strict=True):
            assert 0 < search_steps(store, selection, n) < 10 * steps
        combined = query(
            present,
            transcripts=by_name,
            text=words,
            date_range=DateRangeQuery(after="2000-01-01"),
            time_range=TimeRangeQuery(start=1),
            speakers=SpeakerQuery(speaker_ids=["A"], exclude=True),
        )
        (row,) = store.search(combined)
        assert row["segment_index"] == (1 if present else 12)
