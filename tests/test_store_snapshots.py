"""Use real SQLite connections to verify transcript summaries and read snapshots."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from threading import Event

import pytest

from transcription import writers
from transcription.models import Segment, Transcript
from transcription.store import (
    ConversationStore,
    DuplicateHandling,
    IngestError,
    QueryFilter,
    StoreQuery,
    _ingest,
)
from transcription.store._query import Selection


def recording(name, speaker="one"):
    return Transcript(name, "en", [Segment(0, 0.0, 1.0, "first", speaker={"id": speaker})])


def test_recording_page_uses_one_statement_and_breaks_time_ties(tmp_path):
    with ConversationStore(tmp_path / "store.db") as store:
        for index in range(100):
            store.ingest_transcript(recording(f"file{index}.wav"))
        connection = store._get_conn()
        connection.execute("UPDATE transcripts SET ingested_at = '2026-01-01 00:00:00'")
        statements = []
        connection.set_trace_callback(statements.append)
        page = store.list_transcripts()
        connection.set_trace_callback(None)
        assert len(statements) == 1
        names = [row["file_name"] for row in page]
        assert names == [f"file{i}.wav" for i in reversed(range(100))]
        assert store.list_transcripts(limit=3, offset=88) == page[88:91]
        assert page[0]["speakers"] == ["one"]
        assert page[0]["speaker_count"] == 1
        assert not page[0]["has_annotations"]
        assert store.get_transcript(page[0]["transcript_id"]) == page[0]
        assert store.get_transcript("absent") is None


def test_summary_combines_labels_and_preserves_semantic_presence(tmp_path):
    with ConversationStore(tmp_path / "store.db") as store:
        doc = recording("labels.wav", "b")
        doc.speakers = [{"id": "c"}, {"id": "a"}]
        doc.segments.append(Segment(2, 1, 2, "second", speaker={"id": "c"}))
        doc.annotations = {"semantic": {"actions": [{"text": "first", "segment_ids": [0]}]}}
        saved = store.ingest_transcript(doc)
        summary = store.get_transcript(saved.transcript_id)
        assert summary["speakers"] == ["a", "b", "c"]
        assert summary["speaker_count"] == saved.speaker_count == 3
        assert summary["has_annotations"]
        assert summary["action_item_count"] == 1
        assert store.list_transcripts() == [summary]


def test_tags_alone_are_not_semantic_annotations(tmp_path):
    path = tmp_path / "plain.json"
    writers.write_json(Transcript("silent.wav", "en", []), path)
    with ConversationStore(tmp_path / "store.db") as store:
        store.ingest_file(path, tags=["meeting"])
        (row,) = store.list_transcripts()
        assert row["speakers"] == []
        assert row["speaker_count"] == 0
        assert not row["has_annotations"]


def test_page_and_total_keep_one_snapshot_across_another_writers_commit(tmp_path, monkeypatch):
    path = tmp_path / "store.db"
    with ConversationStore(path) as reader, ConversationStore(path) as writer:
        writer.ingest_transcript(recording("before.wav"))
        count = Selection.count

        def interleave(selection, connection):
            writer.ingest_transcript(recording("after.wav"))
            return count(selection, connection)

        monkeypatch.setattr(Selection, "count", interleave)
        result = reader.query(QueryFilter(limit=1))
        assert len(result.entries) == result.total_count == 1
        assert not reader._get_conn().in_transaction
        assert reader.stats()["segment_count"] == 2


@pytest.mark.parametrize("fail", [False, True])
def test_reader_sharing_a_connection_cannot_see_partial_replacement(tmp_path, monkeypatch, fail):
    path = tmp_path / "record.json"
    writers.write_json(recording("one.wav", "old"), path)
    with ConversationStore(tmp_path / "store.db") as store, ThreadPoolExecutor(2) as pool:
        store.ingest_file(path)
        writers.write_json(recording("one.wav", "new"), path)
        cleared = Event()
        resume = Event()
        attempted = Event()
        insert = _ingest._segments
        access = store._access

        def pause_after_clear(*args):
            cleared.set()
            assert resume.wait(timeout=10)
            if fail:
                raise ValueError("incomplete recording")
            insert(*args)

        @contextmanager
        def observe_reader():
            attempted.set()
            with access() as connection:
                yield connection

        monkeypatch.setattr(_ingest, "_segments", pause_after_clear)
        write = pool.submit(store.ingest_file, path, on_duplicate=DuplicateHandling.REPLACE)
        try:
            assert cleared.wait(timeout=10)
            monkeypatch.setattr(store, "_access", observe_reader)
            read = pool.submit(store.search, StoreQuery())
            assert attempted.wait(timeout=10)
            assert not read.done()
        finally:
            resume.set()
        if fail:
            with pytest.raises(IngestError, match="incomplete recording"):
                write.result(timeout=10)
        else:
            assert write.result(timeout=10) == 1
        (hit,) = read.result(timeout=10)
        assert hit["speaker_id"] == ("old" if fail else "new")
        assert not store._get_conn().in_transaction


def test_legacy_reconnect_and_vacuum_preserve_recordings(tmp_path):
    with ConversationStore(tmp_path / "store.db") as store:
        store.ingest_transcript(recording("retained.wav"))
        expected = store.list_transcripts()
        first = store._get_conn()
        store.close()
        assert store._get_conn() is not first
        store.vacuum()
        assert store.list_transcripts() == expected
