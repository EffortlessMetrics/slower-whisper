"""The file, in-memory and CLI import paths must agree on what was committed."""

from __future__ import annotations

import copy
import json
import sqlite3
from concurrent.futures import ThreadPoolExecutor

import pytest

from transcription import cli, writers
from transcription.models import Segment, Transcript, Turn, Word
from transcription.store import (
    ConversationStore,
    DuplicateHandling,
    IngestError,
    IngestOptions,
    SchemaVersionError,
    StoreQuery,
    TextQuery,
)


def example(text="previous"):
    return Transcript(
        file_name="sample.wav",
        language="en",
        segments=[
            Segment(
                1,
                0,
                1,
                text,
                speaker={"id": "spk_1", "confidence": 0.95},
                audio_state={"energy": 42},
                words=[Word(text, 0.1, 0.9, 0.92, "spk_1")],
            )
        ],
        turns=[Turn("turn_1", "spk_1", [1], 0, 1, text)],
        annotations={
            "semantic": {
                "actions": [{"text": text, "segment_ids": [1], "speaker_id": "spk_1"}],
            },
        },
    )


def rows(store, sql):
    return [tuple(row) for row in store._get_conn().execute(sql)]


def test_incompatible_schema_closes_the_failed_connection(tmp_path, monkeypatch):
    path = tmp_path / "newer.db"
    with ConversationStore(path) as store:
        store._get_conn().execute(
            "UPDATE store_meta SET value = '999' WHERE key = 'schema_version'"
        )
    opened = []
    original = ConversationStore._init_schema

    def observe(store):
        opened.append(store._get_conn())
        original(store)

    monkeypatch.setattr(ConversationStore, "_init_schema", observe)
    with pytest.raises(SchemaVersionError):
        ConversationStore.open(path)
    (connection,) = opened
    with pytest.raises(sqlite3.ProgrammingError, match="closed"):
        connection.execute("SELECT 1")


def test_json_and_memory_import_share_fields_options_and_receipts(tmp_path):
    path = tmp_path / "meeting.json"
    doc = example()
    original = copy.deepcopy(doc)
    options = IngestOptions(generate_transcript_id=False)
    with ConversationStore(tmp_path / "memory.db") as memory:
        first = memory.ingest_transcript(doc, options)
        assert doc == original
        assert memory.stats()["speaker_count"] == 1
        writers.write_json(doc, path)
        with ConversationStore(tmp_path / "file.db") as files:
            imported = files.ingest(path, options)
            assert options.source_path is None
            assert imported.transcript_id == first.transcript_id
            assert files.search(StoreQuery()) == memory.search(StoreQuery())
            for table in ("words", "turns", "action_items"):
                assert rows(files, f"SELECT COUNT(*) FROM {table}") == [(1,)]
                assert rows(memory, f"SELECT COUNT(*) FROM {table}") == [(1,)]
            skipped = files.ingest_transcript(doc, options)
            assert skipped.status == "skipped"
            assert rows(files, "SELECT receipt_id, status FROM receipts ORDER BY id") == [
                (imported.receipt_id, "success"),
                (skipped.receipt_id, "skipped"),
            ]


@pytest.mark.parametrize("mode", ["file", "memory"])
def test_optional_fields_can_be_omitted_from_both_import_paths(tmp_path, mode):
    options = IngestOptions(store_words=False, store_audio_state=False, extract_annotations=False)
    with ConversationStore(tmp_path / "store.db") as store:
        if mode == "file":
            path = tmp_path / "meeting.json"
            writers.write_json(example(), path)
            result = store.ingest(path, options)
        else:
            result = store.ingest_transcript(example(), options)
        assert result.action_item_count == 0
        assert store.search(StoreQuery())[0]["audio_state"] is None
        assert rows(store, "SELECT * FROM words") == []
        assert rows(store, "SELECT * FROM action_items") == []


def test_replace_reindexes_one_recording_and_keeps_linked_receipts(tmp_path):
    path = tmp_path / "meeting.json"
    database = tmp_path / "private" / "store.db"
    writers.write_json(example(), path)
    args = ["store", "ingest", str(path), "--store", str(database)]
    assert cli.main([*args, "--tags", " original,review,review "]) == 0
    writers.write_json(example("replacement"), path)
    assert cli.main(args) == 0
    assert cli.main([*args, "--on-duplicate", "error"]) == 1
    with ConversationStore(database) as store:
        assert store.search(StoreQuery())[0]["text"] == "previous"
        assert rows(store, "SELECT normalized_json FROM annotations") == [
            ('["original", "review"]',)
        ]
    assert cli.main([*args, "--on-duplicate", "replace", "--tags", "current"]) == 0
    with ConversationStore(database) as store:
        assert store.stats()["transcript_count"] == 1
        assert store.search(StoreQuery(text=TextQuery("previous"))) == []
        assert len(store.search(StoreQuery(text=TextQuery("replacement")))) == 1
        assert rows(store, "SELECT word FROM words") == [("replacement",)]
        assert rows(store, "SELECT text FROM turns") == [("replacement",)]
        assert rows(store, "SELECT text FROM action_items") == [("replacement",)]
        assert rows(store, "SELECT normalized_json FROM annotations") == [('["current"]',)]
        assert rows(store, "SELECT COUNT(transcript_id) FROM receipts") == [(3,)]


def test_late_failure_rolls_back_replacement_including_indexes(tmp_path):
    path = tmp_path / "meeting.json"
    writers.write_json(example(), path)
    with ConversationStore(tmp_path / "store.db") as store:
        store.ingest_file(path, tags=["original"])
        replacement = writers.transcript_to_dict(example("replacement"))
        replacement["segments"] *= 2  # Duplicate ID after the first row has been inserted.
        path.write_text(json.dumps(replacement), encoding="utf-8")
        with pytest.raises(IngestError, match="Database error"):
            store.ingest_file(path, on_duplicate=DuplicateHandling.REPLACE)
        assert store.search(StoreQuery(text=TextQuery("replacement"))) == []
        assert len(store.search(StoreQuery(text=TextQuery("previous")))) == 1
        assert rows(store, "SELECT word FROM words") == [("previous",)]
        assert rows(store, "SELECT text FROM action_items") == [("previous",)]
        assert rows(store, "SELECT normalized_json FROM annotations") == [('["original"]',)]
        assert rows(store, "SELECT COUNT(*) FROM receipts") == [(1,)]


@pytest.mark.parametrize("payload", [[], {}, {"segments": None}, {"segments": [{}]}])
def test_invalid_documents_cannot_replace_a_recording(tmp_path, payload):
    path = tmp_path / "meeting.json"
    writers.write_json(example(), path)
    with ConversationStore(tmp_path / "store.db") as store:
        store.ingest_file(path)
        path.write_text(json.dumps(payload), encoding="utf-8")
        with pytest.raises(IngestError):
            store.ingest_file(path, on_duplicate=DuplicateHandling.REPLACE)
        assert store.stats()["segment_count"] == 1


@pytest.mark.parametrize(
    "invalid",
    [
        {"id": "bad"},
        {"id": True},
        {"id": -1},
        {"start": False},
        {"start": 2, "end": 1},
        {"start": -1},
        {"end": "invalid"},
        {"end": float("inf")},
        {"end": float("nan")},
        {"words": "previous"},
        {"words": [None]},
        {"words": [{"word": "token", "end": -1}]},
    ],
)
def test_malformed_rows_cannot_replace_searchable_data(tmp_path, invalid):
    path = tmp_path / "meeting.json"
    writers.write_json(example(), path)
    with ConversationStore(tmp_path / "store.db") as store:
        store.ingest_file(path)
        replacement = writers.transcript_to_dict(example("replacement"))
        replacement["segments"][0].update(invalid)
        path.write_text(json.dumps(replacement), encoding="utf-8")
        with pytest.raises(IngestError, match="segment 0"):
            store.ingest_file(path, on_duplicate=DuplicateHandling.REPLACE)
        (hit,) = store.search(StoreQuery(text=TextQuery("previous")))
        assert (hit["text"], hit["start_time"], hit["end_time"]) == ("previous", 0, 1)
        assert rows(store, "SELECT COUNT(*) FROM receipts") == [(1,)]


@pytest.mark.parametrize("key", [1, -1, True, 3.0])
def test_invalid_ids_report_ingest_error_without_changing_the_store(tmp_path, key):
    doc = example("new")
    doc.segments.append(Segment(key, 1, 2, "second"))
    with ConversationStore(tmp_path / "store.db") as store:
        store.ingest_transcript(example())
        with pytest.raises(IngestError, match="segment at index 1"):
            store.ingest_transcript(doc)
        assert [hit["text"] for hit in store.search(StoreQuery())] == ["previous"]
        assert rows(store, "SELECT COUNT(*) FROM receipts") == [(1,)]


def test_invalid_times_rejected_for_in_memory_ingestion(tmp_path):
    doc = example()
    doc.segments[0].start = float("nan")
    with ConversationStore(tmp_path / "store.db") as store:
        with pytest.raises(IngestError, match="timestamps"):
            store.ingest_transcript(doc)
        assert not store.search(StoreQuery())


def test_segment_id_outside_sqlite_range_preserves_existing_recording(tmp_path):
    path = tmp_path / "meeting.json"
    writers.write_json(example(), path)
    with ConversationStore(tmp_path / "store.db") as store:
        store.ingest_file(path)
        replacement = writers.transcript_to_dict(example("replacement"))
        replacement["segments"][0]["id"] = 1 << 63
        path.write_text(json.dumps(replacement), encoding="utf-8")
        with pytest.raises(IngestError, match="Invalid transcript data") as failure:
            store.ingest_file(path, on_duplicate=DuplicateHandling.REPLACE)
        assert isinstance(failure.value.__cause__, OverflowError)
        assert store.search(StoreQuery(text=TextQuery("replacement"))) == []
        assert len(store.search(StoreQuery(text=TextQuery("previous")))) == 1
        assert rows(store, "SELECT COUNT(*) FROM receipts") == [(1,)]


def test_concurrent_imports_commit_only_one_copy(tmp_path):
    path = tmp_path / "meeting.json"
    writers.write_json(example(), path)
    with ConversationStore(tmp_path / "store.db") as store, ThreadPoolExecutor(4) as pool:
        assert sorted(pool.map(store.ingest_file, [path] * 8)) == [0] * 7 + [1]
        assert store.stats()["segment_count"] == 1
        assert rows(store, "SELECT COUNT(*) FROM receipts") == [(8,)]


def test_legacy_documents_accept_nullable_lists_and_count_aligned_words(tmp_path):
    path = tmp_path / "legacy.json"
    recording = {
        "file_name": "legacy.wav",
        "segments": [
            {"text": "Hello", "speaker": "one", "words": None},
            {"text": "word", "words": [{"word": "wo"}, {"word": "rd"}]},
        ],
        "speakers": None,
        "turns": None,
        "annotations": None,
    }
    path.write_text(json.dumps(recording), encoding="utf-8")
    with ConversationStore(tmp_path / "store.db") as store:
        result = store.ingest(path)
        assert result.segment_count == 2 and result.word_count == 3
        assert result.speaker_count == 1
        assert store.stats()["speaker_count"] == 1
        assert rows(store, "SELECT word FROM words ORDER BY word_index") == [("wo",), ("rd",)]


@pytest.mark.parametrize("raw", [b"invalid", b"\xff", b'{"file": 4, "segments": []}'])
def test_invalid_file_reports_ingestion_error(tmp_path, raw):
    path = tmp_path / "invalid.json"
    path.write_bytes(raw)
    with ConversationStore(tmp_path / "store.db") as store:
        with pytest.raises(IngestError):
            store.ingest(path)
        assert store.stats()["transcript_count"] == 0
        assert rows(store, "SELECT * FROM receipts") == []
