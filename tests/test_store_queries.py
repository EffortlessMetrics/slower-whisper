"""Check public store results against dates and labels saved at ingestion."""

from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from datetime import datetime

import pytest

from transcription import cli
from transcription.store import (
    ConversationStore,
    DateRangeQuery,
    QueryError,
    QueryFilter,
    SemanticQuery,
    SpeakerQuery,
    StoreError,
    StoreQuery,
    TextQuery,
    TimeRange,
)
from transcription.store._query import select


@pytest.fixture
def database(tmp_path):
    path = tmp_path / "project.db"
    with ConversationStore(path) as store:
        for name, when, tags in (
            ("first", "2025-01-01 00:00:00", ["planning"]),
            ("second", "2025-01-31 23:59:59", ["review", "planning"]),
            ("third", "2025-02-01 00:00:00", ["review"]),
        ):
            document = {
                "file": f"{name}.wav",
                "segments": [
                    {"id": 2, "text": 'Say "Hello" now', "speaker": "A", "start": 0, "end": 2},
                    {"id": 4, "text": "say hello later", "speaker": "B", "start": 2, "end": 4},
                ],
                "annotations": {
                    "topics": [{"name": "delivery", "start": 1, "end": 4}],
                    "semantic": {
                        "topics": ["schedule", {"label": "timeline"}],
                        "risk_tags": ["late"],
                        "intents": ["confirm"],
                        "sentiments": ["positive"],
                        "actions": [{"text": "call", "segment_ids": [4]}],
                    },
                },
            }
            source = tmp_path / f"{name}.json"
            source.write_text(json.dumps(document), encoding="utf-8")
            assert store.ingest_file(source, tags=tags) == 2
            store._get_conn().execute(
                "UPDATE transcripts SET ingested_at = ? WHERE file_name = ?",
                (when, document["file"]),
            )
    return path


def test_cli_combines_text_speaker_date_tags_and_timed_topic(database, capsys):
    query = [
        "store",
        "query",
        "hello",
        "--store",
        str(database),
        "--tag",
        "planning",
        "--tag",
        "review",
        "--speaker",
        "B",
        "--during",
        "2025-01-01-2025-01-31",
        "--topic",
        "delivery",
        "--format",
        "json",
    ]
    assert cli.main(query) == 0
    (entry,) = json.loads(capsys.readouterr().out)
    assert entry["source_file"] == "second.wav"
    assert entry["ingested_at"] == "2025-01-31T23:59:59"
    assert entry["tags"] == ["review", "planning"]
    assert entry["topics"] == ["delivery", "schedule", "timeline"]
    assert entry["id"].endswith(":4")
    assert cli.main([*query, "--tag", "missing"]) == 0
    assert json.loads(capsys.readouterr().out) == []


@pytest.mark.parametrize(
    ("period", "names"),
    [
        ("2025-01-01-2025-01-31", {"first.wav", "second.wav"}),
        ("2025-01-31-", {"second.wav", "third.wav"}),
        ("-2025-01-01", {"first.wav"}),
        ("2025-01-31-2025-01-31", {"second.wav"}),
        ("2024-01-01-2024-12-31", set()),
    ],
)
def test_date_boundaries_include_the_final_utc_day(database, period, names):
    with ConversationStore(database) as store:
        result = store.query(QueryFilter(time_range=TimeRange.parse(period)))
    assert result.total_count == 2 * len(names)
    assert {entry.source_file for entry in result.entries} == names


@pytest.mark.parametrize("period", ["2025-02-01-2025-01-31", "2025-02-30-", "yesterday"])
def test_bad_dates_do_not_return_unfiltered_rows(database, capsys, period):
    assert cli.main(["store", "query", "--store", str(database), "--during", period]) == 1
    output = capsys.readouterr()
    assert not output.out and "Invalid date range" in output.err


def test_typed_dates_normalize_offsets_and_keep_exclusive_defaults(database):
    dates = DateRangeQuery(after="2025-01-01T01:00:00+01:00", before="2025-02-01")
    with ConversationStore(database) as store:
        assert [r["file_name"] for r in store.search(StoreQuery(date_range=dates))] == [
            "second.wav",
            "second.wav",
        ]
        dates.include_after = True
        dates.include_before = True
        assert len(store.search(StoreQuery(date_range=dates))) == 6
        dates.after = "unknown"
        with pytest.raises(QueryError, match="timestamp"):
            store.search(StoreQuery(date_range=dates))


def test_submillisecond_bounds_do_not_round_across_midnight(database):
    with ConversationStore(database) as store:
        after = DateRangeQuery(after="2025-01-01T00:00:00.000001Z", include_after=True)
        assert len(store.search(StoreQuery(date_range=after))) == 4
        before = DateRangeQuery(before="2025-01-31T23:59:59.999999", include_before=True)
        assert len(store.search(StoreQuery(date_range=before))) == 4
        store._get_conn().execute(
            "UPDATE transcripts SET ingested_at = ? WHERE file_name = ?",
            ("2025-01-31 23:59:59.999999", "second.wav"),
        )
        day = QueryFilter(time_range=TimeRange.parse("2025-01-31-2025-01-31"))
        assert {entry.source_file for entry in store.query(day).entries} == {"second.wav"}


def test_list_is_recent_and_query_total_is_independent_of_page_size(database, capsys):
    with ConversationStore(database) as store:
        newest = store.list_entries(limit=1)
        assert newest.total_count == 6 and len(newest.entries) == 1
        assert newest.entries[0].source_file == "third.wav"
        assert newest.entries[0].ingested_at == datetime(2025, 2, 1)
        assert newest.entries[0].topics == ["schedule", "timeline"]
        result = store.query(QueryFilter(text="hello", limit=2, tags=["planning"]))
        assert len(result.entries) == 2 and result.total_count == 4
        assert store.query(QueryFilter(limit=0)).total_count == 6
        with pytest.raises(QueryError):
            store.search(StoreQuery(offset=-1))
    assert cli.main(["store", "query", "hello", "--limit", "1", "--store", str(database)]) == 0
    assert "Showing 1 of 6" in capsys.readouterr().out
    assert cli.main(["store", "list", "--limit", "-1", "--store", str(database)]) == 1
    assert "nonnegative" in capsys.readouterr().err


def test_quoted_text_and_case_preferences_before_paging(database):
    with ConversationStore(database) as store:
        results = store.search(StoreQuery(text=TextQuery('Say "Hello" now')))
        assert [hit["segment_index"] for hit in results] == [2, 2, 2]
        for mode in ("any", "all", "prefix", "phrase"):
            term = "hel*" if mode == "prefix" else "hello"
            query = StoreQuery(text=TextQuery(term, match_type=mode, case_sensitive=True))
            assert [hit["segment_index"] for hit in store.search(query)] == [4, 4, 4]


@pytest.mark.parametrize(
    "filters",
    [
        SemanticQuery(topics=["delivery", "missing"]),
        SemanticQuery(risk_tags=["late"], intents=["confirm"], sentiments=["positive"]),
        SemanticQuery(has_action_items=True),
        SemanticQuery(has_action_items=False),
        SemanticQuery(topics=["timeline"], intents=["missing"]),
    ],
)
def test_semantic_filters_combine_with_recording_tags(database, filters):
    with ConversationStore(database) as store:
        query = StoreQuery(semantic=filters, tags=["planning", "review"])
        assert not query.is_empty()
        rows = store.search(query)
        if "missing" in filters.intents:
            expected = []
        elif filters.has_action_items is False:
            expected = [2]
        elif filters.topics or filters.has_action_items:
            expected = [4]
        else:
            expected = [2, 4]
        assert [row["segment_index"] for row in rows] == expected


def test_tied_pages_partition_unpaginated_results(database):
    with ConversationStore(database) as store:
        query = StoreQuery(order_by="start_time")
        all_rows = store.search(query)
        query.limit = 2
        pages = []
        for offset in range(0, len(all_rows), 2):
            query.offset = offset
            pages.extend(store.search(query))
        assert pages == all_rows
        assert len({row["segment_id"] for row in pages}) == len(pages) == 6


def test_source_filter_preserves_rows_with_unreadable_legacy_audio(database):
    with ConversationStore(database) as store:
        store._get_conn().execute("UPDATE segments SET audio_state_json = 'incomplete'")
        result = store.query(QueryFilter(source_file="second.wav", limit=1))
        assert result.total_count == 2
        assert [entry.source_file for entry in result.entries] == ["second.wav"]
        hits = store.search(StoreQuery())
        assert len(hits) == 6
        assert all(hit["audio_state"] is None for hit in hits)


def test_excluding_a_speaker_retains_unattributed_matches(database):
    with ConversationStore(database) as store:
        store._get_conn().execute(
            "UPDATE segments SET speaker_id = NULL "
            "WHERE id IN (SELECT id FROM segments ORDER BY id LIMIT 2)"
        )
        query = StoreQuery(text=TextQuery("later"))
        matches = store.search(query)
        assert [row["speaker_id"] for row in matches] == [None, "B", "B"]
        query.speakers = SpeakerQuery(["B"])
        assert store.search(query) == matches[1:]
        query.speakers.exclude = True
        assert store.search(query) == matches[:1]


def test_invalid_match_type_cannot_silently_broaden_a_query(database):
    with ConversationStore(database) as store, pytest.raises(QueryError, match="match type"):
        store.search(StoreQuery(text=TextQuery("hello", match_type="unknown")))


def test_closed_store_does_not_reopen_for_a_read(tmp_path):
    store = ConversationStore(tmp_path / "store.db")
    store.close()
    with pytest.raises(StoreError, match="not connected"):
        store.search(StoreQuery())
    with pytest.raises(StoreError, match="not connected"):
        store.list_transcripts()
    with pytest.raises(StoreError, match="not connected"):
        store.list_entries()
    with pytest.raises(StoreError, match="not connected"):
        store.query(QueryFilter())


def test_uninitialized_database_reports_row_and_count_errors():
    selection = select(StoreQuery())
    with closing(sqlite3.connect(":memory:")) as connection:
        with pytest.raises(QueryError, match="Search query failed") as search:
            list(selection.rows(connection))
        with pytest.raises(QueryError, match="Count query failed") as count:
            selection.count(connection)
        for failure in (search, count):
            assert isinstance(failure.value.__cause__, sqlite3.OperationalError)
