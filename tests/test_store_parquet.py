"""Exercise real Parquet files after the isolated base checks have completed."""

from __future__ import annotations

import json

import pytest

from transcription import cli
from transcription.store import ConversationStore, ExportError, StoreQuery, TextQuery

pq = pytest.importorskip("pyarrow.parquet")


@pytest.fixture
def database(tmp_path):
    path = tmp_path / "calls.db"
    source = tmp_path / "meeting.json"
    source.write_text(json.dumps({"file": "sample.wav", "segments": []}), encoding="utf-8")
    with ConversationStore(path) as store:
        result = store.ingest(source)
        with store._transaction() as cursor:
            cursor.executemany(
                """
                INSERT INTO segments (transcript_id, segment_index, start_time, end_time, text)
                VALUES (?, ?, ?, ?, ?)
                """,
                ((result.transcript_id, i, i, i + 1, f"sample {i}") for i in range(2055)),
            )
            cursor.execute("UPDATE segments SET speaker_id = 'one' WHERE segment_index = 2054")
        yield store


def test_empty_and_multibatch_files_share_a_schema(database, tmp_path):
    empty = tmp_path / "empty.parquet"
    result = database.export_parquet(str(empty), StoreQuery(text=TextQuery("absent")))
    assert result.record_count == 0
    sample = pq.ParquetFile(empty)
    assert sample.metadata.num_rows == 0
    target = tmp_path / "folder" / "matches.parquet"
    args = ["store", "export", "--store", str(database.path), "--format", "parquet"]
    assert cli.main([*args, "--query", "sample", "--output", str(target)]) == 0
    full = pq.ParquetFile(target)
    assert full.schema_arrow == sample.schema_arrow
    assert full.metadata.num_rows == 2055
    assert full.metadata.num_row_groups == 3
    assert full.read_row_group(2).column("speaker_id")[-1].as_py() == "one"


def test_interrupted_parquet_write_keeps_previous_file(database, tmp_path, monkeypatch):
    target = tmp_path / "rows.parquet"
    target.write_bytes(b"previous")
    write = pq.ParquetWriter.write_table
    sizes = []

    def stop(writer, table):
        sizes.append(len(table))
        if len(sizes) == 2:
            raise OSError("second batch failed")
        write(writer, table)

    monkeypatch.setattr(pq.ParquetWriter, "write_table", stop)
    with pytest.raises(ExportError, match="second batch failed"):
        database.export_parquet(str(target))
    assert sizes == [1024, 1024]
    assert target.read_bytes() == b"previous"
    assert not list(tmp_path.glob(".slower-whisper-*"))


def test_default_exports_reach_the_last_row_beyond_one_hundred_thousand(database, tmp_path):
    count = 100_003
    with database._transaction() as cursor:
        cursor.execute(
            """
            WITH RECURSIVE numbers(n) AS (
                SELECT 2055 UNION ALL SELECT n+1 FROM numbers WHERE n+1 < ?
            )
            INSERT INTO segments (transcript_id, segment_index, start_time, end_time, text)
            SELECT t.transcript_id, n, n, n+1, 'sample ' || n FROM transcripts t, numbers
            """,
            (count,),
        )
    target = tmp_path / "all.parquet"
    assert database.export_parquet(str(target)).record_count == count
    result = pq.ParquetFile(target)
    assert result.metadata.num_rows == count
    last = result.read_row_group(result.metadata.num_row_groups - 1)
    assert last.column("segment_index")[-1].as_py() == count - 1
    lines = tmp_path / "all.jsonl"
    assert database.export_jsonl(str(lines)).record_count == count
    with lines.open(encoding="utf-8") as stream:
        for index, row in enumerate(stream):
            if index == count - 1:
                assert json.loads(row)["segment_index"] == count - 1
    assert index + 1 == count
