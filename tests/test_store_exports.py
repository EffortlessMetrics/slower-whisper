"""Check complete and interrupted file exports through both store APIs and the CLI."""

from __future__ import annotations

import csv
import io
import json
import sys

import pytest

from transcription import cli
from transcription.store import (
    ConversationStore,
    ExportError,
    ExportFormat,
    ExportOptions,
    QueryFilter,
    StoreError,
    StoreQuery,
    TextQuery,
)
from transcription.store import _export as exports


def document(count):
    return {
        "file": "review.wav",
        "annotations": {"semantic": {"topics": ["work"]}},
        "segments": [
            {
                "id": i,
                "start": i,
                "end": i + 1,
                "text": f'Note {i}, "café"\nnext',
                "words": [{"word": "Note"}, {"word": str(i)}],
                "audio_state": {"energy": 0.4},
            }
            for i in range(count)
        ],
    }


@pytest.fixture
def store(tmp_path):
    source = tmp_path / "meeting.json"
    source.write_text(json.dumps(document(3)), encoding="utf-8")
    with ConversationStore(tmp_path / "project.db") as store:
        store.ingest(source)
        yield store


@pytest.mark.parametrize("format", ["jsonl", "csv"])
def test_cli_writes_every_match_beyond_the_old_limit(tmp_path, capsys, format):
    source = tmp_path / "large.json"
    count = 10_013
    data = {
        "file": "large.wav",
        "segments": [{"id": i, "text": f"sample {i}"} for i in range(count)],
    }
    source.write_text(json.dumps(data), encoding="utf-8")
    path = tmp_path / "large.db"
    with ConversationStore(path) as database:
        database.ingest(source)
    target = tmp_path / "new" / f"large.{format}"
    args = ["store", "export", "--store", str(path), "--format", format, "--output", str(target)]
    if format == "csv":
        args += ["--query", "sample"]
    assert cli.main(args) == 0
    assert f"Exported {count} entries" in capsys.readouterr().out
    with target.open(encoding="utf-8", newline="") as stream:
        records = csv.DictReader(stream) if format == "csv" else map(json.loads, stream)
        for index, row in enumerate(records):
            assert row["text"] == f"sample {index}"
    assert index == count - 1


def test_options_without_query_export_all_rows_but_explicit_pages_are_respected(store, tmp_path):
    output = tmp_path / "folder" / "rows.json"
    options = ExportOptions(
        format=ExportFormat.JSON,
        include_audio_state=True,
        include_words=True,
        pretty_print=True,
        output_path=str(output),
    )
    result = store.export(options=options)
    assert result.record_count == 3
    assert result.data is None and result.output_path == str(output)
    data = json.loads(output.read_bytes())
    assert data[0]["audio_state"] == {"energy": 0.4}
    assert data[2]["annotations"] == {"semantic": {"topics": ["work"]}}
    assert [word["word"] for word in data[2]["words"]] == ["Note", "2"]
    assert output.read_text(encoding="utf-8") == json.dumps(data, indent=2)

    page = StoreQuery(limit=1, offset=1)
    result = store.export(page, options=ExportOptions(include_annotations=False))
    (only,) = result.data.splitlines()
    record = json.loads(only)
    assert record["text"] == document(3)["segments"][1]["text"]
    assert not {"words", "annotations", "audio_state"} & record.keys()
    assert store.export_jsonl(str(output), page).record_count == 1
    assert json.loads(output.read_bytes()) == record
    assert store.export_jsonl(str(output)).record_count == 3
    assert len(store.export()) == 3
    assert len(store.export(QueryFilter(limit=2))) == 2


def test_typed_defaults_and_legacy_filter_with_explicit_options(store):
    page = store.export(StoreQuery(offset=1, limit=1), format="json")
    (row,) = json.loads(page.data)
    assert row["segment_index"] == 1
    assert "annotations" not in row
    result = store.export(QueryFilter(source_file="review.wav", limit=2), options=ExportOptions())
    records = [json.loads(line) for line in result.data.splitlines()]
    assert result.record_count == len(records) == 2
    assert [row["source_file"] for row in records] == ["review.wav"] * 2
    assert all("id" in row and "segment_index" not in row for row in records)


def test_closed_store_cannot_replace_a_previous_export(store, tmp_path):
    output = tmp_path / "archive.jsonl"
    output.write_bytes(b"previous")
    store.close()
    with pytest.raises(StoreError, match="not connected"):
        store.export(options=ExportOptions(output_path=str(output)))
    with pytest.raises(StoreError, match="not connected"):
        store.export_entries(output_path=output)
    assert output.read_bytes() == b"previous"


def test_unknown_export_format_preserves_the_existing_file(store, tmp_path):
    output = tmp_path / "report"
    output.write_bytes(b"previous")
    options = ExportOptions(format="unknown", output_path=str(output))
    with pytest.raises(ExportError, match="Unsupported format"):
        store.export(options=options)
    assert output.read_bytes() == b"previous"


def test_csv_and_jsonl_streams_preserve_unicode_quotes_newlines_and_legacy_names(store, capsys):
    for format in ("csv", "jsonl"):
        args = ["store", "export", "--store", str(store.path), "--format", format]
        assert cli.main(args) == 0
        output = capsys.readouterr().out
        assert "Exported" not in output
        if format == "csv":
            data = list(csv.DictReader(io.StringIO(output, newline="")))
        else:
            data = [json.loads(line) for line in output.splitlines()]
        assert [row["text"] for row in data] == [s["text"] for s in document(3)["segments"]]
        assert all(row["source_file"] == "review.wav" for row in data)
        assert all(row["id"].endswith(f":{i}") for i, row in enumerate(data))


@pytest.mark.parametrize("format", ["jsonl", "json", "csv"])
def test_empty_export_is_well_formed(store, format):
    query = StoreQuery(text=TextQuery("missing"))
    result = store.export(query, ExportOptions(format=ExportFormat(format)))
    assert result.record_count == 0
    if format == "json":
        assert json.loads(result.data) == []
    elif format == "csv":
        reader = csv.DictReader(io.StringIO(result.data))
        assert "transcript_id" in reader.fieldnames and not list(reader)
    else:
        assert result.data == ""


@pytest.mark.parametrize("format", ["jsonl", "json", "csv"])
def test_midstream_failure_leaves_previous_file_and_no_staging_files(
    store, tmp_path, monkeypatch, format
):
    target = tmp_path / f"existing.{format}"
    target.write_bytes(b"previous")
    records = exports._records

    def broken(*args, **kwargs):
        for index, row in enumerate(records(*args, **kwargs)):
            if index == 1:
                raise OSError("interrupted after one record")
            yield row

    monkeypatch.setattr(exports, "_records", broken)
    options = ExportOptions(format=ExportFormat(format), output_path=str(target))
    with pytest.raises(OSError, match="after one record"):
        store.export(StoreQuery(), options)
    assert target.read_bytes() == b"previous"
    assert not list(tmp_path.glob(".slower-whisper-*"))
    assert store.stats()["segment_count"] == 3


@pytest.mark.parametrize("suffix", ["", "-wal", "-shm", "-journal"])
def test_cli_and_python_refuse_store_and_journal_paths(store, suffix):
    target = str(store.path) + suffix
    assert cli.main(["store", "export", "--store", str(store.path), "--output", target]) == 1
    with pytest.raises(ExportError, match="database"):
        store.export_jsonl(target)
    with pytest.raises(ExportError, match="database"):
        store.export_parquet(target)
    assert store.stats()["segment_count"] == 3


def test_aliases_and_conflicting_destinations_are_rejected(store, tmp_path):
    alias = tmp_path / "alias.jsonl"
    alias.hardlink_to(store.path)
    with pytest.raises(ExportError, match="database"):
        store.export_entries(output_path=alias)
    with pytest.raises(ExportError, match="database"):
        store.export_entries(output_path=tmp_path / "new" / ".." / store.path.name)
    with pytest.raises(ExportError, match="stream"):
        store.export_entries(output_path=tmp_path / "out", stream=io.StringIO())
    assert not (tmp_path / "new").exists()
    assert len(store.search(StoreQuery())) == 3


def test_parquet_requires_a_path_and_an_explicit_optional_dependency(store, tmp_path, monkeypatch):
    target = tmp_path / "report.parquet"
    target.write_bytes(b"previous")
    monkeypatch.setitem(sys.modules, "pyarrow", None)
    args = ["store", "export", "--store", str(store.path), "--format", "parquet"]
    assert cli.main(args) == 1
    assert cli.main([*args, "--output", str(target)]) == 1
    with pytest.raises(ImportError, match="pyarrow"):
        store.export_parquet(str(target))
    assert target.read_bytes() == b"previous"


def test_file_exports_do_not_call_the_public_list_materializers(store, tmp_path, monkeypatch):
    def no_lists(*args, **kwargs):
        raise AssertionError("materialized the entire search before writing")

    monkeypatch.setattr(store, "search", no_lists)
    monkeypatch.setattr(store, "query", no_lists)
    assert store.export_jsonl(str(tmp_path / "data.jsonl")).record_count == 3
    assert store.export_entries(output_path=tmp_path / "entries.jsonl").record_count == 3
