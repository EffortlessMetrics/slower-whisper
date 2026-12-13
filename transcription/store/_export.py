"""Write store rows incrementally and publish complete output files."""

from __future__ import annotations

import csv
import io
import json
import sqlite3
import time
from collections.abc import Iterator
from itertools import batched
from pathlib import Path
from typing import IO, Any

from .._file_io import atomic_path, atomic_text, require_distinct_output
from ..exceptions import ConfigurationError
from ._query import Selection
from ._rows import entries, hits
from .types import ExportError, ExportFormat, ExportOptions, ExportResult

_ENTRY_FIELDS = ("id", "text", "speaker_id", "start_time", "end_time", "source_file", "ingested_at")
_HIT_FIELDS = (
    "transcript_id",
    "segment_index",
    "start_time",
    "end_time",
    "text",
    "speaker_id",
    "file_name",
)


def _destination(database: Path, output_path: str) -> Path:
    target = Path(output_path)
    try:
        for path in {database, database.resolve()}:
            for suffix in ("", "-wal", "-shm", "-journal"):
                require_distinct_output(Path(str(path) + suffix), target)
    except ConfigurationError as exc:
        raise ExportError("Choose a file outside the store database and its journals") from exc
    target.parent.mkdir(parents=True, exist_ok=True)
    return target


def _records(
    connection: sqlite3.Connection,
    selection: Selection,
    options: ExportOptions,
    *,
    legacy: bool,
    unlimited: bool,
) -> Iterator[dict[str, Any]]:
    if legacy:
        for entry in entries(connection, selection, unlimited=unlimited):
            yield entry.to_dict()
        return

    nested = options.format in (ExportFormat.JSON, ExportFormat.JSONL)
    for hit in hits(
        connection,
        selection,
        unlimited=unlimited,
        annotations=nested and options.include_annotations,
        words=nested and options.include_words,
        audio=nested and options.include_audio_state,
    ):
        record = dict(hit)
        if not options.include_audio_state:
            record.pop("audio_state", None)
        yield record


def _text(
    output: IO[str],
    records: Iterator[dict[str, Any]],
    options: ExportOptions,
    legacy: bool,
) -> int:
    count = 0
    if options.format == ExportFormat.CSV:
        fields = _ENTRY_FIELDS if legacy else _HIT_FIELDS
        writer = csv.DictWriter(output, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for record in records:
            writer.writerow(record)
            count += 1
    elif options.format == ExportFormat.JSONL:
        for record in records:
            if count:
                output.write("\n")
            output.write(json.dumps(record))
            count += 1
    elif options.format == ExportFormat.JSON:
        pretty = options.pretty_print
        output.write("[")
        for record in records:
            if count:
                output.write("," if pretty else ", ")
            if pretty:
                output.write("\n  " + json.dumps(record, indent=2).replace("\n", "\n  "))
            else:
                output.write(json.dumps(record))
            count += 1
        output.write("\n]" if pretty and count else "]")
    else:
        raise ExportError(f"Unsupported format: {options.format}")
    return count


def _parquet(target: Path, records: Iterator[dict[str, Any]]) -> int:
    try:
        import pyarrow as pa
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise ImportError(
            "Parquet export requires pyarrow. Install with: pip install pyarrow"
        ) from exc

    # Use the same typed schema for empty, null-only and populated batches.
    schema = pa.schema(
        [
            ("segment_id", pa.int64()),
            ("transcript_id", pa.string()),
            ("segment_index", pa.int64()),
            ("start_time", pa.float64()),
            ("end_time", pa.float64()),
            ("text", pa.string()),
            ("speaker_id", pa.string()),
            ("speaker_confidence", pa.float64()),
            ("file_name", pa.string()),
            ("language", pa.string()),
            ("rank", pa.float64()),
            ("snippet", pa.string()),
        ]
    )
    count = 0
    try:
        with atomic_path(target) as staged:
            with pq.ParquetWriter(staged, schema, compression="snappy") as writer:
                for batch in batched(records, 1024):
                    writer.write_table(pa.Table.from_pylist(list(batch), schema=schema))
                    count += len(batch)
    except Exception as exc:
        raise ExportError(f"Failed to write Parquet file: {exc}") from exc
    return count


def write_export(
    connection: sqlite3.Connection,
    database: Path,
    selection: Selection,
    options: ExportOptions,
    *,
    legacy: bool = False,
    unlimited: bool = False,
    stream: IO[str] | None = None,
) -> ExportResult:
    started = time.perf_counter_ns()
    target = _destination(database, options.output_path) if options.output_path else None
    records = _records(
        connection,
        selection,
        options,
        legacy=legacy and options.format != ExportFormat.PARQUET,
        unlimited=unlimited,
    )
    data = None
    if options.format == ExportFormat.PARQUET:
        if target is None:
            raise ExportError("Parquet export requires --output file path")
        count = _parquet(target, records)
    elif target is not None:
        with atomic_text(target, newline="") as output:
            count = _text(output, records, options, legacy)
    elif stream is not None:
        count = _text(stream, records, options, legacy)
    else:
        buffer = io.StringIO()
        count = _text(buffer, records, options, legacy)
        data = buffer.getvalue()

    return ExportResult(
        status="success",
        record_count=count,
        output_path=options.output_path,
        data=data,
        duration_ms=(time.perf_counter_ns() - started) // 1_000_000,
    )
