"""Transcript export helpers for CSV/HTML/VTT/TextGrid."""

from __future__ import annotations

import csv
import html
from pathlib import Path

from ._export_rows import ExportRow, iter_rows
from ._file_io import atomic_text
from ._html_export import write_html
from .models import Transcript
from .writers import format_subtitle_time

ExportFormat = str
SUPPORTED_EXPORT_FORMATS: set[ExportFormat] = {"csv", "html", "vtt", "textgrid"}


def export_csv(transcript: Transcript, output_path: Path, unit: str = "segments") -> None:
    """Write one row per segment or speaker turn."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with atomic_text(output_path, newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(ExportRow._fields)
        writer.writerows(iter_rows(transcript, unit))


def _format_ts(seconds: float) -> str:
    """Format seconds as HH:MM:SS.mmm for WebVTT."""
    return format_subtitle_time(seconds, separator=".")


def export_vtt(transcript: Transcript, output_path: Path, unit: str = "segments") -> None:
    """Write WebVTT subtitles, preserving text whitespace inside each cue."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with atomic_text(output_path) as stream:
        stream.write("WEBVTT\n\n")
        for row in iter_rows(transcript, unit, strip_text=False):
            stream.write(f"{_format_ts(row.start)} --> {_format_ts(row.end)}\n")
            prefix = f"{html.escape(row.speaker)}: " if row.speaker else ""
            # Literal line feeds help converters such as FFmpeg. Blank or trailing
            # lines can end a cue, so encode those boundaries and all CRs.
            lines = (prefix + html.escape(row.text)).replace("\r", "&#13;").split("\n")
            stream.write(lines[0])
            for index in range(1, len(lines)):
                separator = "\n" if lines[index - 1].strip() and lines[index].strip() else "&#10;"
                stream.write(separator)
                stream.write(lines[index])
            stream.write("\n\n")


def export_html(transcript: Transcript, output_path: Path, unit: str = "segments") -> None:
    """Write a standalone, printable HTML transcript."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with atomic_text(output_path) as stream:
        write_html(stream, transcript, unit)


def export_textgrid(transcript: Transcript, output_path: Path, unit: str = "segments") -> None:
    """Write a simple single-tier TextGrid."""
    rows = list(iter_rows(transcript, unit))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    xmin = 0.0
    xmax = max((row.end for row in rows), default=0.0)

    lines = [
        'File type = "ooTextFile"',
        'Object class = "TextGrid"',
        "",
        f"xmin = {xmin:.6f}",
        f"xmax = {xmax:.6f}",
        "tiers? <exists>",
        "size = 1",
        "item []:",
        "    item [1]:",
        '        class = "IntervalTier"',
        '        name = "segments"',
        f"        xmin = {xmin:.6f}",
        f"        xmax = {xmax:.6f}",
        f"        intervals: size = {len(rows)}",
    ]

    for idx, row in enumerate(rows, start=1):
        # Escape quotes for TextGrid format (Praat uses '' for literal quotes)
        speaker_escaped = row.speaker.replace('"', "''")
        text_escaped = row.text.replace('"', "''")
        label = f"{speaker_escaped}: {text_escaped}".strip()
        lines.extend(
            [
                f"        intervals [{idx}]:",
                f"            xmin = {row.start:.6f}",
                f"            xmax = {row.end:.6f}",
                f'            text = "{label}"',
            ]
        )

    with atomic_text(output_path) as stream:
        stream.write("\n".join(lines))


def export_transcript(
    transcript: Transcript, fmt: ExportFormat, output_path: Path, unit: str = "segments"
) -> None:
    """Dispatch export to the requested format."""
    fmt = fmt.lower()
    if fmt not in SUPPORTED_EXPORT_FORMATS:
        raise ValueError(f"Unsupported export format: {fmt}")

    if fmt == "csv":
        export_csv(transcript, output_path, unit=unit)
    elif fmt == "html":
        export_html(transcript, output_path, unit=unit)
    elif fmt == "vtt":
        export_vtt(transcript, output_path, unit=unit)
    elif fmt == "textgrid":
        export_textgrid(transcript, output_path, unit=unit)
