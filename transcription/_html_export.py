"""A self-contained transcript for screen, mobile and print."""

from __future__ import annotations

import re
from html import escape
from typing import IO
from zlib import crc32

from ._export_rows import iter_rows
from .models import Transcript
from .writers import format_subtitle_time

_STYLES = """
* { box-sizing: border-box; }
body { margin: 0; background: #f5f6f7; color: #1c2b37; font: 1rem/1.6 system-ui, sans-serif; }
main { max-width: 62rem; margin: auto; padding: clamp(1rem, 4vw, 3rem); overflow-wrap: anywhere; }
header { margin-bottom: 1.5rem; }
h1 { margin: .25rem 0; font-size: clamp(1.5rem, 4vw, 2rem); line-height: 1.25; }
.kind { font-size: .8rem; font-weight: 650; letter-spacing: .08em; color: #395767; }
ol { margin: 0; padding: 0; list-style: none; }
.turn { margin: .65rem 0; background: white; border-inline-start: .3rem solid var(--accent);
        padding: 1rem 1.25rem; border-radius: .4rem; display: grid; gap: .5rem 1.25rem;
        grid-template-columns: minmax(0, 17rem) minmax(0, 1fr); }
.speaker { display: block; font-weight: 650; }
.time { color: #475966; font-size: .825rem; font-variant-numeric: tabular-nums; }
p { margin: 0; white-space: pre-wrap; }
@media (max-width: 46rem) {
  .turn { grid-template-columns: minmax(0, 1fr); padding: .85rem; }
}
@media print {
  body { background: white; color: black; font-size: 11pt; }
  main { max-width: none; padding: 0; }
  header { break-after: avoid; }
  .turn { display: block; border: none; border-top: 1pt solid #aaa; border-radius: 0;
          break-inside: avoid; padding: .5rem 0; }
  .time { color: black; }
}
"""


def _language_tag(value: str | None) -> str:
    """Accept common language, script and region tags. Mark unknown languages as und."""
    tag = (value or "").strip().replace("_", "-").lower()
    if not re.fullmatch(r"[a-z]{2,3}(?:-[a-z]{4})?(?:-(?:[a-z]{2}|[0-9]{3}))?", tag):
        return "und"
    return tag


def write_html(stream: IO[str], transcript: Transcript, unit: str) -> None:
    """Keep a single utterance in memory. Isolate text direction from the time range."""
    name = escape(transcript.file_name or "Transcript")
    language = _language_tag(transcript.language)
    stream.write(
        f'<!doctype html>\n<html lang="{language}">\n<head>\n<meta charset="utf-8">\n'
        '<meta name="viewport" content="width=device-width, initial-scale=1">\n'
        f"<title>{name}</title>\n<style>{_STYLES}</style>\n</head>\n<body>\n"
        '<main><header><div class="kind" lang="en">TRANSCRIPT</div>'
        f'<h1 dir="auto">{name}</h1></header>\n'
    )
    have_rows = False
    for row in iter_rows(transcript, unit):
        if not have_rows:
            stream.write('<ol role="list">\n')
            have_rows = True
        hue = crc32(row.speaker.encode("utf-8")) % 360
        start = format_subtitle_time(row.start, separator=".")
        end = format_subtitle_time(row.end, separator=".")
        stream.write(
            f'<li class="turn" style="--accent:hsl({hue},45%,57%)">'
            f'<div><bdi class="speaker" dir="auto">{escape(row.speaker)}</bdi>'
            f'<span class="time" dir="ltr">{start} – {end}</span></div>'
            f'<p dir="auto">{escape(row.text)}</p></li>\n'
        )
    if have_rows:
        stream.write("</ol>\n")
    else:
        stream.write('<p lang="en">No transcript entries.</p>\n')
    stream.write("</main>\n</body>\n</html>\n")
