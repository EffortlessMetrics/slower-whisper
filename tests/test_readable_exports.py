"""Transcripts remain readable offline and a failed export leaves the old file intact."""

from __future__ import annotations

import csv
import io
import json
from contextlib import contextmanager
from html.parser import HTMLParser

import pytest

from transcription.cli import main
from transcription.exporters import export_transcript
from transcription.models import Segment, Transcript


def recording(text="First phrase", language="en"):
    return Transcript(
        file_name='A <recording> & "notes".wav',
        language=language,
        segments=[
            Segment(0, 0.0, 1.25, text, speaker={"label": "Alex & Jo"}),
            Segment(1, 1.5, 2.0, "Second phrase"),
        ],
    )


class Document(HTMLParser):
    def __init__(self, source):
        super().__init__()
        self.tags = {}
        self.values = []
        self.feed(source)
        self.close()

    def handle_starttag(self, tag, attrs):
        self.tags.setdefault(tag, []).append(dict(attrs))

    def handle_data(self, data):
        self.values.append(data)


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("en", "en"),
        (" fr_CA ", "fr-ca"),
        ("zh-Hant-TW", "zh-hant-tw"),
        ("es-419", "es-419"),
        ("ar", "ar"),
        ("", "und"),
        ("auto", "und"),
        ("unknown", "und"),
        ('en" style="display:none', "und"),
    ],
)
def test_html_structure_and_language(tmp_path, value, expected):
    transcript = recording("سطر أول\n第二行", value)
    destination = tmp_path / "nested" / "transcript.html"
    export_transcript(transcript, "html", destination)
    source = destination.read_text(encoding="utf-8")
    document = Document(source)
    assert document.tags["html"] == [{"lang": expected}]
    assert any(tag.get("name") == "viewport" for tag in document.tags["meta"])
    assert len(document.tags["main"]) == len(document.tags["h1"]) == 1
    assert len(document.tags["ol"]) == 1
    assert len(document.tags["li"]) == 2
    assert document.tags["h1"][0]["dir"] == "auto"
    assert all(tag["dir"] == "auto" for tag in document.tags["bdi"] + document.tags["p"])
    assert all(tag["dir"] == "ltr" for tag in document.tags["span"])
    assert "00:00:00.000 – 00:00:01.250" in document.values
    assert document.values.count(transcript.file_name) == 2
    assert "Alex & Jo" in document.values and "unknown" in document.values
    assert "سطر أول\n第二行" in document.values
    assert not {"recording", "script", "link", "img", "iframe"} & document.tags.keys()
    assert "@media print" in source and "overflow-wrap: anywhere" in source
    assert "white-space: pre-wrap" in source


def test_empty_html_has_an_explanation_and_no_phantom_list(tmp_path):
    target = tmp_path / "empty.html"
    export_transcript(Transcript("", "en", []), "html", target)
    page = Document(target.read_text(encoding="utf-8"))
    assert "No transcript entries." in page.values
    assert not {"ol", "li"} & page.tags.keys()
    assert "Transcript" in page.values


@pytest.mark.parametrize("fmt", ["html", "csv", "vtt"])
def test_each_writer_emits_first_text_before_reading_the_next_segment(monkeypatch, tmp_path, fmt):
    stream = io.StringIO()

    @contextmanager
    def capture(destination, **kwargs):
        yield stream

    transcript = recording()
    first, second = transcript.segments

    def segments():
        yield first
        assert "First phrase" in stream.getvalue()
        yield second

    monkeypatch.setattr("transcription.exporters.atomic_text", capture)
    transcript.segments = segments()
    export_transcript(transcript, fmt, tmp_path / "file", unit="turns")
    assert "Second phrase" in stream.getvalue()


@pytest.mark.parametrize("fmt", ["html", "csv", "vtt"])
def test_select_turns_without_including_the_underlying_segments(tmp_path, fmt):
    transcript = recording()
    transcript.turns = [
        {"speaker_id": "S2", "start": 0.0, "end": 2.0, "text": "  Combined, turn  "}
    ]
    path = tmp_path / "turns"
    export_transcript(transcript, fmt, path, unit="turns")
    text = path.read_text(encoding="utf-8")
    assert "phrase" not in text and "Combined, turn" in text and "S2" in text
    if fmt == "csv":
        assert list(csv.reader(io.StringIO(text))) == [
            ["id", "start", "end", "speaker", "text"],
            ["turn_0", "0.0", "2.0", "S2", "Combined, turn"],
        ]
        assert path.read_bytes().count(b"\r\n") == 2
    elif fmt == "vtt":
        assert "S2:   Combined, turn  \n\n" in text
    else:
        assert "Combined, turn" in Document(text).values


@pytest.mark.parametrize("fmt", ["html", "csv", "vtt", "textgrid"])
def test_encoding_failure_cannot_publish_half_a_transcript(tmp_path, fmt):
    path = tmp_path / "last-complete"
    path.write_bytes(b"keep")
    transcript = recording()
    transcript.segments[1].text = "broken \ud800"
    with pytest.raises(UnicodeEncodeError):
        export_transcript(transcript, fmt, path)
    assert path.read_bytes() == b"keep"
    assert list(tmp_path.iterdir()) == [path]


@pytest.mark.parametrize("alias", ["source", "link", "hardlink", "missing-parent"])
def test_cli_cannot_replace_source_through_an_alias(tmp_path, capsys, alias):
    source = tmp_path / "input.json"
    data = json.dumps(
        {"schema_version": 2, "file": "a.wav", "language": "en", "segments": []}
    ).encode()
    source.write_bytes(data)
    target = tmp_path / "output"
    if alias == "link":
        target.symlink_to(source)
    elif alias == "hardlink":
        target.hardlink_to(source)
    elif alias == "missing-parent":
        target = tmp_path / "new" / ".." / "input.json"
    else:
        target = source
    assert main(["export", str(source), "--format", "html", "--output", str(target)]) == 1
    assert "different from the input" in capsys.readouterr().err
    assert source.read_bytes() == data
    assert not (tmp_path / "new").exists()
    if alias in ("link", "hardlink"):
        assert target.samefile(source)


def test_legacy_turn_placeholder_keeps_its_index_and_surrounding_turns(tmp_path):
    transcript = recording()
    transcript.turns = [{"text": "before"}, object(), {"text": "after"}]
    target = tmp_path / "legacy.csv"
    export_transcript(transcript, "csv", target, unit="turns")
    with target.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.reader(stream))
    assert rows[2] == ["1", "0.0", "0.0", "unknown", ""]
    assert [row[-1] for row in rows[1:]] == ["before", "", "after"]


def test_cli_reports_failed_replacement_and_removes_the_staged_file(tmp_path, capsys):
    source = tmp_path / "meeting.json"
    document = {
        "schema_version": 2,
        "file": "a.wav",
        "language": "en",
        "segments": [{"id": 0, "start": 0, "end": 1, "text": "sentence"}],
    }
    data = json.dumps(document).encode()
    source.write_bytes(data)
    target = tmp_path / "directory"
    target.mkdir()
    assert main(["export", str(source), "--format", "html", "--output", str(target)]) == 1
    error = capsys.readouterr()
    assert "Could not export transcript" in error.err and "[done]" not in error.out
    assert source.read_bytes() == data
    assert set(tmp_path.iterdir()) == {source, target}
    assert target.is_dir() and not list(target.iterdir())
