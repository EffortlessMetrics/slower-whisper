"""Run the checkout example against either an editable or an isolated base installation."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

from transcription import Segment, Transcript, Word, load_transcript, save_transcript

SCRIPT = Path(__file__).resolve().parents[1] / "examples/redaction/redact_transcript.py"
EMAIL = "contact@example.org"


def run_example(source, *args):
    return subprocess.run(
        [sys.executable, str(SCRIPT), source, *args],
        cwd=source.parent,
        capture_output=True,
        text=True,
        timeout=30,
    )


@pytest.fixture
def source(tmp_path):
    path = tmp_path / "original recording.json"
    segment = Segment(
        4,
        0.0,
        2.0,
        f"Email {EMAIL}, call 555-123-4567 or check 1234-5678-9012 today.",
        words=[Word(EMAIL, 0.1, 0.5)],
        speaker={"id": EMAIL, "name": EMAIL, "confidence": 0.7},
        audio_state={"summary": EMAIL},
    )
    doc = Transcript(
        EMAIL + ".wav",
        "en",
        [segment],
        meta={"notes": EMAIL},
        annotations={"text": EMAIL},
        turns=[{"text": EMAIL, "speaker_id": EMAIL}],
    )
    save_transcript(doc, path)
    return path


@pytest.mark.parametrize("explicit", [True, False])
def test_example_removes_copies_and_preserves_original(source, explicit):
    original = source.read_bytes()
    target = source.with_suffix(".redacted.json")
    if explicit:
        target = source.parent / "new directory" / "review.json"
    result = run_example(source, *(["--output", target] if explicit else []))
    assert result.returncode == 0, result.stderr
    assert EMAIL not in result.stdout + result.stderr
    assert source.read_bytes() == original
    raw = target.read_text(encoding="utf-8")
    assert EMAIL not in raw and "555-123" not in raw and "1234-5678" not in raw
    assert not target.with_suffix(".redaction_report.json").exists()
    assert not {"turns", "annotations", "chunks"} & json.loads(raw).keys()
    copy = load_transcript(target, strict=True)
    assert copy.file_name == "redacted.wav"
    [segment] = copy.segments
    assert (segment.id, segment.start, segment.end) == (4, 0, 2)
    assert segment.speaker == {"id": "spk_0", "confidence": 0.7}
    assert segment.text == "Email [EMAIL], call [PHONE] or check [CARD] today."


@pytest.mark.parametrize("kind", ["same", "hard-link", "missing-parent"])
def test_example_rejects_aliases_before_writing(source, kind):
    original = source.read_bytes()
    alias = source
    if kind == "hard-link":
        alias = source.with_name("other.json")
        alias.hardlink_to(source)
    elif kind == "missing-parent":
        alias = source.parent / "new" / ".." / source.name
    result = run_example(source, "--output", alias)
    assert result.returncode == 1
    assert not result.stdout and "different" in result.stderr
    assert "Traceback" not in result.stderr and EMAIL not in result.stderr
    assert source.read_bytes() == original
    assert not (source.parent / "new").exists()


def test_bad_input_does_not_replace_the_last_copy_or_print_private_values(source):
    target = source.with_name("review.json")
    target.write_bytes(b"previous")
    source.write_text(json.dumps({"segments": [{"id": EMAIL}]}), encoding="utf-8")
    result = run_example(source, "--output", target)
    assert result.returncode == 1 and result.stderr and not result.stdout
    assert "Traceback" not in result.stderr and EMAIL not in result.stderr
    assert target.read_bytes() == b"previous"
