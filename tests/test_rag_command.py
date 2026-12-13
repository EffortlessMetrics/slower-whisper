"""Exercise retrieval exports with installed commands and on-disk transcripts."""

from __future__ import annotations

import math

import pytest

from transcription import cli, writers
from transcription.integrations.rag_export import (
    ChunkingStrategy,
    RAGBundle,
    RAGExporter,
    RAGExporterConfig,
)
from transcription.models import Segment, Transcript


def fixture():
    return Transcript(
        file_name="call.one.wav",
        language="en",
        segments=[
            Segment(2, 0.0, 3.5, "Café", speaker={"id": "a"}),
            Segment(4, 1.0, 2.0, "yes", speaker={"id": "a"}),
            Segment(6, 2.0, 2.5, "okay", speaker={"id": "b"}),
            Segment(8, 3.0, 4.0, "done", speaker={"id": "a"}),
        ],
    )


def save(root):
    source = root / "call.one.json"
    writers.write_json(fixture(), source)
    return source


def export(transcript, strategy, window=30.0):
    return RAGExporter(
        RAGExporterConfig(chunking_strategy=ChunkingStrategy(strategy), time_window_seconds=window)
    ).export(transcript)


def ids(bundle):
    return [chunk.metadata["segment_ids"] for chunk in bundle.chunks]


def test_default_name_and_turn_boundaries_round_trip(tmp_path):
    source = save(tmp_path)
    previous = source.read_bytes()
    assert cli.main(["rag", str(source)]) == 0
    bundle = RAGBundle.load(tmp_path / "call.one_rag.json")
    assert ids(bundle) == [[2, 4], [6], [8]]
    assert [chunk.id for chunk in bundle.chunks] == ["chunk_000", "chunk_001", "chunk_002"]
    first = bundle.chunks[0]
    assert first.text == "Café yes"
    assert first.metadata["source"] == "call.one.wav"
    assert first.metadata["duration"] == first.metadata["end_time"] == 3.5
    assert first.metadata["speaker"] == "a"
    assert source.read_bytes() == previous


def test_per_segment_keeps_original_ids_and_citation_source():
    doc = fixture()
    doc.segments[0].audio_state = {"outcomes": [{"label": "offer", "segment_id": 999}]}
    bundle = export(doc, "by_segment")
    assert ids(bundle) == [[2], [4], [6], [8]]
    assert bundle.chunks[-1].id == "chunk_008"
    assert bundle.chunks[0].metadata["outcomes"] == [{"segment_id": 2, "label": "offer"}]


def test_time_windows_use_segment_starts_and_jump_over_silence(tmp_path):
    doc = fixture()
    doc.segments.append(Segment(13, 30.0, 30.5, "after"))
    source = tmp_path / "gap.json"
    output = tmp_path / "new" / "segments.json"
    writers.write_json(doc, source)
    flags = ["--strategy", "by_time", "--time-window", "3", "-o", str(output)]
    assert cli.main(["rag", str(source), *flags]) == 0
    bundle = RAGBundle.load(output)
    assert ids(bundle) == [[2, 4, 6], [8], [13]]
    assert bundle.chunks[0].metadata["speakers"] == ["a", "b"]
    assert bundle.chunks[-1].metadata["speaker"] == "unknown"
    assert bundle.chunks[-1].id == "chunk_002"

    doc.segments = []
    assert export(doc, "by_time").chunks == []


def test_fractional_boundaries_preserve_real_preceding_starts():
    doc = fixture()
    doc.segments = [
        Segment(7, 0.3, 0.4, "on"),
        Segment(5, 0.2, 0.3, "earlier"),
        Segment(8, 0.3, 0.5, "same start"),
        Segment(6, math.nextafter(0.3, 0.0), 0.31, "just before"),
    ]
    assert ids(export(doc, "by_time", 0.1)) == [[5, 6], [7, 8]]
    assert [s.id for s in doc.segments] == [7, 5, 8, 6]


def test_large_gap_does_not_scan_empty_windows():
    class Start(float):
        def __ge__(self, other):
            if 0 < other < self:
                pytest.fail("Visited an empty interval")
            return super().__ge__(other)

    doc = fixture()
    doc.segments.append(Segment(13, Start(1_000_000_000), 1_000_000_000.5, "later"))
    assert ids(export(doc, "by_time", 3.0)) == [[2, 4, 6], [8], [13]]


@pytest.mark.parametrize("window", ["0", "-1", "nan", "inf"])
def test_invalid_time_window_preserves_an_existing_bundle(tmp_path, capsys, window):
    source = save(tmp_path)
    output = source.with_name("call.one_rag.json")
    output.write_bytes(b"prior")
    args = ["rag", str(source), "--strategy", "by_time", "--time-window", window]
    assert cli.main(args) == 1
    assert "finite positive" in capsys.readouterr().err
    assert output.read_bytes() == b"prior"


@pytest.mark.parametrize("window", [True, None, "10"])
def test_invalid_window_from_configuration_is_rejected_even_without_segments(window):
    with pytest.raises(ValueError, match="finite positive"):
        export(Transcript("none.wav", "en", []), "by_time", window)


def test_nonfinite_window_index_is_rejected():
    with pytest.raises(ValueError, match="finite window index"):
        export(fixture(), "by_time", 5e-324)


def test_topic_fallback_is_visible_and_selected_ranges_retain_names(tmp_path, capsys):
    source = save(tmp_path)
    output = tmp_path / "topic.json"
    assert cli.main(["rag", str(source), "--strategy", "by_topic", "-o", str(output)]) == 0
    assert "Strategy: by_speaker_turn" in capsys.readouterr().out
    metadata = RAGBundle.load(output).metadata
    assert metadata["requested_chunking_strategy"] == "by_topic"
    assert metadata["chunking_strategy"] == "by_speaker_turn"
    doc = fixture()
    doc.annotations = {"topics": [{"start": 100}, {"name": "Actions", "start": 1, "end": 3}]}
    bundle = export(doc, "by_topic")
    assert ids(bundle) == [[4, 6]]
    assert bundle.chunks[0].metadata["topic"] == "Actions"
    assert "requested_chunking_strategy" not in bundle.metadata


def test_missing_current_and_legacy_audio_measurements():
    doc = fixture()
    doc.segments[0].audio_state = {"prosody": None, "emotion": None}
    doc.segments[1].audio_state = {"prosody": {"pitch_median_hz": 140, "energy_median_db": -30}}
    doc.segments[2].audio_state = {
        "prosody": {"pitch": {"mean_hz": 100}, "energy": {"db_rms": 0.0}},
        "emotion": {"valence": 0.7},
    }
    doc.segments[3].audio_state = {"prosody": {"pitch": {"mean_hz": math.nan}}}
    summary = export(doc, "by_time").chunks[0].metadata["audio_state"]
    assert summary == {
        "avg_pitch_hz": 120,
        "avg_energy_db": -15.0,
        "emotions": [{"valence": 0.7}],
    }


@pytest.mark.parametrize("alias", ["direct", "hardlink", "symlink", "parent"])
def test_retrieval_output_cannot_replace_its_input(tmp_path, alias):
    source = save(tmp_path)
    original = source.read_bytes()
    output = tmp_path / "alias.json"
    if alias == "direct":
        output = source
    elif alias == "parent":
        output = tmp_path / "absent" / ".." / source.name
    elif alias == "hardlink":
        output.hardlink_to(source)
    else:
        output.symlink_to(source)
    assert cli.main(["rag", str(source), "-o", str(output)]) == 1
    assert source.read_bytes() == original
    assert not (tmp_path / "absent").exists()


def test_unwritable_or_invalid_input_and_failed_write_leave_no_partial_output(tmp_path):
    source = save(tmp_path)
    output = tmp_path / "prior.json"
    output.write_bytes(b"prior")
    bundle = export(fixture(), "by_segment")
    bundle.metadata["invalid"] = math.inf
    with pytest.raises(ValueError):
        bundle.save(output)
    assert output.read_bytes() == b"prior"
    assert not list(tmp_path.glob(".slower-whisper-*"))
    assert cli.main(["rag", str(source), "-o", str(output / "bundle.json")]) == 1
    source.write_bytes(b"{")
    assert cli.main(["rag", str(source), "-o", str(output)]) == 1
    assert output.read_bytes() == b"prior"
