"""The installed readers agree on saved chunks, generated chunks and citations."""

import json
from unittest.mock import patch

import pytest

from transcription import writers
from transcription.exceptions import TranscriptionError
from transcription.integrations import SlowerWhisperLoader, SlowerWhisperReader


@pytest.mark.parametrize(
    ("reader", "package", "distribution"),
    [
        (SlowerWhisperLoader, "langchain_core", "langchain-core"),
        (SlowerWhisperReader, "llama_index", "llama-index-core"),
        (SlowerWhisperReader, "llama_index.core", "llama-index-core"),
    ],
)
def test_missing_reader_suggests_the_integration_extra(reader, package, distribution, tmp_path):
    missing = ModuleNotFoundError(name=package)
    with (
        pytest.raises(ImportError, match=distribution) as exc,
        patch("builtins.__import__", side_effect=missing),
    ):
        reader(tmp_path)._document_class()
    assert "slower-whisper[integrations]" in str(exc.value)
    assert exc.value.__cause__ is missing


@pytest.mark.parametrize("reader", [SlowerWhisperLoader, SlowerWhisperReader])
@pytest.mark.parametrize(
    "error",
    [
        ModuleNotFoundError(name="transitive_dependency"),
        ImportError("incompatible reader API"),
        RuntimeError("reader initialization failed"),
        UserWarning("incompatible runtime"),
    ],
    ids=["transitive", "incompatible", "initialization", "warning"],
)
def test_installed_reader_reports_the_original_failure(reader, error, tmp_path):
    with pytest.raises(type(error)) as exc, patch("builtins.__import__", side_effect=error):
        reader(tmp_path)._document_class()
    assert exc.value is error


class Document:
    def __init__(self, *, page_content=None, text=None, metadata):
        self.text = page_content if text is None else text
        self.metadata = metadata


@pytest.fixture(params=[SlowerWhisperLoader, SlowerWhisperReader])
def read(request, monkeypatch):
    def load(path):
        reader = request.param(path)
        monkeypatch.setattr(reader, "_document_class", lambda: Document)
        if isinstance(reader, SlowerWhisperLoader):
            return reader.load()
        return reader.load_data()

    return load


def save(path, ids=(4, 1), **fields):
    data = {
        "file": path.stem + ".wav",
        "schema_version": 2,
        "language": "fr",
        "segments": [
            {"id": key, "text": f"pâté {i}", "start": i, "end": i + 1} for i, key in enumerate(ids)
        ],
        **fields,
    }
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def chunk(ids, **fields):
    return {"id": "c", "start": 0, "end": 2, "segment_ids": ids, **fields}


def test_saved_chunks_keep_order_explicit_text_and_metadata(read, tmp_path):
    path = save(
        tmp_path / "b.json",
        chunks=[
            chunk([1, 4], speaker_ids=["spk_2"], turn_ids=["a", "b"], text=""),
            chunk([], id="excerpt", text="edited"),
        ],
    )
    save(tmp_path / "a.json", ids=(4,), chunks=[])
    original = path.read_bytes()
    docs = read(tmp_path)
    assert [doc.text for doc in docs] == ["pâté 0", "pâté 1 pâté 0", "edited"]
    assert docs[1].metadata == {
        "source": "b.wav",
        "source_path": str(path),
        "language": "fr",
        "chunk_id": "c",
        "start": 0,
        "end": 2,
        "start_time": 0,
        "end_time": 2,
        "speaker_ids": ["spk_2"],
        "speakers": ["spk_2"],
        "turn_ids": ["a", "b"],
        "segment_ids": [1, 4],
    }
    assert path.read_bytes() == original


@pytest.mark.parametrize("text", ["", "supplied"])
@pytest.mark.parametrize("key", [True, 1.0, -1, "4", 8, [1]])
def test_bad_citations_cannot_alias_a_different_passage_or_disappear(read, tmp_path, text, key):
    path = save(tmp_path / "meeting.json", chunks=[chunk([4, key], text=text)])
    with pytest.raises(ValueError, match="segment reference"):
        read(path)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("segment_ids", {}),
        ("segment_ids", ""),
        ("segment_ids", None),
        ("segment_ids", 4),
        ("speaker_ids", "spk_1"),
        ("turn_ids", {"first": 1}),
    ],
)
def test_saved_id_fields_must_be_arrays_before_conversion(read, tmp_path, field, value):
    edited = chunk([4], text="edited")
    edited[field] = value
    path = save(tmp_path / "meeting.json", chunks=[chunk([1]), edited])
    with pytest.raises(ValueError, match=rf"chunks\[1\]\.{field}"):
        read(path)


@pytest.mark.parametrize("value", [{}, ""])
def test_non_array_chunks_cannot_trigger_fallback_to_generated_text(read, tmp_path, value):
    path = save(tmp_path / "meeting.json", chunks=value)
    with pytest.raises(ValueError, match="chunks"):
        read(path)


def test_excerpts_can_omit_citations_or_provide_an_empty_array(read, tmp_path):
    excerpt = {"id": "uncited", "start": 0, "end": 1, "text": "edited"}
    path = save(tmp_path / "meeting.json", chunks=[excerpt, chunk([], text="other")])
    docs = read(path)
    assert [(d.text, d.metadata["segment_ids"]) for d in docs] == [("edited", []), ("other", [])]


def test_read_errors_keep_the_transcript_exception(read, tmp_path):
    path = tmp_path / "meeting.json"
    with pytest.raises(TranscriptionError, match="meeting.json"):
        read(path)
    for data in ("{", "[]", '{"segments": [{}]}'):
        path.write_text(data, encoding="utf-8")
        with pytest.raises(TranscriptionError, match="meeting.json"):
            read(path)


def test_partial_or_unknown_saved_chunks_are_not_silently_dropped(read, tmp_path):
    path = save(tmp_path / "meeting.json", chunks=[chunk([1]), "incorrect"])
    with pytest.raises(ValueError, match="chunk"):
        read(path)


@pytest.mark.parametrize("chunks", [None, [chunk([1], text="saved")]])
def test_duplicate_passage_ids_fail_with_saved_or_generated_chunks(read, tmp_path, chunks):
    path = save(tmp_path / "meeting.json", ids=(1, 1), chunks=chunks)
    with pytest.raises(ValueError, match="duplicate segment ID"):
        read(path)


def test_segment_lookup_is_shared_across_chunks(read, tmp_path, monkeypatch):
    iterations = 0

    class Counted(list):
        def __iter__(self):
            nonlocal iterations
            iterations += 1
            return super().__iter__()

    original = writers.transcript_from_dict

    def counted(data):
        transcript = original(data)
        transcript.segments = Counted(transcript.segments)
        return transcript

    monkeypatch.setattr(writers, "transcript_from_dict", counted)
    n = 128
    path = save(
        tmp_path / "meeting.json", ids=range(n), chunks=[chunk([i], id=f"c{i}") for i in range(n)]
    )
    assert [doc.text for doc in read(path)] == [f"pâté {i}" for i in range(n)]
    assert iterations <= 2
