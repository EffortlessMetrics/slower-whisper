"""Exercise retrieval exports with installed commands and on-disk transcripts."""

from __future__ import annotations

import json
import math

import numpy as np
import pytest

from transcription import cli, writers
from transcription.integrations.rag_export import (
    ChunkingStrategy,
    RAGBundle,
    RAGExporter,
    RAGExporterConfig,
    export_transcript_to_rag,
)
from transcription.models import Segment, Transcript
from transcription.topic_segmentation import TopicSegmenter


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


@pytest.mark.parametrize("strategy", list(ChunkingStrategy))
@pytest.mark.parametrize("bad", [0, 8, -1, False, 4.0])
def test_citation_ids_are_checked_before_embedding(strategy, bad, monkeypatch):
    doc = fixture()
    for segment, key in zip(doc.segments, [0, 8, 1, bad], strict=True):
        segment.id = key
    exporter = RAGExporter(RAGExporterConfig(chunking_strategy=strategy, include_embeddings=True))
    monkeypatch.setattr(exporter, "_generate_embeddings", lambda _: pytest.fail("unexpected batch"))
    with pytest.raises(ValueError, match="segment"):
        exporter.export(doc)


def test_cli_preserves_previous_index_on_ambiguous_ids(tmp_path, capsys):
    path = save(tmp_path)
    data = json.loads(path.read_bytes())
    data["segments"][1]["id"] = data["segments"][0]["id"]
    path.write_text(json.dumps(data), encoding="utf-8")
    out = tmp_path / "bundle.json"
    out.write_bytes(b"old index")
    assert cli.main(["rag", str(path), "--strategy", "by_segment", "-o", str(out)]) == 1
    diagnostics = capsys.readouterr()
    assert "duplicate" in diagnostics.err.lower() and "Traceback" not in diagnostics.err
    assert "Café" not in diagnostics.err
    assert out.read_bytes() == b"old index"


def test_rag_default_budget_counts_joined_words_once():
    # Independent rounding on one-word segments would let all 400 through.
    doc = Transcript("lecture.wav", "en", [Segment(i, i, i + 1, " x ") for i in range(400)])
    result = RAGExporter().export(doc)
    assert ids(result) == [list(range(394)), list(range(394, 400))]
    assert [c.metadata["token_count_estimate"] for c in result.chunks] == [512, 7]
    assert " ".join(c.text for c in result.chunks) == " ".join(["x"] * 400)
    assert result.metadata["max_chunk_tokens"] == 512


@pytest.mark.parametrize("strategy", ["by_speaker_turn", "by_time", "by_topic"])
def test_bounded_groups_preserve_local_evidence_and_oversized_segments(strategy):
    doc = fixture()
    doc.segments[0].text = "one two three"
    doc.segments[1].text = "four five six seven"
    doc.segments[1].audio_state = {
        "outcomes": [{"label": "question"}],
        "prosody": {"pitch_median_hz": 155},
    }
    doc.annotations = {"topics": [{"name": "Opening"}, {"name": "Detail", "start": 1, "end": 2}]}
    cfg = RAGExporterConfig.from_dict({"max_chunk_tokens": 3, "chunking_strategy": strategy})
    bundle = RAGExporter(cfg).export(doc)
    expected = [[2], [4], [6], [8]] if strategy == "by_speaker_turn" else [[2], [4], [6, 8]]
    if strategy == "by_topic":
        expected.append([4])
        assert [c.metadata["topic"] for c in bundle.chunks] == ["Opening"] * 3 + ["Detail"]
    assert ids(bundle) == expected
    assert [c.id for c in bundle.chunks] == [f"chunk_{i:03d}" for i in range(len(expected))]
    first, second = bundle.chunks[:2]
    assert "outcomes" not in first.metadata and "audio_state" not in first.metadata
    assert second.metadata["audio_state"] == {"avg_pitch_hz": 155}
    assert second.metadata["outcomes"] == [{"segment_id": 4, "label": "question"}]
    assert second.metadata["token_count_estimate"] == 5
    assert second.metadata["start_time"] == 1 and second.metadata["end_time"] == 2
    assert second.text == "four five six seven"


def test_cli_and_convenience_budget_agree_and_preserve_prior_output(tmp_path):
    source = save(tmp_path)
    path = tmp_path / "out.json"
    cli_args = ["rag", str(source), "-o", str(path), "--max-chunk-tokens"]
    assert cli.main([*cli_args, "1"]) == 0
    before = path.read_bytes()
    assert cli.main([*cli_args, "0"]) == 1
    assert path.read_bytes() == before
    cli_bundle = RAGBundle.load(path)
    direct = export_transcript_to_rag(fixture(), tmp_path / "other.json", max_chunk_tokens=1)
    assert ids(direct) == ids(cli_bundle) == [[2], [4], [6], [8]]
    assert cli_bundle.metadata["max_chunk_tokens"] == 1


@pytest.mark.parametrize("limit", [True, 0, -1, 1.5, "5", None])
def test_invalid_budget_is_rejected_even_on_empty_input(limit):
    with pytest.raises(ValueError, match="max_chunk_tokens"):
        RAGExporter(RAGExporterConfig(max_chunk_tokens=limit)).export(Transcript("empty", "en", []))


class CharacterTokenizer:
    @staticmethod
    def encode(text, *, add_special_tokens=True, truncation=False, verbose=False):
        assert add_special_tokens and not truncation and not verbose
        return [1, *(ord(char) for char in text if not char.isspace()), 2]


class ShortEncoder:
    """Count a character per token and cut the suffix like a short text transformer."""

    max_seq_length = 9
    default_prompt_name = "document"
    prompts = {"document": "D "}

    def __init__(self):
        self.tokenizer = CharacterTokenizer()
        self.calls = []

    def encode(self, texts, *, convert_to_numpy):
        assert convert_to_numpy
        self.calls.append(texts)
        prompt = self.prompts.get(self.default_prompt_name, "")
        ids = (self.tokenizer.encode(prompt + text) for text in texts)
        return [[sum(row[: self.max_seq_length])] for row in ids]


@pytest.mark.parametrize("strategy", list(ChunkingStrategy))
def test_transformer_limit_preserves_complete_citations_and_metadata(strategy):
    doc = fixture()
    doc.segments[0].text = "東京駅前の店"
    doc.segments[1].audio_state = {"outcomes": [{"label": "question"}]}
    doc.annotations = {"topics": [{"id": "agenda", "name": "Shop"}]}
    encoder = ShortEncoder()
    exporter = RAGExporter(RAGExporterConfig(chunking_strategy=strategy, include_embeddings=True))
    exporter._embedding_model = encoder
    bundle = exporter.export(doc)
    expected_text = [seg.text for seg in doc.segments]
    assert ids(bundle) == [[2], [4], [6], [8]]
    assert encoder.calls == [expected_text]
    keys = [2, 4, 6, 8] if strategy == ChunkingStrategy.BY_SEGMENT else range(4)
    assert [c.id for c in bundle.chunks] == [f"chunk_{key:03d}" for key in keys]
    for segment, chunk in zip(doc.segments, bundle.chunks, strict=True):
        assert chunk.text == segment.text
        assert chunk.metadata["start_time"] == segment.start
        assert chunk.metadata["end_time"] == segment.end
        assert chunk.metadata["token_count_estimate"] == 1
        assert chunk.embedding == [3 + ord("D") + sum(map(ord, segment.text))]
        assert ("outcomes" in chunk.metadata) == (segment.id == 4)
        if strategy == ChunkingStrategy.BY_TOPIC:
            assert (chunk.metadata["topic_id"], chunk.metadata["topic"]) == ("agenda", "Shop")


@pytest.mark.parametrize("strategy", list(ChunkingStrategy))
def test_oversized_single_segment_preserves_previous_bundle(
    strategy, tmp_path, capsys, monkeypatch
):
    doc = fixture()
    doc.segments[-1].text = "private"
    doc.annotations = {"topics": [{"name": "all"}]}
    source, target = tmp_path / "source.json", tmp_path / "index.json"
    writers.write_json(doc, source)
    before = source.read_bytes()
    target.write_bytes(b"prior index")
    encoder = ShortEncoder()
    monkeypatch.setattr(RAGExporter, "_get_embedding_model", lambda _: encoder)
    assert (
        cli.main(["rag", str(source), "--strategy", strategy.value, "--embed", "-o", str(target)])
        == 1
    )
    diagnostics = capsys.readouterr()
    assert "segment 8" in diagnostics.err.lower() and "9" in diagnostics.err
    assert "private" not in diagnostics.err and "Traceback" not in diagnostics.err
    assert target.read_bytes() == b"prior index" and source.read_bytes() == before
    assert encoder.calls == []


def test_default_prompt_is_part_of_the_model_input_budget():
    doc = fixture()
    exporter = RAGExporter(RAGExporterConfig(include_embeddings=True))
    encoder = ShortEncoder()
    exporter._embedding_model = encoder
    assert ids(exporter.export(doc)) == [[2], [4], [6], [8]]
    encoder.default_prompt_name = None
    assert ids(exporter.export(doc)) == [[2, 4], [6], [8]]


def test_unbounded_static_encoder_keeps_the_word_budget():
    encoder = ShortEncoder()
    encoder.max_seq_length = float("inf")
    encoder.encode = lambda texts, **kw: [[len(text)] for text in texts]
    exporter = RAGExporter(RAGExporterConfig(include_embeddings=True))
    exporter._embedding_model = encoder
    assert ids(exporter.export(fixture())) == [[2, 4], [6], [8]]


@pytest.mark.parametrize("group", ["text", "common", "chat_template"])
def test_saved_processing_limit_includes_the_prompt_and_special_tokens(group):
    class Saved(ShortEncoder):
        max_seq_length = 32
        processing_kwargs = {group: {"max_length": 9}}

        def __getitem__(self, index):
            assert index == 0
            return self

        def preprocess(self, texts, *, prompt, processing_kwargs=None):
            assert prompt == "D "
            (text,) = texts
            row = self.tokenizer.encode(prompt + text)
            if processing_kwargs:
                assert processing_kwargs[group]["truncation"] is False
                assert processing_kwargs[group]["max_length"] is None
                return {"input_ids": [row]}
            return {"input_ids": [row[:9]]}

    encoder = Saved()
    exporter = RAGExporter(RAGExporterConfig(include_embeddings=True))
    exporter._embedding_model = encoder
    assert ids(exporter.export(fixture())) == [[2], [4], [6], [8]]
    assert encoder.processing_kwargs == {group: {"max_length": 9}}


@pytest.mark.parametrize("limit", [False, 0, -1, "9", 1.5, float("-inf"), float("nan")])
def test_invalid_encoder_window_fails_before_inference(limit):
    encoder = ShortEncoder()
    encoder.max_seq_length = limit
    exporter = RAGExporter(RAGExporterConfig(include_embeddings=True))
    exporter._embedding_model = encoder
    with pytest.raises(ValueError, match="positive embedding model"):
        exporter.export(fixture())
    assert encoder.calls == []


def test_tokenizer_error_does_not_echo_private_input_or_replace_the_index(
    tmp_path, capsys, monkeypatch
):
    encoder = ShortEncoder()

    def fail(text, **kwargs):
        raise ValueError(f"Tokenizer could not parse {text}")

    monkeypatch.setattr(encoder.tokenizer, "encode", fail)
    monkeypatch.setattr(RAGExporter, "_get_embedding_model", lambda _: encoder)
    source = save(tmp_path)
    output = tmp_path / "bundle.json"
    output.write_bytes(b"old")
    assert cli.main(["rag", str(source), "--embed", "-o", str(output)]) == 1
    message = capsys.readouterr().err
    assert "count tokens" in message and "Café" not in message and "Traceback" not in message
    assert output.read_bytes() == b"old" and encoder.calls == []


def test_empty_or_text_only_exports_do_not_load_the_encoder(monkeypatch):
    monkeypatch.setattr(
        RAGExporter, "_get_embedding_model", lambda _: pytest.fail("unexpected model load")
    )
    exporter = RAGExporter(RAGExporterConfig(include_embeddings=True))
    assert exporter.export(Transcript("empty.wav", "en", [])).chunks == []
    assert ids(RAGExporter().export(fixture())) == [[2, 4], [6], [8]]


def test_one_embedding_per_split_with_no_loss_or_reordering():
    class Encoder:
        def encode(self, texts, *, convert_to_numpy):
            assert convert_to_numpy and texts == ["Café", "yes", "okay", "done"]
            return np.arange(8, dtype=np.float32).reshape(4, 2)

    exporter = RAGExporter(RAGExporterConfig(include_embeddings=True, max_chunk_tokens=1))
    exporter._embedding_model = Encoder()
    chunks = exporter.export(fixture()).chunks
    assert [c.embedding for c in chunks] == [[0, 1], [2, 3], [4, 5], [6, 7]]


@pytest.mark.parametrize(
    "output",
    [
        np.zeros(3),
        np.zeros((3, 0)),
        np.zeros((3, 1, 2)),
        np.zeros((2, 1)),
        np.array([[False]] * 3),
        np.array([["bad"]] * 3),
        np.array([[1], [2], [np.nan]]),
        np.array([[np.inf], [2], [3]]),
    ],
)
def test_bad_encoder_never_returns_a_partial_or_unusable_bundle(output):
    class Encoder:
        def encode(self, *args, **kwargs):
            return output

    exporter = RAGExporter(RAGExporterConfig(include_embeddings=True))
    exporter._embedding_model = Encoder()
    with pytest.raises(ValueError, match="embedding"):
        exporter.export(fixture())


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


@pytest.mark.parametrize("annotations", [None, {}, {"semantic": {}}, {"topics": []}])
def test_topic_fallback_is_visible(annotations, tmp_path, capsys):
    doc = fixture()
    doc.annotations = annotations
    source = tmp_path / "recording.json"
    writers.write_json(doc, source)
    output = tmp_path / "topic.json"
    assert cli.main(["rag", str(source), "--strategy", "by_topic", "-o", str(output)]) == 0
    assert "Strategy: by_speaker_turn" in capsys.readouterr().out
    metadata = RAGBundle.load(output).metadata
    assert metadata["requested_chunking_strategy"] == "by_topic"
    assert metadata["chunking_strategy"] == "by_speaker_turn"


def test_selected_ranges_retain_names():
    doc = fixture()
    doc.annotations = {"topics": [{"start": 100}, {"name": "Actions", "start": 1, "end": 3}]}
    bundle = export(doc, "by_topic")
    assert ids(bundle) == [[4, 6]]
    assert bundle.chunks[0].metadata["topic"] == "Actions"
    assert "requested_chunking_strategy" not in bundle.metadata


def test_export_preserves_generated_topic_ids_across_splits(tmp_path):
    doc = fixture()
    (topic,) = TopicSegmenter().segment([{"start": 0, "end": 4, "text": "opening discussion"}])
    doc.annotations = {"topics": [topic.to_dict()]}
    source = tmp_path / "recording.json"
    writers.write_json(doc, source)
    assert cli.main(["rag", str(source), "--strategy", "by_topic", "--max-chunk-tokens", "2"]) == 0
    bundle = RAGBundle.load(tmp_path / "recording_rag.json")
    assert ids(bundle) == [[2, 4], [6, 8]]
    for chunk in bundle.chunks:
        assert chunk.metadata["topic"] == chunk.metadata["topic_id"] == topic.id
        assert "summary_text" not in chunk.metadata


@pytest.mark.parametrize("scrambled", [False, True])
def test_overlapping_topics_observe_source_order_and_inclusive_boundaries(scrambled):
    doc = fixture()
    doc.segments.append(Segment(17, 4, 4, "instant"))
    if scrambled:
        doc.segments.reverse()
    doc.annotations = {
        "topics": [
            {"id": "sales", "name": "Sales", "start": 1, "end": 4},
            {"label": "Later", "start": 2, "end": 4},
            {"start": 0, "end": 3},
            {"name": "outside", "start": 9},
        ]
    }
    bundle = export(doc, "by_topic")
    expected = [[4, 6, 8, 17], [6, 8, 17], [4, 6]]
    assert ids(bundle) == [group[::-1] if scrambled else group for group in expected]
    assert [c.metadata["topic"] for c in bundle.chunks] == ["Sales", "Later", "unknown"]
    assert bundle.chunks[0].metadata["topic_id"] == "sales"
    assert "topic_id" not in bundle.chunks[1].metadata


def test_disjoint_topics_do_not_rescan_the_entire_ordered_recording():
    class Recording(list):
        visits = 0

        def __iter__(self):
            for item in super().__iter__():
                self.visits += 1
                yield item

        def __getitem__(self, index):
            self.visits += 1
            return super().__getitem__(index)

    segments = Recording(Segment(i, i, i + 1, "x") for i in range(1000))
    doc = Transcript("episode.wav", "en", segments)
    doc.annotations = {"topics": [{"start": i, "end": i + 10} for i in range(0, len(segments), 10)]}
    bundle = export(doc, "by_topic")
    assert ids(bundle) == [list(range(i, i + 10)) for i in range(0, len(segments), 10)]
    assert segments.visits < 15 * len(segments)


@pytest.mark.parametrize(
    "topics",
    [
        None,
        {},
        "",
        False,
        0,
        "a label",
        {"name": "unexpected"},
        ["a label"],
        [None],
        [{"start": "1"}],
        [{"end": True}],
        [{"start": -1}],
        [{"start": 2, "end": 1}],
    ],
)
def test_invalid_topic_range_keeps_the_existing_bundle(topics, tmp_path, capsys):
    doc = fixture()
    doc.annotations = {"topics": topics}
    source = tmp_path / "recording.json"
    path = tmp_path / "existing.json"
    writers.write_json(doc, source)
    path.write_bytes(b"prior")
    assert cli.main(["rag", str(source), "--strategy", "by_topic", "-o", str(path)]) == 1
    assert path.read_bytes() == b"prior"
    assert "topic" in capsys.readouterr().err.lower()


@pytest.mark.parametrize("annotations", [[], "unexpected"])
def test_malformed_annotations_only_block_topic_export(annotations):
    doc = fixture()
    doc.annotations = annotations
    with pytest.raises(ValueError, match="topic"):
        export(doc, "by_topic")
    assert ids(export(doc, "by_speaker_turn")) == [[2, 4], [6], [8]]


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
