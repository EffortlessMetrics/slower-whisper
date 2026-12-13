"""Check the documented schema migration against the installed transcript and export APIs."""

from __future__ import annotations

import copy
import json

import pytest

from transcription import load_transcript, save_transcript
from transcription.integrations.rag_export import ChunkingStrategy, RAGExporter, RAGExporterConfig
from transcription.schema import (
    SchemaMigrationError,
    SchemaVersionError,
    auto_migrate,
    detect_schema_version,
    migrate_data,
    migrate_v1_to_v2,
    validate_data,
)
from transcription.store import ConversationStore, SemanticQuery, StoreQuery


def legacy():
    return {
        "file": "archive.wav",
        "language": "fr",
        "segments": [
            {"start": 0, "end": 1, "text": "Un"},
            {"id": 0, "start": 1, "end": 2, "text": "Deux"},
            {"start": 2, "end": 3, "text": "Trois"},
            {"id": 8, "start": 3, "end": 4, "text": "Quatre"},
            {"id": 2, "start": 4, "end": 5, "text": "Cinq"},
        ],
        "annotations": {"source_ids": [8, 2]},
        "meta": {"diarization": {}},
    }


def test_migration_keeps_existing_ids_and_allocates_missing_ids_before_export(tmp_path):
    source = legacy()
    original = copy.deepcopy(source)
    assert detect_schema_version(source) == "v1"
    migrated = auto_migrate(source)
    assert migrated == migrate_v1_to_v2(source) == migrate_data(source, "v1")
    assert migrated["schema_version"] == 2
    assert migrated["file"] == migrated["file_name"] == "archive.wav"
    assert migrated["meta"]["diarization"] == {"requested": False, "status": "disabled"}
    assert migrated["annotations"] == {"source_ids": [8, 2]}
    assert validate_data(migrated, "transcript-v2")
    path = tmp_path / "transcript.json"
    path.write_text(json.dumps(migrated), encoding="utf-8")
    transcript = load_transcript(path, strict=True)
    save_transcript(transcript, path)
    restored = load_transcript(path, strict=True)
    bundle = RAGExporter(RAGExporterConfig(chunking_strategy=ChunkingStrategy.BY_SEGMENT)).export(
        restored
    )
    expected = [1, 0, 3, 8, 2]
    assert [c.id for c in bundle.chunks] == [f"chunk_{i:03d}" for i in expected]
    assert [c.metadata["segment_ids"] for c in bundle.chunks] == [[i] for i in expected]
    assert [c.text for c in bundle.chunks] == [s["text"] for s in source["segments"]]
    assert restored.language == "fr"
    migrated["annotations"]["source_ids"].append(77)
    migrated["segments"][0]["text"] = ""
    assert source == original


def test_missing_ids_are_sequential_even_when_a_python_mapping_is_reused():
    row = {"start": 0, "end": 1, "text": "Repeat"}
    source = {"file": "a.wav", "language": "en", "segments": [row] * 3}
    assert [s["id"] for s in auto_migrate(source)["segments"]] == [0, 1, 2]
    assert "id" not in row


def test_action_item_search_returns_the_same_passage_before_and_after_migration(tmp_path):
    source = {
        "file": "meeting.wav",
        "segments": [
            {"id": 8, "text": "Intro"},
            {"text": "Assign budget"},
            {"text": "Goodbye"},
        ],
        "annotations": {
            "semantic": {
                "actions": [{"text": "Follow up", "segment_ids": [1]}],
                "matches": [{"segment_id": 2}],
            },
            "speaker_identity": {"a": {"evidence": {"segment_id": 8}}},
        },
    }
    migrated = auto_migrate(source)
    assert validate_data(migrated, "transcript-v2")
    query = StoreQuery(semantic=SemanticQuery(has_action_items=True))
    for label, data in (("original", source), ("migrated", migrated)):
        path = tmp_path / f"{label}.json"
        path.write_text(json.dumps(data), encoding="utf-8")
        with ConversationStore(tmp_path / f"{label}.db") as store:
            assert store.ingest_file(path) == 3
            (entry,) = store.search(query)
            assert (entry["segment_index"], entry["text"]) == (1, "Assign budget")
    assert [s["id"] for s in migrated["segments"]] == [8, 1, 2]
    assert migrated["annotations"] == source["annotations"]


def test_collision_does_not_displace_another_legacy_position():
    # The first passage has lost its implicit ID to the last. Reserve position
    # one before choosing a replacement, even when there are no annotations.
    source = {"file": "a.wav", "segments": [{}, {}, {"id": 0}]}
    assert [s["id"] for s in auto_migrate(source)["segments"]] == [2, 1, 0]


@pytest.mark.parametrize("ref", [0, 1])
@pytest.mark.parametrize(
    "reference",
    [
        lambda i: {"turns": [{"segment_ids": [i]}]},
        lambda i: {"chunks": [{"segment_ids": [i]}]},
        lambda i: {"annotations": {"semantic": {"actions": [{"segment_ids": [i]}]}}},
        lambda i: {"annotations": {"semantic": {"matches": [{"segment_id": i}]}}},
        lambda i: {"annotations": {"speaker_identity": {"a": {"evidence": {"segment_id": i}}}}},
    ],
    ids=["turn", "chunk", "action", "match", "speaker"],
)
def test_reject_ambiguous_or_dangling_references_before_allocating_ids(ref, reference):
    # Both passages claim 0. Neither claimed 1, even if it would be allocated.
    data = {"file": "meeting.wav", "segments": [{}, {"id": 0}], **reference(ref)}
    before = copy.deepcopy(data)
    with pytest.raises(SchemaMigrationError, match="reference"):
        auto_migrate(data)
    assert data == before


@pytest.mark.parametrize("ids", [[False], [1.0], [-1], ["0"], [None], [{}], "0"])
def test_malformed_references_do_not_coerce_to_passage_ids(ids):
    data = {"file": "test.wav", "segments": [{}, {}], "chunks": [{"segment_ids": ids}]}
    with pytest.raises(SchemaMigrationError, match="reference"):
        auto_migrate(data)


@pytest.mark.parametrize("version", [1, "1", "v1", None])
def test_api_filename_becomes_the_required_file_field(version):
    source = {"file_name": "old.wav", "language": "en", "segments": []}
    if version is not None:
        source["schema_version"] = version
    migrated = auto_migrate(source)
    assert migrated["file"] == migrated["file_name"] == "old.wav"
    assert "file" not in source
    assert validate_data(migrated, "transcript-v2")


@pytest.mark.parametrize("bad", [-1, None, 0.0, True, "1", [], 8])
def test_ambiguous_segment_ids_fail_without_changing_the_input(bad):
    data = legacy()
    data["segments"][2]["id"] = bad
    before = copy.deepcopy(data)
    for migrate in (migrate_v1_to_v2, auto_migrate):
        with pytest.raises(SchemaMigrationError, match="segment") as result:
            migrate(data)
        assert result.value.from_version == "v1"
        assert result.value.to_version == "v2"
        assert "Deux" not in str(result.value)
        assert before == data


@pytest.mark.parametrize(
    "changes",
    [
        {"file_name": "different.wav"},
        {"file": "  "},
        {"file": None},
        {"segments": "no"},
        {"segments": [None]},
    ],
)
def test_invalid_identity_or_segments_fail_with_a_migration_error(changes):
    with pytest.raises(SchemaMigrationError):
        auto_migrate({**legacy(), **changes})


@pytest.mark.parametrize("bad", [None, True, {}, ""])
def test_invalid_version_is_not_guessed_from_filename(bad):
    with pytest.raises(SchemaVersionError):
        auto_migrate({**legacy(), "schema_version": bad})


def test_already_current_data_is_copied_and_no_unsupported_version_is_downgraded():
    source = {**legacy(), "schema_version": 2}
    assert detect_schema_version(source) == "v2"
    result = auto_migrate(source)
    assert result == source
    result["segments"].clear()
    assert source["segments"]
    with pytest.raises(SchemaMigrationError, match="No migration path"):
        auto_migrate({**source, "schema_version": 3})


def test_legacy_defaults_do_not_overwrite_nested_values():
    data = {
        "file": "old.wav",
        "segments": [{"id": 10**12, "speaker": {"id": "a"}, "audio_state": {"legacy": True}}],
        "meta": {"diarization": {"requested": True, "status": "skipped"}},
    }
    migrated = migrate_v1_to_v2(data)
    assert migrated["language"] == "en"
    assert migrated["meta"] == data["meta"]
    assert migrated["segments"] == [
        {**data["segments"][0], "start": 0.0, "end": 0.0, "text": "", "tone": None, "words": None}
    ]
    with pytest.raises(SchemaMigrationError, match="filename"):
        migrate_v1_to_v2({"segments": []})
