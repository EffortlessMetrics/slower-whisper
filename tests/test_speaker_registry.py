"""Biometric lifecycle tests. Array fixtures are random, never recordings."""

from __future__ import annotations

import json
import os
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from transcription import EmbeddingSpace, SpeakerRegistry
from transcription._speaker_db import PurgePendingError, RegistryFormatError
from transcription.speaker_identity import Speaker, SpeakerVector

SPACE = EmbeddingSpace("custom", "example", "model-1", 128, "mono-16k")


def sample(seed: int = 1, space: EmbeddingSpace = SPACE) -> SpeakerVector:
    values = np.random.default_rng(seed).normal(size=space.dimension)
    return SpeakerVector((values / np.linalg.norm(values)).astype("<f4"), space)


def test_serialization_omits_nonfinite_and_nested_legacy_descriptors():
    legacy = {"label": "Reader", "rank": 1, "bad": float("nan"), "raw": [0.01]}
    data = Speaker("id", "Name", metadata=legacy).to_dict()
    assert data["metadata"] == {"label": "Reader", "rank": 1}
    assert json.loads(json.dumps(data, allow_nan=False)) == data


def stored(path: Path, key: str) -> bytes:
    with closing(sqlite3.connect(path)) as db:
        return db.execute("SELECT embedding FROM speaker_profiles WHERE id=?", (key,)).fetchone()[0]


def assert_purged(path: Path, values: list[bytes]) -> None:
    for file in path.parent.glob(path.name + "*"):
        data = file.read_bytes()
        if any(value in data or value[48:240] in data for value in values):
            pytest.fail(f"Stale template remained in {file.suffix}")


def test_only_single_audited_access_exposes_a_vector(tmp_path, caplog):
    path = tmp_path / "private" / "speakers.sqlite"
    template = sample()
    with SpeakerRegistry(path) as registry:
        identifier = registry.register_speaker("Author", template, {"role": "reader"})
        assert registry.list_speakers()[0].space == SPACE
        for speaker in (
            registry.get_speaker(identifier),
            registry.get_speaker_by_name("Author"),
            *registry.list_speakers(),
            registry.match_speaker(template).speaker,
            registry.rank_speakers(template)[0].speaker,
        ):
            assert speaker.embedding is None
            assert "embedding" not in speaker.to_dict()
            assert speaker.to_dict()["space"]["normalization"] == "l2-float32-v1"
        with pytest.raises(ValueError, match="purpose"):
            registry.read_template(identifier, purpose="print")
        with pytest.warns(UserWarning, match="biometric template"):
            vector = registry.read_template(identifier, purpose="verification")
        assert vector.space == SPACE
        assert np.allclose(vector, template)
        profile = Speaker(
            identifier, "Author", vector, {"Embedding": [1.5], "list": [10], "role": "reader"}
        )
        assert profile.to_dict()["metadata"] == {"role": "reader"}
        assert "embedding" not in profile.to_dict()
        assert str(vector) == repr(vector) == "<speaker template withheld>"
        events = registry.export_speaker(identifier)
        assert [item["operation"] for item in events["history"]] == [
            "register",
            "read_verification",
        ]
        logs = (
            json.dumps([profile.to_dict(), events, registry.stats()]) + repr(profile) + caplog.text
        )
        assert str(float(vector[0])) not in logs
        assert "embedding" not in logs
        for metadata in (
            {"vector": "data"},
            {"private": float("nan")},
            {"private": float("inf")},
            {"Nested": [1]},
            {"VoicePrint": 1.234},
            {"template": "hidden"},
        ):
            with pytest.raises(ValueError, match="metadata"):
                registry.register_speaker("invalid", template, metadata)
        assert len(registry.list_speakers()) == 1
        if os.name == "posix":
            assert path.stat().st_mode & 0o777 == 0o600
            assert path.parent.stat().st_mode & 0o777 == 0o700


@pytest.mark.parametrize("journal", ["delete", "wal"])
def test_purge_removes_all_stored_copies(tmp_path, journal):
    path = tmp_path / "profiles.db"
    with closing(sqlite3.connect(path)) as db:
        assert db.execute(f"PRAGMA journal_mode={journal}").fetchone()[0] == journal
    with SpeakerRegistry(path) as registry:
        key = registry.register_speaker("First", sample())
        second = registry.register_speaker("Unrelated", sample(91))
        old = [stored(path, key)]
        for i in range(2, 6):
            assert registry.update_speaker(
                key, sample(i), strategy="replace" if i == 3 else "average"
            )
            assert_purged(path, old)
            old.append(stored(path, key))
        assert registry.delete_speaker(key)
        assert not registry.delete_speaker(key)
        assert registry.get_speaker(key) is None
        assert registry.read_template(key, purpose="migration") is None
        data = registry.export_speaker(key)
        assert data["profile"] is None
        assert [event["operation"] for event in data["history"]] == [
            "register",
            *(["update"] * 4),
            "delete",
        ]
        assert all(set(event) == {"operation", "timestamp"} for event in data["history"])
        assert registry.match_speaker(sample(91)).speaker.id == second
        with closing(sqlite3.connect(path)) as db:
            assert (
                db.execute("SELECT count(*) FROM speaker_profiles WHERE id=?", (key,)).fetchone()[0]
                == 0
            )
            assert {r[1] for r in db.execute("PRAGMA table_info(speaker_history)")} == {
                "id",
                "speaker_id",
                "operation",
                "timestamp",
            }
        assert_purged(path, old)
    assert_purged(path, old)


def test_reader_prevents_false_purge_confirmation(tmp_path):
    path = tmp_path / "voice.db"
    with closing(sqlite3.connect(path)) as reader:
        reader.execute("PRAGMA journal_mode=WAL")
        with SpeakerRegistry(path) as registry:
            registry._storage.rows("PRAGMA busy_timeout=1")
            key = registry.register_speaker("Example", sample())
            reader.execute("BEGIN")
            template = reader.execute("SELECT embedding FROM speaker_profiles").fetchone()[0]
            with pytest.raises(PurgePendingError, match="committed.*finish-purge"):
                registry.delete_speaker(key)
            assert registry.get_speaker(key) is None
            assert reader.execute("SELECT count(*) FROM speaker_profiles").fetchone()[0] == 1
            reader.rollback()
            registry.finish_purge()
            assert_purged(path, [template])


def legacy(path: Path) -> list[bytes]:
    old = [sample(i).tobytes() for i in range(4)]
    with closing(sqlite3.connect(path)) as db, db:
        db.executescript("""
        PRAGMA secure_delete=OFF;
        CREATE TABLE registry_meta (key TEXT PRIMARY KEY,value TEXT NOT NULL,updated_at TEXT);
        INSERT INTO registry_meta(key,value) VALUES('schema_version','1');
        CREATE TABLE speakers (
            id TEXT PRIMARY KEY,name TEXT,embedding BLOB,embedding_dim INTEGER,
            metadata_json TEXT,sample_count INTEGER,created_at TEXT,updated_at TEXT);
        CREATE TABLE speaker_history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,speaker_id TEXT,operation TEXT,
            old_embedding BLOB,new_embedding BLOB,timestamp TEXT DEFAULT (datetime('now')));
        CREATE INDEX idx_speaker_history_speaker_id ON speaker_history(speaker_id);
        """)
        db.execute(
            "INSERT INTO speakers VALUES ('present','Known',?,128,NULL,2,NULL,NULL)", (old[-1],)
        )
        db.executemany(
            "INSERT INTO speaker_history (speaker_id,operation,old_embedding,new_embedding) VALUES (?,?,?,?)",
            [
                ("forgotten", "register", None, old[0]),
                ("forgotten", "update", old[0], old[1]),
                ("forgotten", "delete", old[1], None),
                ("present", "register", None, old[2]),
                ("present", "update", old[2], old[-1]),
            ],
        )
    return old


def test_v1_requires_explicit_purge_and_reenrollment(tmp_path):
    path = tmp_path / "old.sqlite"
    old = legacy(path)
    with pytest.raises(RegistryFormatError, match="migrate --purge-history-vectors"):
        SpeakerRegistry(path)
    with closing(sqlite3.connect(path)) as db:
        assert db.execute("SELECT count(old_embedding) FROM speaker_history").fetchone()[0] == 3
    with SpeakerRegistry(path, purge_history_vectors=True) as registry:
        assert registry.stats()["unverified_legacy_profiles"] == 1
        assert registry.get_speaker("present").space is None
        assert registry.match_speaker(sample(3), threshold=0) is None
        assert registry.match_speaker(np.asarray(sample(3)), threshold=0) is None
        with pytest.raises(ValueError, match="legacy"):
            registry.read_template("present", purpose="verification")
        with pytest.raises(ValueError, match="across"):
            registry.update_speaker("present", sample(4))
        assert len(registry.export_speaker("forgotten")["history"]) == 3
        assert_purged(path, old[:-1])
        assert registry.update_speaker("present", sample(4), strategy="replace")
        assert registry.stats()["unverified_legacy_profiles"] == 0
        assert registry.match_speaker(sample(4)).speaker.id == "present"
        assert registry.delete_speaker("present")
    assert_purged(path, old)
    with SpeakerRegistry(path, purge_history_vectors=True) as registry:
        assert registry.stats()["speaker_count"] == 0
        assert len(registry.export_speaker("present")["history"]) == 4


def test_reject_other_stores_and_unknown_migrations_without_mutating_them(tmp_path):
    from transcription.store.store import SQLiteConversationStore

    path = tmp_path / "transcripts.db"
    with SQLiteConversationStore(path):
        pass
    legacy_path = tmp_path / "altered.db"
    legacy(legacy_path)
    with closing(sqlite3.connect(legacy_path)) as db:
        db.execute("ALTER TABLE speakers ADD COLUMN user_data TEXT")
    for file in (path, legacy_path):
        file.chmod(0o644)
        before = file.read_bytes(), file.stat().st_mode
        with pytest.raises(RegistryFormatError):
            SpeakerRegistry(file, purge_history_vectors=True)
        assert before == (file.read_bytes(), file.stat().st_mode)
    with pytest.raises(RegistryFormatError):
        SpeakerRegistry(tmp_path / "absent.db", purge_history_vectors=True)
    assert not (tmp_path / "absent.db").exists()


@pytest.mark.skipif(os.name != "posix", reason="POSIX links and mode bits")
@pytest.mark.parametrize("suffix", ["", "-wal", "-shm", "-journal"])
def test_never_open_linked_database_files(tmp_path, suffix):
    path = tmp_path / "registry.db"
    target = tmp_path / "other"
    target.write_text("unrelated")
    Path(str(path) + suffix).symlink_to(target)
    with pytest.raises(RegistryFormatError):
        SpeakerRegistry(path)
    assert target.read_text() == "unrelated"


@pytest.mark.parametrize(
    "change",
    [
        {"backend": "second"},
        {"revision": "v2"},
        {"preprocessing": "other"},
        {"model": "alternative"},
        {"dimension": 64},
    ],
)
def test_embedders_never_cross_spaces(change):
    other = replace(SPACE, **change)
    with SpeakerRegistry(":memory:") as registry:
        key = registry.register_speaker("first", sample())
        assert not registry.rank_speakers(sample(space=other))
        assert registry.match_speaker(np.asarray(sample())) is None
        with pytest.raises(ValueError, match="origin"):
            registry.match_speaker(sample(), space=other)
        with pytest.raises(ValueError, match="across"):
            registry.update_speaker(key, sample(space=other))
        assert registry.get_speaker(key).sample_count == 1
        assert registry.update_speaker(key, sample(space=other), strategy="replace")
        assert registry.match_speaker(sample(space=other)).speaker.space == other
        assert registry.match_speaker(sample()) is None


@pytest.mark.parametrize(
    "invalid", [[], [0, 0], [float("nan")], [float("inf")], [[1, 2]], ["1"], [1 + 2j]]
)
def test_invalid_vectors_are_rejected(invalid):
    with SpeakerRegistry(":memory:") as registry:
        with pytest.raises(ValueError):
            registry.register_speaker("Invalid", np.asarray(invalid))
        assert not registry.list_speakers()


def test_equal_weight_centroid_and_concurrent_updates(tmp_path):
    path = tmp_path / "profiles.db"
    samples = [sample(i) for i in range(27)]
    with SpeakerRegistry(path) as one, SpeakerRegistry(path) as two:
        key = one.register_speaker("first", samples[0])

        def update(i):
            return (one if i % 2 else two).update_speaker(key, samples[i])

        with ThreadPoolExecutor(max_workers=4) as pool:
            assert all(pool.map(update, range(1, len(samples))))
        assert one.get_speaker(key).sample_count == len(samples)
        expected = np.sum(samples, axis=0, dtype=np.float64)
        with pytest.warns(UserWarning, match="migration"):
            result = two.read_template(key, purpose="migration")
        np.testing.assert_allclose(result, expected / np.linalg.norm(expected), atol=1e-6)
        one.register_speaker("different", sample(89))
        matches = two.rank_speakers(sample(89), limit=2)
        assert [m.speaker.name for m in matches] == ["different", "first"]
        assert one.match_speaker(sample(89), matches[0].similarity) is not None
        for threshold in (-1.0, float("nan"), 2.0):
            with pytest.raises(ValueError):
                two.match_speaker(sample(), threshold)
        with pytest.raises(ValueError):
            one.rank_speakers(sample(), limit=0)


def test_incomplete_profiles_rejected_before_migration_or_listing(tmp_path):
    path = tmp_path / "missing.db"
    with SpeakerRegistry(path) as registry:
        registry.register_speaker("Reader", sample())
    with closing(sqlite3.connect(path)) as db:
        db.execute("ALTER TABLE speaker_profiles RENAME COLUMN space_json TO other")
    before = path.read_bytes()
    for migrate in (False, True):
        with pytest.raises(RegistryFormatError, match="schema"):
            SpeakerRegistry(path, purge_history_vectors=migrate)
        assert path.read_bytes() == before


def test_transformed_coordinates_cannot_inherit_embedding_origin():
    source = sample()
    with SpeakerRegistry(":memory:") as registry:
        key = registry.register_speaker("Reader", source)
        for transformed in (source[::-1], source[np.arange(128)[::-1]], -source, source + 1):
            assert getattr(transformed, "space", None) is None
            assert not registry.rank_speakers(transformed)
            with pytest.raises(ValueError, match="across"):
                registry.update_speaker(key, transformed)
        with pytest.raises(ValueError):
            source[:] = source[::-1]
        assert registry.match_speaker(source).speaker.id == key


@pytest.mark.parametrize("scale", [1e-300, 1.0, 1e300])
def test_finite_scale_and_exact_cosine_boundary(scale):
    space = replace(SPACE, dimension=2)
    values = np.array([scale, scale])
    with SpeakerRegistry(":memory:") as registry:
        key = registry.register_speaker("Reader", values, space=space)
        assert registry.match_speaker(values, space=space, threshold=1).speaker.id == key
        assert registry.match_speaker(np.ones(2), space=space, threshold=1).similarity == 1
        assert registry.match_speaker(np.array([1, 1.0001]), space=space, threshold=1) is None
        assert registry.rank_speakers(-values, space=space)[0].similarity == -1


def test_exact_top_tie_abstains_without_hiding_candidates(tmp_path):
    with SpeakerRegistry(tmp_path / "voices.db") as registry:
        first = registry.register_speaker("One", sample())
        second = registry.register_speaker("Two", sample())
        ranking = registry.rank_speakers(sample(), limit=2)
        assert {item.speaker.id for item in ranking} == {first, second}
        assert ranking[0].similarity == ranking[1].similarity == 1
        assert registry.match_speaker(sample(), threshold=0) is None
        assert registry.delete_speaker(second)
        assert registry.match_speaker(sample(), threshold=1).speaker.id == first


def test_speaker_command_migration_reports_legacy_status_and_purges_history(tmp_path, capsys):
    from transcription.cli import main

    path = tmp_path / "old.sqlite"
    old = legacy(path)
    command = ["speakers", "migrate", "--registry", str(path), "--purge-history-vectors"]
    assert main(command) == 0
    output = capsys.readouterr()
    assert "schema 2 ready" in output.out and "re-enrollment" in output.out
    assert not output.err
    assert_purged(path, old[:-1])
    assert main(["speakers", "stats", "--registry", str(path), "--format", "json"]) == 0
    stats = json.loads(capsys.readouterr().out)
    assert stats["unverified_legacy_profiles"] == 1
    with SpeakerRegistry(path) as registry:
        assert registry.match_speaker(sample(3), threshold=0) is None
