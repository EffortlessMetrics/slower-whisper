"""Storage and migration of opt-in, local speaker profiles.

Only active profiles may contain templates. History never contains a voice vector.
"""

from __future__ import annotations

import os
import sqlite3
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

# Table names are distinct from the ConversationStore's per-transcript "speakers".
_SCHEMA = (
    """CREATE TABLE IF NOT EXISTS registry_meta (
        key TEXT PRIMARY KEY, value TEXT NOT NULL, updated_at TEXT DEFAULT (datetime('now'))
    )""",
    """CREATE TABLE speaker_profiles (
        id TEXT PRIMARY KEY, name TEXT NOT NULL, embedding BLOB NOT NULL,
        embedding_dim INTEGER NOT NULL, space_json TEXT, resultant_length REAL,
        metadata_json TEXT, sample_count INTEGER NOT NULL,
        created_at TEXT DEFAULT (datetime('now')), updated_at TEXT DEFAULT (datetime('now'))
    )""",
    "CREATE INDEX speaker_profiles_name ON speaker_profiles(name)",
    "CREATE INDEX speaker_profiles_space ON speaker_profiles(space_json, embedding_dim, id)",
    """CREATE TABLE speaker_history (
        id INTEGER PRIMARY KEY AUTOINCREMENT, speaker_id TEXT NOT NULL,
        operation TEXT NOT NULL, timestamp TEXT DEFAULT (datetime('now'))
    )""",
    "CREATE INDEX idx_speaker_history_speaker_id ON speaker_history(speaker_id)",
    """INSERT OR REPLACE INTO registry_meta (key, value) VALUES ('schema_version', '2')""",
)
SPEAKER_REGISTRY_SCHEMA = ";\n".join(_SCHEMA) + ";\n"
_PROFILE_FIELDS = {
    "id",
    "name",
    "embedding",
    "embedding_dim",
    "metadata_json",
    "sample_count",
    "created_at",
    "updated_at",
}
_AUDIT_FIELDS = {"id", "speaker_id", "operation", "timestamp"}


class RegistryFormatError(ValueError):
    """Safe diagnostic for a registry that cannot be opened in this mode."""


class PurgePendingError(RuntimeError):
    """The row change committed but an old copy may still be readable."""


def _version(db: sqlite3.Connection, migrate: bool) -> int:
    """Run under one writer transaction. Never infer ownership from a table name alone."""
    tables = {
        row[0]
        for row in db.execute("SELECT name FROM sqlite_master WHERE type='table'")
        if not row[0].startswith("sqlite_")
    }
    if not tables and not migrate:
        return 0
    required = {"registry_meta", "speaker_history"}
    if not tables.issuperset(required):
        raise RegistryFormatError("Use a dedicated speaker registry file")

    meta = {col[1] for col in db.execute("PRAGMA table_info(registry_meta)")}
    if not {"key", "value"}.issubset(meta):
        raise RegistryFormatError("Unrecognized speaker registry schema")
    row = db.execute("SELECT value FROM registry_meta WHERE key='schema_version'").fetchone()
    history = {col[1] for col in db.execute("PRAGMA table_info(speaker_history)")}
    if row and row[0] == "2":
        profiles = {col[1] for col in db.execute("PRAGMA table_info(speaker_profiles)")}
        if (
            tables != required | {"speaker_profiles"}
            or profiles != _PROFILE_FIELDS | {"space_json", "resultant_length"}
            or history != _AUDIT_FIELDS
        ):
            raise RegistryFormatError("Unrecognized speaker registry schema")
        return 2
    if not row or row[0] != "1":
        raise RegistryFormatError("Unsupported speaker registry schema version")
    if not migrate:
        raise RegistryFormatError(
            "Legacy speaker registry. Review retention and run 'slower-whisper speakers "
            "migrate --purge-history-vectors' with the same --registry path."
        )

    profiles = {row[1] for row in db.execute("PRAGMA table_info(speakers)")}
    if (
        tables != required | {"speakers"}
        or profiles != _PROFILE_FIELDS
        or history != _AUDIT_FIELDS | {"old_embedding", "new_embedding"}
    ):
        raise RegistryFormatError("Refusing migration of an unrecognized legacy schema")
    return 1


def _migrate(db: sqlite3.Connection) -> None:
    db.execute("ALTER TABLE speaker_history RENAME TO legacy_speaker_history")
    db.execute("DROP INDEX IF EXISTS idx_speaker_history_speaker_id")
    for statement in _SCHEMA:
        db.execute(statement)
    # NULL provenance quarantines legacy templates. Their origin cannot be inferred
    # from dimension, installed packages, or the old registry-wide default.
    db.execute(
        """INSERT INTO speaker_profiles
           (id, name, embedding, embedding_dim, metadata_json, sample_count, created_at, updated_at)
           SELECT id, name, embedding, embedding_dim, metadata_json, sample_count,
                  created_at, updated_at FROM speakers"""
    )
    db.execute(
        """INSERT INTO speaker_history (id, speaker_id, operation, timestamp)
           SELECT id, speaker_id, operation, timestamp FROM legacy_speaker_history"""
    )
    db.execute("DROP TABLE legacy_speaker_history")
    db.execute("DROP TABLE speakers")
    db.execute("INSERT OR REPLACE INTO registry_meta(key,value) VALUES ('compact_legacy','1')")


class SpeakerDatabase:
    """Serialize read/modify/write and erase obsolete pages, including a pre-existing WAL."""

    def __init__(self, path: Path, *, migrate: bool):
        self.path = path
        self._lock = threading.RLock()
        files = []
        if str(path) != ":memory:":
            if migrate and not path.is_file():
                raise RegistryFormatError("Migration requires an existing speaker registry")
            path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            files = [Path(str(path) + suffix) for suffix in ("", "-wal", "-shm", "-journal")]
            if any(
                f.is_symlink() or (f.exists() and (not f.is_file() or f.stat().st_nlink > 1))
                for f in files
            ):
                raise RegistryFormatError("Use a direct path to a private speaker registry file")
            if not path.exists():
                path.touch(mode=0o600, exist_ok=False)
        self._db = sqlite3.connect(path, check_same_thread=False, isolation_level=None)
        self._db.row_factory = sqlite3.Row
        try:
            self._db.execute("PRAGMA foreign_keys = ON")
            self._db.execute("PRAGMA secure_delete = ON")
            with self.transaction() as db:
                version = _version(db, migrate)
                if os.name == "posix":
                    for file in files:
                        if file.exists():
                            file.chmod(0o600)
                if version == 0:
                    for statement in _SCHEMA:
                        db.execute(statement)
                elif version == 1:
                    _migrate(db)
            if migrate:
                self.finish_purge()
        except BaseException:
            self.close()
            raise

    @contextmanager
    def transaction(self) -> Iterator[sqlite3.Connection]:
        with self._lock:
            self._db.execute("BEGIN IMMEDIATE")
            with self._db:
                yield self._db

    def rows(self, query: str, params: tuple = ()) -> list[sqlite3.Row]:
        with self._lock:
            return self._db.execute(query, params).fetchall()

    @contextmanager
    def scan(self, query: str, params: tuple) -> Iterator[sqlite3.Cursor]:
        """Iterate candidates from one snapshot without loading the entire registry."""
        with self._lock:
            cursor = self._db.execute(query, params)
            try:
                yield cursor
            finally:
                cursor.close()

    def finish_purge(self) -> None:
        """A committed deletion can still be visible to a concurrent WAL reader."""
        with self._lock:
            try:
                if self._db.execute(
                    "SELECT 1 FROM registry_meta WHERE key='compact_legacy'"
                ).fetchone():
                    # Forget free pages left by old SQLite builds without secure_delete.
                    self._db.execute("VACUUM")
                    self._db.execute("DELETE FROM registry_meta WHERE key='compact_legacy'")
                busy, _, _ = self._db.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()
            except sqlite3.Error as exc:
                raise PurgePendingError(
                    "The change committed but cleanup failed. Check disk space and permissions, "
                    "close other readers and run 'speakers finish-purge'."
                ) from exc
            if busy:
                raise PurgePendingError(
                    "The change committed but old database pages remain in use. "
                    "Close other readers and run 'speakers finish-purge' before claiming erasure."
                )

    def close(self) -> None:
        with self._lock:
            self._db.close()
