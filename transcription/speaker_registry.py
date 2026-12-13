"""Opt-in experimental speaker profiles. The registry is local and unencrypted."""

from __future__ import annotations

import heapq
import json
import math
import sqlite3
import uuid
import warnings
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

import numpy as np

from ._speaker_db import SpeakerDatabase
from ._speaker_samples import SampleError
from ._speaker_vectors import EmbeddingSpace, SpeakerVector, cosine_scorer, extend_centroid, prepare

_PUBLIC = "id, name, metadata_json, created_at, updated_at, sample_count, space_json, embedding_dim"


def _metadata(data: Any) -> dict[str, Any] | None:
    """Expose descriptive metadata only, including on imported v1 profiles."""
    if not isinstance(data, dict):
        return None
    return {
        key: value
        for key, value in data.items()
        if isinstance(key, str)
        and key.casefold() not in {"embedding", "embeddings", "voiceprint", "vector", "template"}
        and (value is None or isinstance(value, str | bool | int | float))
        and (not isinstance(value, float) or math.isfinite(value))
    }


def validate_profile(name: str, metadata: dict[str, Any] | None) -> None:
    """Reject invalid enrollment data before extracting or storing a voice template."""
    if not isinstance(name, str) or not name.strip():
        raise SampleError("A speaker name is required")
    if metadata is not None and (
        not isinstance(metadata, dict) or set(_metadata(metadata) or {}) != set(metadata)
    ):
        raise SampleError("Speaker metadata accepts descriptive scalar fields only")


@dataclass
class Speaker:
    """Redacted profile. Even directly constructed objects omit vectors from JSON."""

    id: str
    name: str
    embedding: np.ndarray | None = field(default=None, repr=False, compare=False)
    metadata: dict[str, Any] | None = None
    created_at: datetime | None = None
    updated_at: datetime | None = None
    sample_count: int = 1
    space: EmbeddingSpace | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "metadata": _metadata(self.metadata),
            "created_at": self.created_at.isoformat() if self.created_at else None,
            "updated_at": self.updated_at.isoformat() if self.updated_at else None,
            "sample_count": self.sample_count,
            "space": asdict(self.space) if self.space else None,
        }


@dataclass
class SpeakerMatch:
    """A cosine similarity score, not a probability of identification."""

    speaker: Speaker
    similarity: float


def tied_leaders(ranking: list[SpeakerMatch]) -> bool:
    """Do not break a tie between two people by database order."""
    return len(ranking) > 1 and ranking[0].similarity == ranking[1].similarity


def _speaker(row: sqlite3.Row) -> Speaker:
    return Speaker(
        id=row["id"],
        name=row["name"],
        metadata=_metadata(json.loads(row["metadata_json"])) if row["metadata_json"] else None,
        created_at=datetime.fromisoformat(row["created_at"]) if row["created_at"] else None,
        updated_at=datetime.fromisoformat(row["updated_at"]) if row["updated_at"] else None,
        sample_count=row["sample_count"],
        space=EmbeddingSpace(**json.loads(row["space_json"])) if row["space_json"] else None,
    )


def _read_vector(row: sqlite3.Row) -> np.ndarray:
    values = np.frombuffer(row["embedding"], dtype="<f4")
    if len(values) != row["embedding_dim"] or not math.isclose(
        float(np.linalg.norm(values)), 1, rel_tol=1e-5
    ):
        raise ValueError("Invalid stored speaker template")
    return values


def _audit(db: sqlite3.Connection, speaker_id: str, operation: str) -> None:
    db.execute(
        "INSERT INTO speaker_history(speaker_id, operation) VALUES (?,?)", (speaker_id, operation)
    )


def validate_threshold(threshold: float) -> None:
    if not 0 <= threshold <= 1:
        raise ValueError("The experimental similarity threshold must be between 0 and 1")


class SpeakerRegistry:
    """Store a single normalized template per explicitly registered profile.

    Use a private filesystem with encryption appropriate to your data. Version 1
    databases require explicit consent to purge the historical template copies.
    """

    def __init__(
        self, db_path: str | Path | None = None, *, purge_history_vectors: bool = False
    ) -> None:
        self._storage = SpeakerDatabase(self.resolve_path(db_path), migrate=purge_history_vectors)

    @staticmethod
    def resolve_path(db_path: str | Path | None = None) -> Path:
        return Path(db_path) if db_path else Path.home() / ".slower-whisper" / "speaker_registry.db"

    @property
    def path(self) -> Path:
        return self._storage.path

    def close(self) -> None:
        self._storage.close()

    def __enter__(self) -> SpeakerRegistry:
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()

    def register_speaker(
        self,
        name: str,
        embedding: np.ndarray,
        metadata: dict[str, Any] | None = None,
        *,
        space: EmbeddingSpace | None = None,
    ) -> str:
        """Explicitly enroll one authorized sample. Supply a space for external models."""
        validate_profile(name, metadata)
        vector, space = prepare(embedding, space)
        speaker_id = str(uuid.uuid4())
        with self._storage.transaction() as db:
            db.execute(
                """INSERT INTO speaker_profiles
                   (id, name, embedding, embedding_dim, metadata_json, sample_count, space_json, resultant_length)
                   VALUES (?, ?, ?, ?, ?, 1, ?, 1)""",
                (
                    speaker_id,
                    name,
                    vector.tobytes(),
                    len(vector),
                    json.dumps(metadata, allow_nan=False) if metadata is not None else None,
                    space.key(),
                ),
            )
            _audit(db, speaker_id, "register")
        return speaker_id

    def list_speakers(self) -> list[Speaker]:
        """Read public fields only. No template BLOB is selected."""
        rows = self._storage.rows(
            f"SELECT {_PUBLIC} FROM speaker_profiles ORDER BY created_at DESC, id"
        )
        return [_speaker(row) for row in rows]

    def get_speaker_by_name(self, name: str) -> Speaker | None:
        rows = self._storage.rows(
            f"SELECT {_PUBLIC} FROM speaker_profiles WHERE name=? ORDER BY created_at DESC, id LIMIT 1",
            (name,),
        )
        return _speaker(rows[0]) if rows else None

    def get_speaker(self, speaker_id: str) -> Speaker | None:
        """Read metadata without retrieving biometric data."""
        rows = self._storage.rows(
            f"SELECT {_PUBLIC} FROM speaker_profiles WHERE id=?", (speaker_id,)
        )
        return _speaker(rows[0]) if rows else None

    def read_template(
        self, speaker_id: str, *, purpose: Literal["verification", "migration"]
    ) -> SpeakerVector | None:
        """Sensitive, audited single-profile access. The caller must protect the returned data."""
        if purpose not in ("verification", "migration"):
            raise ValueError("Unsupported template access purpose")
        with self._storage.transaction() as db:
            row = db.execute(
                "SELECT embedding, embedding_dim, space_json FROM speaker_profiles WHERE id=?",
                (speaker_id,),
            ).fetchone()
            if not row:
                return None
            if not row["space_json"]:
                raise ValueError("A legacy profile has no verified embedding space")
            warnings.warn(
                f"Sensitive biometric template requested for {purpose}. Keep it private.",
                UserWarning,
                stacklevel=2,
            )
            vector = SpeakerVector(
                _read_vector(row), EmbeddingSpace(**json.loads(row["space_json"]))
            )
            _audit(db, speaker_id, f"read_{purpose}")
            return vector

    def export_speaker(self, speaker_id: str) -> dict[str, Any]:
        """Export retained descriptors and audit events without voice templates."""
        with self._storage.transaction() as db:
            profile = self.get_speaker(speaker_id)
            events = db.execute(
                "SELECT operation, timestamp FROM speaker_history WHERE speaker_id=? ORDER BY id",
                (speaker_id,),
            ).fetchall()
            return {
                "speaker_id": speaker_id,
                "profile": profile.to_dict() if profile else None,
                "history": [dict(row) for row in events],
            }

    def rank_speakers(
        self, embedding: np.ndarray, *, space: EmbeddingSpace | None = None, limit: int = 1
    ) -> list[SpeakerMatch]:
        """Rank compatible templates with memory proportional to the requested result count."""
        if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
            raise ValueError("The number of matches must be positive")
        query, space = prepare(embedding, space)
        score = cosine_scorer(query)

        with self._storage.scan(
            f"""SELECT {_PUBLIC}, embedding FROM speaker_profiles
                WHERE space_json=? AND embedding_dim=? ORDER BY id""",
            (space.key(), len(query)),
        ) as rows:
            ranked = heapq.nlargest(
                limit, ((score(_read_vector(row)), row) for row in rows), key=lambda item: item[0]
            )
        return [SpeakerMatch(_speaker(row), value) for value, row in ranked]

    def match_speaker(
        self, embedding: np.ndarray, threshold: float = 0.7, *, space: EmbeddingSpace | None = None
    ) -> SpeakerMatch | None:
        """Return a unique compatible leader at or above the caller's threshold."""
        validate_threshold(threshold)
        ranked = self.rank_speakers(embedding, space=space, limit=2)
        if not ranked or tied_leaders(ranked) or ranked[0].similarity < threshold:
            return None
        return ranked[0]

    def update_speaker(
        self,
        speaker_id: str,
        embedding: np.ndarray,
        strategy: str = "average",
        *,
        space: EmbeddingSpace | None = None,
    ) -> bool:
        """Combine equal-weight unit vectors or explicitly replace the whole template."""
        if strategy not in ("average", "replace"):
            raise ValueError("Expected average or replace")
        vector, space = prepare(embedding, space)
        with self._storage.transaction() as db:
            row = db.execute(
                """SELECT embedding, embedding_dim, space_json, sample_count, resultant_length
                   FROM speaker_profiles WHERE id=?""",
                (speaker_id,),
            ).fetchone()
            if row is None:
                return False
            count, length = 1, 1.0
            if strategy == "average":
                if row["space_json"] != space.key():
                    raise ValueError(
                        "Cannot aggregate across embedding spaces. Re-enroll explicitly."
                    )
                # Storing the length of the sum avoids bias from repeatedly averaging
                # already normalized centroids. Only one template is retained.
                vector, length = extend_centroid(_read_vector(row), row["resultant_length"], vector)
                count = row["sample_count"] + 1
            db.execute(
                """UPDATE speaker_profiles SET embedding=?, embedding_dim=?, space_json=?,
                   sample_count=?, resultant_length=?, updated_at=datetime('now') WHERE id=?""",
                (vector.tobytes(), len(vector), space.key(), count, length, speaker_id),
            )
            _audit(db, speaker_id, "update")
        self.finish_purge()
        return True

    def delete_speaker(self, speaker_id: str) -> bool:
        """Purge the profile and its template. Only an ID, operations and timestamps remain."""
        with self._storage.transaction() as db:
            removed = db.execute("DELETE FROM speaker_profiles WHERE id=?", (speaker_id,)).rowcount
            if removed:
                _audit(db, speaker_id, "delete")
        self.finish_purge()
        return bool(removed)

    def finish_purge(self) -> None:
        """Retry truncating old WAL pages once other readers release their snapshots."""
        self._storage.finish_purge()

    def stats(self) -> dict[str, Any]:
        (row,) = self._storage.rows(
            """SELECT count(*) AS speaker_count, coalesce(sum(sample_count),0) AS total_samples,
               min(created_at) AS oldest_registration, max(updated_at) AS newest_update,
               count(*) - count(space_json) AS unverified_legacy_profiles
               FROM speaker_profiles"""
        )
        return {
            **dict(row),
            "database_size_bytes": self.path.stat().st_size if self.path.exists() else 0,
        }
