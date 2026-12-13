"""Optional local cache for successful, baseline-independent segment measurements."""

from __future__ import annotations

import hashlib
import json
import logging
import sqlite3
import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from importlib.metadata import version
from pathlib import Path
from typing import Any

import numpy as np

from . import __version__, prosody
from ._emotion_source import EmotionSources
from .cache import ENRICHMENT_DATABASE, CachePaths
from .models import AUDIO_STATE_VERSION

logger = logging.getLogger(__name__)

# Bump when changing measurement semantics within the same package version.
_CACHE_VERSION = 1
_EMOTION_VERSION = 2
_MAX_ENTRIES = 10_000
_MAX_PAYLOAD = 32 * 1024


@dataclass(frozen=True, slots=True)
class _Profile:
    prosody: bool
    sources: EmotionSources | None

    def fingerprint(self) -> bytes:
        components = ["numpy", "soundfile"]
        if self.prosody and prosody.PARSELMOUTH_AVAILABLE:
            components.append("praat-parselmouth")
        if self.sources:
            components.extend(("torch", "transformers"))
        # Only invalidate measurements that used a changed algorithm. In
        # particular, keep acoustic-only entries when emotion ranking changes.
        algorithm: object = (_CACHE_VERSION, "centered-rms-v1") if self.prosody else _CACHE_VERSION
        if self.sources:
            algorithm = (algorithm, _EMOTION_VERSION)
        settings = (
            algorithm,
            AUDIO_STATE_VERSION,
            __version__,
            asdict(self),
            {name: version(name) for name in components},
        )
        return hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).digest()

    def complete(self, data: Any) -> bool:
        if not isinstance(data, dict) or data.keys() != {"prosody", "emotion"}:
            return False
        acoustic, emotion = data["prosody"], data["emotion"]
        if self.prosody:
            if not isinstance(acoustic, dict) or not all(
                isinstance(acoustic.get(part), dict)
                for part in ("pitch", "energy", "rate", "pauses")
            ):
                return False
            # Missing pitch can be legitimate for silence. Incomplete energy or
            # rate extraction, however, should be retried on the next run.
            if (
                acoustic["energy"].get("db_rms") is None
                or acoustic["rate"].get("syllables_per_sec") is None
            ):
                return False
        elif acoustic is not None:
            return False
        if self.sources is None:
            return emotion is None
        if not isinstance(emotion, dict):
            return False
        if self.sources.dimensional and not all(
            isinstance(emotion.get(part), dict) for part in ("valence", "arousal", "dominance")
        ):
            return False
        return not self.sources.categorical or isinstance(emotion.get("categorical"), dict)


class EnrichmentCache:
    """One connection per transcript. Only short SQLite operations hold the worker lock."""

    def __init__(self, root: Path, profile: _Profile):
        self.sources = profile.sources
        self._profile = profile
        self._prefix = profile.fingerprint()
        self._lock = threading.Lock()
        self._unavailable = False
        self.stats = {"hits": 0, "misses": 0, "writes": 0, "errors": 0}
        root.mkdir(mode=0o700, parents=True, exist_ok=True)
        path = root / ENRICHMENT_DATABASE
        if not path.exists():
            path.touch(mode=0o600)
        self._db = sqlite3.connect(path, timeout=0.25, check_same_thread=False)
        try:
            self._db.execute("PRAGMA journal_mode=WAL")
            self._db.execute("PRAGMA synchronous=NORMAL")
            self._db.execute(
                "CREATE TABLE IF NOT EXISTS measurements ("
                "id INTEGER PRIMARY KEY, key BLOB NOT NULL UNIQUE, "
                "payload BLOB NOT NULL, digest BLOB NOT NULL)"
            )
        except sqlite3.Error:
            self._db.close()
            raise

    def close(self) -> None:
        with self._lock:
            self._db.close()

    def _key(self, audio: np.ndarray, rate: int, text: str) -> bytes:
        # The extractor returns mono float32. Use the decoded samples so the
        # result is independent of filenames, offsets, WAV headers and clip IDs.
        digest = hashlib.sha256(self._prefix)
        digest.update(rate.to_bytes(8, "little"))
        if self._profile.prosody:
            digest.update(hashlib.sha256(text.encode("utf-8", errors="surrogatepass")).digest())
        digest.update(np.ascontiguousarray(audio, dtype="<f4"))
        return digest.digest()

    def _error(self, exc: Exception) -> None:
        if isinstance(exc, sqlite3.Error):
            # A locked or broken store must not add a timeout to every remaining segment.
            self._unavailable = True
        self.stats["errors"] += 1
        if self.stats["errors"] == 1:
            logger.warning("Ignoring unusable enrichment cache data (%s)", type(exc).__name__)

    def lookup(
        self, audio: np.ndarray, rate: int, text: str
    ) -> tuple[bytes, dict[str, Any] | None]:
        key = self._key(audio, rate, text)
        with self._lock:
            if self._unavailable:
                self.stats["misses"] += 1
                return key, None
            try:
                row = self._db.execute(
                    "SELECT payload, digest FROM measurements WHERE key=? AND length(payload)<=?",
                    (key, _MAX_PAYLOAD),
                ).fetchone()
                if row:
                    payload, checksum = row
                    if hashlib.sha256(key + payload).digest() != checksum:
                        raise ValueError("Invalid cache digest")
                    data = json.loads(payload)
                    if not self._profile.complete(data):
                        raise ValueError("Invalid measurement")
                    self.stats["hits"] += 1
                    return key, data
            except (sqlite3.Error, ValueError, TypeError, RecursionError) as exc:
                self._error(exc)
            self.stats["misses"] += 1
        return key, None

    def save(self, key: bytes, state: dict[str, Any]) -> None:
        if self._unavailable or state["extraction_status"]["errors"]:
            return
        data = {"prosody": state["prosody"], "emotion": state["emotion"]}
        if not self._profile.complete(data):
            return
        try:
            payload = json.dumps(data, separators=(",", ":"), allow_nan=False).encode()
            if len(payload) > _MAX_PAYLOAD:
                return
            digest = hashlib.sha256(key + payload).digest()
            with self._lock, self._db:
                row = self._db.execute(
                    "INSERT OR REPLACE INTO measurements(key,payload,digest) VALUES (?,?,?)",
                    (key, payload, digest),
                ).lastrowid
                # The primary key increases with every write. No scan on lookup,
                # no per-hit write, and at most the most recent N insertions survive.
                if row is not None and row > _MAX_ENTRIES:
                    self._db.execute("DELETE FROM measurements WHERE id<=?", (row - _MAX_ENTRIES,))
            self.stats["writes"] += 1
        except (sqlite3.Error, ValueError, TypeError, RecursionError) as exc:
            with self._lock:
                self._error(exc)


@contextmanager
def open_cache(
    *, enabled: bool, acoustic: bool, resolve_models: Callable[[], EmotionSources | None]
) -> Iterator[EnrichmentCache | None]:
    """Identify models only when requested. Failure here must not prevent extraction."""
    cache = None
    if enabled:
        try:
            sources = resolve_models()
            if acoustic or sources is not None:
                cache = EnrichmentCache(
                    CachePaths.from_env().enrichment_root, _Profile(acoustic, sources)
                )
        except Exception as exc:
            logger.warning("Bypassing enrichment cache (%s)", type(exc).__name__)
    try:
        yield cache
    finally:
        if cache is not None:
            cache.close()
