"""Local, opt-in recording splits for the experimental voice benchmark."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

CONDITIONS = frozenset(
    {"clean", "microphone", "room", "codec", "date", "noise", "similar_voice", "overlap"}
)
SPLITS = ("enrollment", "development", "test")


class VoiceEvaluationError(ValueError):
    """A fixed diagnostic that does not echo input paths, labels or model output."""


def read_json(raw: bytes) -> Any:
    """Do not silently replace a repeated speaker, split or score declaration."""

    def unique(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        fields = dict(pairs)
        if len(fields) != len(pairs):
            raise ValueError("Duplicate JSON field")
        return fields

    return json.loads(raw, object_pairs_hook=unique)


@dataclass(frozen=True, repr=False)
class Clip:
    path: Path
    speaker: str
    session: str
    split: str
    condition: str
    known: bool


@dataclass(frozen=True, repr=False)
class Corpus:
    source: str
    digest: str
    clips: tuple[Clip, ...]

    def select(self, split: str) -> list[Clip]:
        return [clip for clip in self.clips if clip.split == split]


def _clip(root: Path, row: Any, number: int) -> Clip:
    diagnostic = f"Check fields, identifiers and condition on entry {number}."
    if not isinstance(row, dict):
        raise VoiceEvaluationError(diagnostic)
    fields = {"path", "speaker", "session", "split", "condition"}
    if not all(
        isinstance(row.get(key), str)
        and row[key].strip() == row[key]
        and row[key]
        and row[key].isprintable()
        for key in fields
    ):
        raise VoiceEvaluationError(diagnostic)
    if row["split"] not in SPLITS or row["condition"] not in CONDITIONS:
        raise VoiceEvaluationError(diagnostic)
    if row["split"] == "enrollment":
        if row.get("reviewed_single_speaker") is not True or row["condition"] == "overlap":
            raise VoiceEvaluationError(
                f"Enrollment entry {number} needs reviewed, single-speaker audio without overlap."
            )
        fields.add("reviewed_single_speaker")
        known = True
    else:
        fields.add("known")
        if type(row.get("known")) is not bool:
            raise VoiceEvaluationError(diagnostic)
        known = row["known"]
    if set(row) != fields:
        raise VoiceEvaluationError(diagnostic)
    relative = Path(row["path"])
    path = (root / relative).resolve()
    if relative.is_absolute() or not path.is_relative_to(root) or not path.is_file():
        raise VoiceEvaluationError(
            f"Entry {number} must name a local recording under the manifest directory."
        )
    return Clip(path, row["speaker"], row["session"], row["split"], row["condition"], known)


def _validate_splits(corpus: Corpus) -> None:
    """Check the declared trial design before loading a model."""
    enrollment = {clip.speaker for clip in corpus.select("enrollment")}
    if len(enrollment) < 2:
        raise VoiceEvaluationError("Enroll at least two distinct speakers.")
    sessions: dict[str, str] = {}
    paths = set()
    for clip in corpus.clips:
        if sessions.setdefault(clip.session, clip.split) != clip.split:
            raise VoiceEvaluationError("A recording session cannot span multiple splits.")
        if clip.path in paths:
            raise VoiceEvaluationError("Each recording must be used only once.")
        paths.add(clip.path)
        if clip.known != (clip.speaker in enrollment):
            raise VoiceEvaluationError("Probe labels disagree with enrollment membership.")

    unknowns: set[str] = set()
    for split in ("development", "test"):
        probes = corpus.select(split)
        if {clip.speaker for clip in probes if clip.known} != enrollment:
            raise VoiceEvaluationError(f"Missing {split} probes for enrolled speakers.")
        other = {clip.speaker for clip in probes if not clip.known}
        if not other:
            raise VoiceEvaluationError(f"Supply unknown speakers for {split}.")
        if unknowns & other:
            raise VoiceEvaluationError("Use different unknown speakers for development and test.")
        unknowns.update(other)


def load_corpus(manifest: Path) -> Corpus:
    """Hash the original declarations but never include them in reports."""
    try:
        raw = manifest.read_bytes()
    except OSError as exc:
        raise VoiceEvaluationError("Check the supplied evaluation manifest path.") from exc
    try:
        data = read_json(raw)
    except (ValueError, UnicodeError) as exc:
        raise VoiceEvaluationError("Invalid speaker evaluation manifest JSON.") from exc
    if (
        not isinstance(data, dict)
        or set(data) != {"version", "source", "clips"}
        or type(data["version"]) is not int
        or data["version"] != 1
        or data["source"] not in ("synthetic", "consented")
        or not isinstance(data["clips"], list)
    ):
        raise VoiceEvaluationError(
            "Supply a version 1 manifest of synthetic or consented recordings."
        )
    root = manifest.resolve().parent
    clips = tuple(_clip(root, row, i) for i, row in enumerate(data["clips"], 1))
    corpus = Corpus(data["source"], hashlib.sha256(raw).hexdigest(), clips)
    _validate_splits(corpus)
    return corpus
