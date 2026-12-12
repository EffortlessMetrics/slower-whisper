"""Portable input identity for source and installed benchmarks."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import TYPE_CHECKING

from .manifests import manifest_location
from .results import content_digest

if TYPE_CHECKING:
    from ..benchmarks import EvalSample


def file_digest(path: Path) -> str | None:
    if not path.is_file():
        return None
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def identify_inputs(
    track: str,
    dataset: str,
    samples: list[EvalSample],
    *,
    split: str = "test",
    semantic_dirs: tuple[Path, ...] = (),
    include_ratings: bool = False,
) -> tuple[str | None, str | None]:
    """Hash sample order, audio bytes, reference content and any additional evaluation inputs.

    Hashing runs before measurement. Local directory names and reference text stay out
    of the document. A manifest hash alone cannot detect an in-place audio replacement.
    """
    path = manifest_location(track, dataset, split)
    manifest = file_digest(path) if path else None
    if not samples:
        return None, manifest
    identifiers = []
    for sample in samples:
        extra: list[str | None]
        if sample.conversation is not None and semantic_dirs:
            extra = [sample.conversation.gold_digest, sample.conversation.transcript_digest]
        else:
            extra = [file_digest(directory / f"{sample.id}.json") for directory in semantic_dirs]
        if include_ratings:
            extra.append(content_digest((sample.metadata or {}).get("ratings")))
        identifiers.append(
            content_digest(
                {
                    "id": sample.id,
                    "dataset": sample.dataset,
                    "audio": file_digest(sample.require_audio()) if track != "semantic" else None,
                    "text": sample.reference_transcript,
                    "summary": sample.reference_summary,
                    "speakers": sample.reference_speakers,
                    "emotions": sample.reference_emotions,
                    "extra": extra,
                }
            )
        )
    return content_digest(identifiers), manifest


def preview_librispeech(split: str, limit: int | None) -> None:
    """Preserve the original helper as a thin adapter to the shared preview."""
    from .inventory import preview

    preview("asr", "librispeech", split, limit)
