"""Portable input identity for source and installed benchmarks."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import TYPE_CHECKING

from ..benchmarks import benchmark_fixtures
from .results import content_digest

if TYPE_CHECKING:
    from ..benchmarks import EvalSample


def _file(path: Path) -> str | None:
    if not path.is_file():
        return None
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def identify_inputs(
    track: str,
    dataset: str,
    samples: list[EvalSample],
    *,
    semantic_dirs: tuple[Path, ...] = (),
) -> tuple[str | None, str | None]:
    """Hash sample order, audio bytes, reference content and any additional evaluation inputs.

    Hashing runs before measurement. Local directory names and reference text stay out
    of the document. A manifest hash alone cannot detect an in-place audio replacement.
    """
    manifest = None
    if dataset in {"smoke", "smoke_tones", "commonvoice_en_smoke"}:
        family = "asr" if track == "streaming" else track
        manifest = _file(benchmark_fixtures() / "datasets" / family / dataset / "manifest.json")
    if not samples:
        return None, manifest
    identifiers = []
    for sample in samples:
        extra = [_file(directory / f"{sample.id}.json") for directory in semantic_dirs]
        identifiers.append(
            content_digest(
                {
                    "id": sample.id,
                    "dataset": sample.dataset,
                    "audio": _file(sample.audio_path) if track != "semantic" else None,
                    "text": sample.reference_transcript,
                    "summary": sample.reference_summary,
                    "speakers": sample.reference_speakers,
                    "emotions": sample.reference_emotions,
                    "extra": extra,
                }
            )
        )
    return content_digest(identifiers), manifest
