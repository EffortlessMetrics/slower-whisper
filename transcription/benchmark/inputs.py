"""Portable input identity for source and installed benchmarks."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import TYPE_CHECKING

from ..benchmarks import benchmark_fixtures, get_benchmarks_root, iter_librispeech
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
    split: str = "test",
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
    elif dataset == "librispeech":
        manifest = _file(_librispeech_manifest(split))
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


def _librispeech_manifest(split: str) -> Path:
    return benchmark_fixtures() / "datasets" / "asr" / f"librispeech-{split}" / "manifest.json"


def preview_librispeech(split: str, limit: int | None) -> None:
    """Preview the requested split without creating a runner, allocating a model or downloading."""
    if limit is not None and limit < 0:
        raise ValueError("Sample limit cannot be negative")
    path = _librispeech_manifest(split)
    location = get_benchmarks_root() / "librispeech" / "LibriSpeech" / split
    print(f"Split: {split}")
    if path.is_file():
        manifest = json.loads(path.read_text(encoding="utf-8"))
        if (
            manifest["schema_version"] != 1
            or manifest["track"] != "asr"
            or manifest["id"] != f"librispeech-{split}"
            or manifest["download"]["extraction_path"] != f"LibriSpeech/{split}"
        ):
            raise ValueError("Manifest does not describe the selected split")
        print(f"✓ Manifest found: {path}")
        print(f"✓ Schema version: {manifest['schema_version']}")
        print(f"✓ Samples defined: {manifest['meta']['sample_count']}")
    elif not location.is_dir():
        raise FileNotFoundError(f"No manifest or installed split for {split}")
    if not location.is_dir():
        print("⚠ Audio files staged: 0")
        print(
            f"To stage audio: python scripts/setup_benchmark_datasets.py setup librispeech-{split}"
        )
        return
    selected = 0
    if limit != 0:
        for sample in iter_librispeech(split=split, limit=limit):
            if selected < 5:
                print(f"  {sample.id}")
            selected += 1
    if not selected and limit != 0:
        raise ValueError("No matching audio and reference pairs")
    print(f"✓ Selected audio and reference pairs: {selected}")
