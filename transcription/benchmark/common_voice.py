"""Read inline or CSV Common Voice references and verify only the selected recordings."""

from __future__ import annotations

import csv
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from ..benchmarks import EvalSample
from .manifests import load_manifest, verified_file


def _csv_samples(
    selection: Path, audio_dir: Path, subset: str, manifest: dict[str, Any]
) -> Iterator[EvalSample]:
    encoding = manifest.get("audio_format", {}).get("encoding", "mp3")
    language = manifest["meta"].get("language", "en")
    with selection.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        for raw in reader:
            row = {k: (v or "").strip() for k, v in raw.items() if k is not None}
            clip = row.get("path")
            key = Path(clip).stem if clip else row.get("clip_id")
            text = row.get("expected_transcript") or row.get("sentence")
            if not key or Path(key).name != key or not text:
                raise ValueError(
                    f"Missing or invalid Common Voice identifier or transcript on line {reader.line_num}"
                )
            audio = audio_dir / f"{key}.wav"
            if not audio.is_file():
                audio = audio_dir / (Path(clip).name if clip else f"{key}.{encoding}")
            duration = None
            if value := row.get("duration_s"):
                try:
                    duration = float(value)
                except ValueError:
                    pass
            yield EvalSample(
                dataset="commonvoice",
                id=key,
                audio_path=audio,
                reference_transcript=text,
                metadata={
                    "subset": subset,
                    "language": language,
                    "duration_s": duration,
                    "source": "selection_file",
                    **{
                        name: row.get(name) or None
                        for name in ("accent", "notes", "slot_bucket", "slot_feature")
                    },
                },
            )


def _inline_samples(
    directory: Path, subset: str, samples: list[dict[str, Any]]
) -> Iterator[EvalSample]:
    for row in samples:
        if (
            not row.get("id")
            or not row.get("audio")
            or not (row.get("reference_transcript") or "").strip()
        ):
            raise ValueError("Missing Common Voice identifier, audio or transcript")
        yield EvalSample(
            dataset="commonvoice",
            id=row["id"],
            audio_path=(directory / row["audio"]).resolve(),
            reference_transcript=row["reference_transcript"],
            metadata={
                "subset": subset,
                "language": row.get("language", "en"),
                **{k: row.get(k) for k in ("duration_s", "source", "profile")},
            },
        )


def read_selection(
    path: Path, audio_dir: Path, subset: str, limit: int | None, validate_only: bool
) -> Iterator[EvalSample]:
    """Validate selection metadata as a whole. Never hash or substitute an unselected clip."""
    if limit is not None and limit < 0:
        raise ValueError("Sample limit cannot be negative")
    manifest = load_manifest(path)
    source = manifest.get("sample_source", {})
    inline = manifest.get("samples", [])
    if inline:
        samples = list(_inline_samples(path.parent, subset, inline))
    elif source.get("method") == "selection_file":
        selection = path.parent / source.get("file", "selection.csv")
        samples = list(_csv_samples(selection, audio_dir, subset, manifest))
    else:
        raise ValueError("Common Voice requires inline samples or a selection file")
    if len(samples) != manifest["meta"]["sample_count"] or len({s.id for s in samples}) != len(
        samples
    ):
        raise ValueError("Incorrect Common Voice selection length or duplicate identifiers")
    hashes = source.get("audio_sha256")
    for index, sample in enumerate(samples[:limit]):
        if sample.require_audio().is_file():
            item = inline[index] if inline else {}
            expected = {item[key] for key in ("sha256", "audio_sha256") if key in item}
            if hashes is not None:
                if sample.id not in hashes:
                    raise ValueError(f"Missing SHA-256 for {sample.id}")
                expected.add(hashes[sample.id])
            if len(expected) > 1:
                raise ValueError(f"Conflicting SHA-256 for {sample.id}")
            if expected:
                verified_file(sample.require_audio(), expected.pop())
        elif not validate_only:
            raise FileNotFoundError(f"Missing Common Voice audio for {sample.id}")
        yield sample
